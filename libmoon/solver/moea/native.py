"""Independent NumPy/SciPy ask/tell search. No pymoo operators or algorithm calls."""
import math

import numpy as np
from scipy.spatial.distance import cdist

from . import native_ctaea as cta
from . import native_survival as survival
from .native_ops import EPS, crowding, differential_trials, directions, ranks, variation


class NativeMOEA:
    """State of one minimization run, including an optional partially asked generation."""

    def __init__(self, config):
        self.config = config
        self.method = config["method"]
        self.size = config["population_size"]
        self.rng = np.random.default_rng(config["seed"])
        self.x = self.f = self.pending = None
        self.n_eval = self.generation = 0
        self.m = config["n_obj"]
        self.ideal = None
        self.archive = self.permutation = None
        self.targets = self.vectors = None
        if self.method in ("rnsga2", "rnsga3"):
            self.targets = np.asarray(config["method_options"]["ref_points"])
        if self.method == "rnsga3":
            self.vectors = directions(self.m, (self.size - self.m) // len(self.targets), self.rng)
        elif self.method in ("nsga3", "unsga3", "ctaea", "rvea", "moead"):
            self.vectors = directions(self.m, self.size, self.rng)
        if self.method == "moead":
            dist = cdist(self.vectors, self.vectors)
            self.neighbors = np.argsort(dist, axis=1)[:, :min(self.size, 10)]
        if self.method == "rvea":
            self.initial_vectors = self.vectors.copy()
            self.horizon = max(1, math.ceil(config["budget"] / self.size) - 1)
        if self.method == "gde3" and config.get("binary"):
            raise ValueError("GDE3 requires continuous decision variables")

    def _mating(self, count):
        """Draw parents using the method's tournament or random mating rule."""
        if self.method == "ctaea":
            combined = [np.concatenate(pair) for pair in zip((self.x, self.f, self.cv), self.archive)]
            return cta.restricted_mating(*combined, self.rng)
        if self.method == "moead":
            index = self.n_eval % self.size
            if index == 0:
                self.permutation = self.rng.permutation(self.size)
            self.subproblem = self.permutation[index]
            pool = self.neighbors[self.subproblem] if self.rng.random() < 0.9 else self.size
            a, b = self.rng.choice(pool, 2, replace=False)
            return self.x[[a]], self.x[[b]]

        a, b = self.rng.integers(len(self.x), size=(2, count * 2))
        if self.method in ("rvea", "nsga3", "rnsga3"):
            return np.split(self.x[a], 2)

        rank = ranks(self.f)
        if self.method == "unsga3":
            normalized, _, _ = survival.normalize(self.f, np.flatnonzero(rank == 0), self.ideal)
            niche, distance = survival.associate(normalized, self.vectors)
            same = niche[a] == niche[b]
            # Uniform candidate order gives a random tie-break across niches.
            wins = same & ((rank[b] < rank[a]) | ((rank[b] == rank[a]) & (distance[b] < distance[a])))
        elif self.method == "spea2":
            strength, _ = survival.strength(self.f)
            wins = strength[b] < strength[a]
        else:
            if self.method == "rnsga2":
                score = -survival.preference_rank(self.f, self.targets, rank)[0]
            elif self.method in ("agemoea", "agemoea2"):
                score = survival.age_scores(self.f, rank, self.method == "agemoea2")
            else:
                score = np.empty(len(self.f))
                for level in np.unique(rank):
                    ids = rank == level
                    score[ids] = crowding(self.f[ids])
            wins = (rank[b] < rank[a]) | ((rank[b] == rank[a]) & (score[b] > score[a]))
        return np.split(self.x[np.where(wins, b, a)], 2)

    def ask(self):
        if self.pending is not None:
            raise RuntimeError("Previous proposal not told")
        if self.x is None:
            points = np.asarray(self.config["initial_unit_design"], dtype=float)
        elif self.method == "gde3":
            points = differential_trials(self.x, self.rng)
        else:
            n = 1 if self.method in ("moead", "smsemoa") else self.size
            parents = self._mating(n)
            points = variation(*parents, self.rng, self.config.get("binary", False),
                               eta=30 if self.method in ("nsga3", "unsga3", "rnsga3", "ctaea", "rvea") else 15,
                               crossover=1.0 if self.method in ("ctaea", "moead", "rvea") else 0.9)
        if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
            raise ValueError("Invalid native proposal")
        self.pending = points
        return points.copy()

    def _replace_neighbors(self, x, f):
        ids = self.neighbors[self.subproblem]
        weights = np.maximum(self.vectors[ids], 1e-6)
        old = (weights * (self.f[ids] - self.ideal)).max(axis=1)
        new = (weights * (f - self.ideal)).max(axis=1)
        update = ids[new <= old]
        self.x[update], self.f[update] = x, f

    def _update_archives(self, x, f, cv):
        offspring = (x, f, cv)
        pool = [np.concatenate(pair) for pair in zip((self.x, self.f, self.cv), offspring)]
        ca = cta.convergence(pool[1], pool[2], self.ideal, self.vectors, self.rng)
        self.x, self.f, self.cv = (rows[ca] for rows in pool)
        candidates = [np.concatenate(pair) for pair in zip(self.archive, offspring)]
        da = cta.diversity(self.f, candidates[1], self.ideal, self.vectors)
        self.archive = tuple(rows[da] for rows in candidates)

    def _survivors(self, f):
        n = self.size
        if self.method in ("nsga2", "gde3"):
            return survival.nsga2(f, n)
        if self.method == "smsemoa":
            return survival.sms(f, n)
        if self.method == "spea2":
            return survival.spea2(f, n)
        if self.method in ("nsga3", "unsga3", "rnsga3"):
            return survival.nsga3(f, n, self.vectors, self.rng, self.ideal, self.targets)
        if self.method == "rnsga2":
            return survival.rnsga2(f, n, self.targets)
        if self.method in ("agemoea", "agemoea2"):
            return survival.age(f, n, self.method == "agemoea2")
        if self.method == "rvea":
            ids = survival.rvea(f, self.vectors, self.ideal, self.generation / self.horizon)
            if self.generation % math.ceil(0.1 * self.horizon) == 0:
                span = np.maximum(f[ids].max(axis=0) - self.ideal, EPS)
                self.vectors = self.initial_vectors * span
            return ids
        raise ValueError(f"Unknown native method {self.method}")

    def tell(self, raw_y, constraints=None):
        if self.pending is None:
            raise RuntimeError("No pending proposal")
        x = self.pending
        f = (np.asarray(raw_y) - self.config["objective_offset"]) / self.config["objective_scale"]
        if f.shape != (len(x), self.m) or not np.isfinite(f).all():
            raise ValueError("Expected one finite objective vector per decision")
        cv = np.zeros(len(x)) if constraints is None else np.maximum(0, constraints).sum(axis=1)
        best = f.min(axis=0)
        self.ideal = best if self.ideal is None else np.minimum(self.ideal, best)
        if self.x is None:
            self.x, self.f, self.cv = x, f, cv
            if self.method == "ctaea":
                self.archive = (x.copy(), f.copy(), cv.copy())
        elif self.method == "moead":
            self._replace_neighbors(x, f)
        elif self.method == "ctaea":
            self._update_archives(x, f, cv)
        else:
            values = np.vstack((self.f, f))
            points = np.vstack((self.x, x))
            if self.method == "gde3":
                # Pairwise Pareto competition precedes any global truncation.
                wins = (f <= self.f).all(axis=1) & (f < self.f).any(axis=1)
                loses = (f >= self.f).all(axis=1) & (f > self.f).any(axis=1)
                keep = np.r_[~wins, ~loses]
                points, values = points[keep], values[keep]
            selected = self._survivors(values)
            self.x, self.f = points[selected], values[selected]
        self.n_eval += len(x)
        self.generation += 1
        self.pending = None

    def witness(self):
        from libmoon.solver.value_only_ea import _plain

        return _plain(dict(population_x=self.x, population_f=self.f, archive=self.archive,
                           vectors=self.vectors, order=self.permutation, ideal=self.ideal,
                           rng=self.rng.bit_generator.state, n_iter=self.generation, n_eval=self.n_eval))
