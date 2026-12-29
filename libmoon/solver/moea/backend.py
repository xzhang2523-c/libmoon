"""Adapters for pymoo by Julian Blank, Kalyanmoy Deb and contributors.

The search implementations belong to pymoo (Apache-2.0). See
docs/MOEA_CATALOG.md for the algorithm papers and implementation links.
"""

import math

import numpy as np

MOEA_BACKENDS = ("pymoo", "libmoon")
MOEA_METHODS = (
    "moead", "nsga2", "smsemoa", "nsga3", "unsga3", "rnsga2", "rnsga3",
    "spea2", "rvea", "agemoea", "agemoea2", "ctaea", "gde3",
)
DIRECTION_METHODS = ("moead", "nsga3", "unsga3", "rvea", "ctaea")


def canonical_method(method):
    """Accept paper labels in addition to the compact command-line names."""
    if not isinstance(method, str):
        raise ValueError("Expected a method name")
    key = method.strip().lower().translate(str.maketrans("", "", "-/_ "))
    return {
        "nsgaii": "nsga2", "nsgda2": "nsga2", "smsmoea": "smsemoa",
        "nsgaiii": "nsga3", "unsgaiii": "unsga3", "rnsgaii": "rnsga2",
        "rnsgaiii": "rnsga3", "agemoeaii": "agemoea2",
    }.get(key, key)


def _partitions(m, size):
    """Return the exact Das–Dennis lattice order, if one exists."""
    if m == 2:
        return size - 1
    p = 1
    while math.comb(m + p - 1, p) < size:
        p += 1
    return p if math.comb(m + p - 1, p) == size else None


def reference_settings(method, m, size, partitions, ref_points):
    """Validate the search geometry and return JSON-safe checkpoint settings."""
    if method in DIRECTION_METHODS:
        if partitions is None:
            partitions = _partitions(m, size)
        if partitions is None and method == "moead":
            raise ValueError("Population must match a MOEA/D reference lattice")
        if partitions is not None and (
            type(partitions) is not int or partitions < 1
            or math.comb(m + partitions - 1, partitions) != size
        ):
            raise ValueError("Population must equal the reference lattice size")
    elif partitions is not None:
        raise ValueError("reference_partitions requires a direction-based method")

    options = {}
    if method in ("rnsga2", "rnsga3"):
        targets = np.full((1, m), 1.0 / m) if ref_points is None else np.asarray(ref_points, float)
        if (targets.ndim != 2 or targets.shape[1] != m
                or not len(targets) or not np.isfinite(targets).all()):
            raise ValueError("ref_points must be a finite, nonempty K x n_obj matrix")
        if method == "rnsga3" and (size < m + len(targets) or (size - m) % len(targets)):
            raise ValueError("R-NSGA-III requires population_size = n_obj + K * points_per_target")
        options["ref_points"] = targets.tolist()
    elif ref_points is not None:
        raise ValueError("ref_points is only supported by R-NSGA-II and R-NSGA-III")
    if method == "gde3" and size < 4:
        raise ValueError("GDE3 needs a population of at least 4 for DE/rand/1")
    return partitions, options


def _directions(m, size, partitions, seed):
    from pymoo.util.ref_dirs import get_reference_directions

    if partitions is not None:
        return get_reference_directions("das-dennis", m, n_partitions=partitions)
    # Keep the user's exact population even between two simplex lattices.
    if size < m:
        return np.random.default_rng(seed).dirichlet(np.ones(m), size)
    return get_reference_directions("energy", m, size, seed=seed)


def _preference_nsga3(targets, size, seed, **kwargs):
    from pymoo.algorithms.moo.rnsga3 import RNSGA3

    k, m = targets.shape
    count = (size - m) // k
    # pymoo's constructor accepts only lattice counts. For other sizes keep
    # its aspiration-point survival and replace just the local direction grid.
    exact = count == 1 or _partitions(m, count) is not None
    algorithm = RNSGA3(ref_points=targets, pop_per_ref_point=count if exact else m,
                       n_offsprings=size, **kwargs)
    if not exact:
        grid = _directions(m, count, None, seed)
        algorithm.survival.aspiration_ref_dirs = grid
        algorithm.survival.ref_dirs = grid
        algorithm.pop_size = size
    return algorithm


def make_algorithm(config, initial):
    """Construct an independent backend with a paired unit-cube initial design."""
    method = config["method"]
    size = config["population_size"]
    operators = {}
    if config.get("binary"):
        from pymoo.operators.crossover.pntx import TwoPointCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation

        if method == "gde3":
            raise ValueError("GDE3 requires continuous decision variables")
        initial = initial.astype(bool)
        operators = dict(crossover=TwoPointCrossover(), mutation=BitflipMutation())
    if method in DIRECTION_METHODS:
        directions = _directions(config["n_obj"], size, config["reference_partitions"], config["seed"])
    if method == "moead":
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.decomposition.tchebicheff import Tchebicheff

        return MOEAD(ref_dirs=directions, n_neighbors=min(10, size), prob_neighbor_mating=0.9,
                     decomposition=Tchebicheff(), sampling=initial, **operators)
    if method == "nsga2":
        from pymoo.algorithms.moo.nsga2 import NSGA2

        return NSGA2(pop_size=size, sampling=initial, **operators)
    if method == "smsemoa":
        from pymoo.algorithms.moo.sms import SMSEMOA

        # Steady state: exactly one child competes with the parent population.
        # The selection reference is internal to pymoo, separate from reported HV.
        return SMSEMOA(pop_size=size, sampling=initial, n_offsprings=1, normalize=True, **operators)
    kwargs = dict(sampling=initial, **operators)
    if method == "nsga3":
        from pymoo.algorithms.moo.nsga3 import NSGA3

        return NSGA3(ref_dirs=directions, **kwargs)
    if method == "unsga3":
        from pymoo.algorithms.moo.unsga3 import UNSGA3

        return UNSGA3(ref_dirs=directions, **kwargs)
    if method in ("rnsga2", "rnsga3"):
        targets = np.asarray(config["method_options"]["ref_points"])
        if method == "rnsga3":
            return _preference_nsga3(targets, size, config["seed"], **kwargs)
        from pymoo.algorithms.moo.rnsga2 import RNSGA2

        return RNSGA2(ref_points=targets, pop_size=size, **kwargs)
    if method == "spea2":
        from pymoo.algorithms.moo.spea2 import SPEA2, SPEA2Survival

        # The normalizer in pymoo's default survival object is stateful.
        return SPEA2(pop_size=size, survival=SPEA2Survival(normalize=True), **kwargs)
    if method == "rvea":
        from pymoo.algorithms.moo.rvea import RVEA

        return RVEA(ref_dirs=directions, **kwargs)
    if method in ("agemoea", "agemoea2"):
        try:
            import numba  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "AGE-MOEA and AGE-MOEA2 require numba. Install libmoon[value-only-ea]."
            ) from exc
        if method == "agemoea":
            from pymoo.algorithms.moo.age import AGEMOEA

            return AGEMOEA(pop_size=size, **kwargs)
        from pymoo.algorithms.moo.age2 import AGEMOEA2

        return AGEMOEA2(pop_size=size, **kwargs)
    if method == "ctaea":
        from pymoo.algorithms.moo.ctaea import CTAEA

        return CTAEA(ref_dirs=directions, **kwargs)
    if method == "gde3":
        from pymoo.algorithms.moo.gde3 import GDE3

        return GDE3(pop_size=size, **kwargs)
    raise ValueError(f"Unknown evolutionary method: {method}")
