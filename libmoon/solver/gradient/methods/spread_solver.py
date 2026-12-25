"""SPREAD for differentiable box-constrained minimization (Hotegni & Peitz, ICLR 2026).

Independent implementation of Algorithms 1–2 and Eqs. 5, 9–14.
https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb74d3d956cc960f693716b3595593d7-Abstract-Conference.html
"""

import math

import numpy as np
import torch
from pymoo.indicators.hv import HV
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import qmc
from torch import nn

from libmoon.util.constant import get_hv_ref

from .core.mgda_core import solve_mgda


class _Block(nn.Module):
    """A decision token attends to two context tokens, time and objectives."""

    def __init__(self, width):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, context):
        q = self.norms[0](x)
        x = x + self.attention(q, q, q, need_weights=False)[0]
        x = x + self.cross(self.norms[1](x), context, context, need_weights=False)[0]
        return x + self.ff(self.norms[2](x))


class _DiT(nn.Module):
    def __init__(self, d, m, width, depth):
        super().__init__()
        self.project = nn.Linear(d, width)
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.condition = nn.Linear(m, width)
        self.blocks = nn.ModuleList(_Block(width) for _ in range(depth))
        self.output = nn.Linear(width, d)

    def forward(self, x, t, c):
        token = self.project(x)[:, None, :]
        context = torch.stack((self.time(t), self.condition(c)), dim=1)
        for block in self.blocks:
            token = block(token, context)
        return self.output(token[:, 0])


def _schedule(steps, like):
    time = torch.linspace(0, 1, steps + 1, dtype=torch.float64, device=like.device)
    signal = torch.cos((time + 0.008) / 1.008 * math.pi / 2).square()
    beta = (1 - signal[1:] / signal[:-1]).clamp(1e-8, 0.999)
    return beta.to(like), (1 - beta).cumprod(0).to(like)


def _mgd(jac):
    if jac.shape[1] == 2:
        # Closed-form projection of the origin onto each gradient segment.
        scaled = jac.double()
        scale = scaled.abs().amax((1, 2), keepdim=True)
        a, b = (scaled / scale.masked_fill(scale == 0, 1)).unbind(1)
        delta = a - b
        denom = delta.square().sum(1, keepdim=True)
        w = -(delta * b).sum(1, keepdim=True) / denom.masked_fill(denom == 0, 1)
        return torch.lerp(jac[:, 1], jac[:, 0], w.clamp(0, 1).to(jac))
    return torch.stack([solve_mgda(j) @ j for j in jac])


def _perturbation(jac, h, delta, rho):
    """Eq. 14 with a cap for nearly orthogonal perturbations."""
    a = (jac * h[:, None]).sum(-1)
    b = (jac * delta).sum(-1)
    ratios = torch.where(b < 0, a / (-b).masked_fill(b >= 0, 1), torch.inf)
    limit = ratios.amin(dim=1, keepdim=True)
    gamma = torch.where(torch.isinf(limit), 0.01, rho * limit.clamp(0, 1))
    return gamma * delta


def _repulsion(y, sigma):
    # Mean over unordered pairs. Avoid a square root at coincident objectives.
    i, j = torch.triu_indices(len(y), len(y), 1, device=y.device)
    return torch.exp(-((y[i] - y[j]) / sigma).square().sum(1)).mean()


def _archive(x, y, size):
    """Keep complete Pareto ranks, truncating the boundary rank by crowding."""
    values = y.detach().cpu().double().numpy()
    order = []
    for front in NonDominatedSorting().do(values, n_stop_if_ranked=size):
        remaining = size - len(order)
        if len(front) > remaining:
            distances = calc_crowding_distance(values[front])
            front = front[np.argsort(-distances, kind="stable")[:remaining]]
        order.extend(front)
        if len(order) == size:
            break
    return x[order].detach()


class SPREADSolver:
    """Fit a conditional denoiser, then return a finite archive of minimizers.

    The input rows specify sample count and initial states. As in Algorithm 1
    there is no preference assignment. Training and line searches cost extra
    objective calls. The history records the archive before each reverse step.
    """

    solver_name = "SPREAD"

    def __init__(
        self,
        problem,
        *,
        n_epoch=50,
        step_size=0.5,
        seed=0,
        train_size=256,
        train_steps=256,
        width=32,
        depth=2,
        inner_steps=4,
        sigma=0.1,
        repulsion=1.0,
        rho=0.1,
        hv_ref=None,
        record_history=True,
    ):
        if getattr(problem, "n_cons", 0):
            raise ValueError("SPREAD requires an unconstrained box")
        if (
            any(
                type(v) is not int or v < 1
                for v in (n_epoch, train_size, train_steps, width, depth, inner_steps)
            )
            or width % 4
        ):
            raise ValueError("Positive counts and a width divisible by four are required")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        if not all(math.isfinite(v) for v in (step_size, sigma, repulsion, rho)) or (
            step_size <= 0 or sigma <= 0 or repulsion < 0 or not 0 <= rho < 1
        ):
            raise ValueError("Invalid SPREAD step, kernel width, repulsion or perturbation")
        self.problem, self.n_epoch, self.seed = problem, n_epoch, seed
        self.train_size, self.train_steps = train_size, train_steps
        self.width, self.depth = width, depth
        self.step_size, self.inner_steps = step_size, inner_steps
        self.sigma, self.repulsion, self.rho = sigma, repulsion, rho
        self.record_history = record_history
        if hv_ref is None:
            hv_ref = get_hv_ref(getattr(problem, "problem_name", None), problem.n_obj)
        self.hv_ref = np.array(hv_ref, dtype=float, copy=True)
        if self.hv_ref.shape != (problem.n_obj,) or not np.isfinite(self.hv_ref).all():
            raise ValueError("Invalid HV reference")

    def _values(self, x):
        y = self.problem.evaluate(x)
        self.calls += 1
        self.points += len(x)
        if not isinstance(y, torch.Tensor) or y.shape != (len(x), self.problem.n_obj):
            raise ValueError("SPREAD requires a tensor with one objective row per decision")
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite objectives")
        return y

    def _train(self, designs, alpha):
        with torch.no_grad():
            targets = self._values(designs)
        positives = targets[targets > 0]
        labels = targets + (positives.min() if positives.numel() else 1e-6)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            model = _DiT(designs.shape[1], targets.shape[1], self.width, self.depth).to(designs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(self.train_steps):
            idx = torch.randint(
                len(designs), (min(len(designs), 64),), generator=self.rng, device=designs.device
            )
            clean = designs[idx]
            times = torch.randint(
                self.n_epoch, (len(idx), 1), generator=self.rng, device=designs.device
            )
            noise = self._noise(clean)
            abar = alpha[times]
            noisy = abar.sqrt() * clean + (1 - abar).sqrt() * noise
            predicted = model(noisy, (times + 1).to(clean) / self.n_epoch, labels[idx])
            loss = (noise - predicted).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("SPREAD denoising loss is nonfinite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        return model.eval(), torch.stack(losses).cpu().numpy()

    def _noise(self, like):
        return torch.randn(like.shape, generator=self.rng, device=like.device, dtype=like.dtype)

    def _armijo(self, x, y, jac, g):
        eta = x.new_full((len(x), 1), self.step_size)
        accepted = torch.zeros_like(eta, dtype=torch.bool)
        with torch.no_grad():
            for _ in range(16):
                trial = (x - eta * g).clamp(self.low, self.high)
                slope = (jac * (trial - x)[:, None]).sum(-1)
                ok = (self._values(trial) <= y + 1e-4 * slope.clamp_max(0)).all(1, keepdim=True)
                accepted |= ok
                if accepted.all():
                    break
                eta = torch.where(accepted, eta, eta / 2)
        return eta * accepted

    def _guide(self, x):
        # Evaluate derivatives inside the differentiability box (e.g. ZDT1).
        x = x.detach().clamp(self.grad_low, self.grad_high).requires_grad_()
        y = self._values(x)
        grads = [torch.autograd.grad(col.sum(), x, retain_graph=True)[0] for col in y.unbind(1)]
        jac = torch.stack(grads, dim=1)
        if not torch.isfinite(jac).all():
            raise FloatingPointError("Nonfinite objective gradient")
        x, y = x.detach(), y.detach()
        g = _mgd(jac)
        eta = self._armijo(x, y, jac, g)
        delta = self._noise(x[0])
        delta = nn.functional.normalize(delta, dim=0)
        perturb = _perturbation(jac, g, delta, self.rho) if self.rho else torch.zeros_like(g)
        h = g
        if self.repulsion:
            # Fixed-step optimization of Eq. 13. Multiplying the loss by the
            # population size cancels the mean in the alignment term.
            h = torch.zeros_like(g)
            for _ in range(self.inner_steps):
                h = h.detach().requires_grad_()
                trial = (x - eta * (h + perturb)).clamp(self.grad_low, self.grad_high)
                energy = _repulsion(self._values(trial), self.sigma)
                loss = -(g * h).sum() + len(x) * self.repulsion * energy
                h = h - torch.autograd.grad(loss, h)[0] / self.inner_steps
            h = h.detach()
            if self.rho:
                perturb = _perturbation(jac, h, delta, self.rho)
        return (x - eta * (h + perturb)).clamp(self.low, self.high)

    @torch.enable_grad()
    def solve(self, x_init, *, training_designs=None):
        x = torch.as_tensor(x_init).detach().clone()
        if x.ndim != 2 or len(x) < 2 or x.shape[1] != self.problem.n_var:
            raise ValueError("Expected at least two decision vectors with n_var columns")
        if x.dtype not in (torch.float32, torch.float64):
            raise ValueError("Use float32 or float64 decisions")
        self.rng = torch.Generator(device=x.device).manual_seed(self.seed)
        self.calls = self.points = 0
        self.low, self.high = (
            x.new_tensor(np.asarray(v)) for v in (self.problem.lbound, self.problem.ubound)
        )
        self.grad_low = torch.as_tensor(getattr(self.problem, "gradient_lbound", self.low)).to(x)
        self.grad_high = torch.as_tensor(getattr(self.problem, "gradient_ubound", self.high)).to(x)
        if any(
            v.shape != (x.shape[1],) or not torch.isfinite(v).all()
            for v in (self.low, self.high, self.grad_low, self.grad_high)
        ) or (
            (self.low > self.grad_low).any()
            or (self.grad_high > self.high).any()
            or (self.grad_low >= self.grad_high).any()
        ):
            raise ValueError("Expected finite, ordered problem and derivative bounds")
        if not torch.isfinite(x).all() or (x < self.low).any() or (x > self.high).any():
            raise ValueError("Initial decisions outside the box or nonfinite")
        if training_designs is None:
            u = qmc.LatinHypercube(x.shape[1], seed=self.seed).random(self.train_size)
            designs = self.low + (self.high - self.low) * x.new_tensor(u)
        else:
            designs = torch.as_tensor(training_designs).detach().to(x)
            if (
                designs.ndim != 2
                or designs.shape[1] != x.shape[1]
                or not len(designs)
                or not torch.isfinite(designs).all()
                or (designs < self.low).any()
                or (designs > self.high).any()
            ):
                raise ValueError("Invalid training designs")

        archive = x
        archive_y = current_y = self._values(x).detach()
        population_indices = [0]
        beta, alpha = _schedule(self.n_epoch, x)
        model, losses = self._train(designs, alpha)
        indicator = HV(ref_point=self.hv_ref)
        history, volumes, norms = [], [], []
        for t in reversed(range(self.n_epoch)):
            if self.record_history:
                history.append(archive_y.cpu().numpy().copy())
                volumes.append(indicator.do(history[-1]))
            with torch.no_grad():
                time = x.new_full((len(x), 1), (t + 1) / self.n_epoch)
                noise = model(x, time, current_y)
                mean = (x - beta[t] * noise / (1 - alpha[t]).sqrt()) / (1 - beta[t]).sqrt()
                proposal = mean + beta[t].sqrt() * self._noise(x) if t else mean
            if not torch.isfinite(proposal).all():
                raise FloatingPointError("Nonfinite reverse diffusion proposal")
            candidate = self._guide(proposal)
            if self.record_history:
                norms.append(float((candidate - x).abs().max()))
            x = candidate
            current_y = self._values(x).detach()
            archive = _archive(torch.cat((archive, x)), torch.cat((archive_y, current_y)), len(x))
            population_indices.append(self.calls)
            archive_y = self._values(archive).detach()
        final = archive_y.cpu().numpy().copy()
        front = NonDominatedSorting().do(final, only_non_dominated_front=True)
        return dict(
            x=archive.cpu().numpy().copy(),
            y=final,
            nondominated_indices=front,
            n_iter=self.n_epoch,
            stop_reason="max_epochs",
            update_rule="spread",
            record_history=self.record_history,
            history_timing="pre_update",
            y_history=history,
            hv_history=volumes,
            hv_ref=self.hv_ref.copy(),
            step_norm_history=norms,
            denoising_loss=losses,
            population_indices=population_indices,
            point_evaluations=self.points,
        )
