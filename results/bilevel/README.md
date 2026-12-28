# Bilevel MOO on synthetic Pareto fronts

[All results](../README.md) · [Solver formulas](../../academic/bilevel.md) · [Runs](runs.json) · [Per-seed scores](summary.json) · [Reproduction](#reproduction)

We compared MOML, FORUM, WC-MHGD and WC-penalty on the two problems with a bounded Pareto front in [Zhang et al., ICML 2026](https://proceedings.mlr.press/v306/zhang26er.html), [Appendix G, Figure 21](https://arxiv.org/html/2605.09094v1#A7). Both objectives are minimized.

## Pareto fronts

![Terminal objective pairs from all six seeds against the two exact Pareto fronts, with one column per solver](figures/pf_comparison.png)

Each marker shows a solver's final objective pair. The line is the analytical Pareto front (PF). We kept every output, including dominated points, overlaps and lower-level residuals. The plots use the same scale within each row. [Vector PDF](figures/pf_comparison.pdf)

**WC-penalty had the lowest mean IGD on both problems.** On the quartic problem it covered the front more evenly than MOML or FORUM, whose solutions clustered near the endpoints. On the circle, WC-MHGD reached five distinct locations to plotting precision despite using 11 preferences. With a zero reference, the two weighted objectives can balance on that front only for weights between about 0.315 and 0.685. More extreme weights favor the endpoints for both WC methods.

![Four methods on the same axes for seed 0, with 26 starts on the quartic problem and 11 on the unit circle](figures/pf_seed0.png)

Seed 0 shows the four methods from matched initial conditions. Several starts can reach the same point. [Vector PDF](figures/pf_seed0.pdf)

## Coverage and feasibility

| Problem | Method | IGD ↓ | IGD at exact response ↓ | Mean residual ↓ | Max residual ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Quartic | MOML | 0.084589 ± 0.017384 | 0.080692 ± 0.017081 | 1.86e-03 | 4.43e-03 |
| Quartic | FORUM | 0.065010 ± 0.008567 | 0.065010 ± 0.008567 | 5.61e-07 | 1.85e-06 |
| Quartic | WC-MHGD | 0.033932 ± 0.001262 | 0.033365 ± 0.001183 | 1.17e-04 | 1.61e-04 |
| Quartic | WC-penalty | 0.022643 ± 0.000021 | 0.022642 ± 0.000023 | 1.68e-06 | 4.07e-05 |
| Circle | MOML | 0.232231 ± 0.044283 | 0.232231 ± 0.044283 | 1.37e-17 | 1.11e-16 |
| Circle | FORUM | 0.238883 ± 0.032636 | 0.238883 ± 0.032636 | 8.58e-17 | 2.44e-15 |
| Circle | WC-MHGD | 0.182050 ± 0.000000 | 0.182050 ± 0.000000 | 0.00e+00 | 0.00e+00 |
| Circle | WC-penalty | 0.175100 ± 0.008728 | 0.173479 ± 0.011082 | 5.50e-04 | 2.05e-02 |

We computed inverted generational distance (IGD) separately for each seed. For each of 2,001 evenly spaced parameter values on the exact front, we measured the Euclidean distance to the nearest returned objective pair and averaged the distances. Each IGD column gives the mean ± population standard deviation across six seeds. The scales differ between problems. The panels pool points for display only.

The second IGD column reevaluates the same upper decisions $x$ at the exact lower response $y^*(x)$, without clipping $x$ to the Pareto set. This diagnostic separates the effect of an approximate lower solution from the spread of the upper decisions. The plots and first IGD column use the returned $(x,y)$. Residuals are $\lVert\nabla_y g(x,y)\rVert_2$ over all returns for that row.

## Problems

### Quartic lower level

[Figure 21(b)](https://arxiv.org/html/2605.09094v1#A7) uses a scalar $x$ and three lower variables.

$$
g(x,y)=\tfrac12(y_1-x)^2+\tfrac12(y_2-x)^2+\tfrac14 y_3^4,
\qquad F_i(x,y)=(y_1-i)^2+(y_2-x)^2+y_3^2,\quad i=1,2.
$$

The unique lower solution is $y^*(x)=(x,x,0)$. The Pareto set has $1\le x\le2$ and the front is $((x-1)^2,(x-2)^2)$. The lower Hessian has a zero eigenvalue at the solution. This is outside WC-MHGD's strong convexity assumption. We kept the original quartic term and report WC-MHGD here as a stress test.

### Unit circle

[Figure 21(a)](https://arxiv.org/html/2605.09094v1#A7) is an equality-constrained problem with $z_1^2+z_2^2=1$.

$$
F(z)=\left((z_1-2)^2+(z_2-1)^2,\ (z_1-2)^2+(z_2+1)^2\right).
$$

For a common bilevel interface, we used $g(x,y)=\tfrac12(y-x)^2$ and $z=(\cos y,\sin y)$. Every angle gives a feasible point on the circle and $y^*(x)=x$. This preserves the feasible objective set and changes the optimization path from the paper's direct equality-constrained formulation. The residual measures agreement between the angles. The exact front is

$$
(6-4\cos x-2\sin x,\ 6-4\cos x+2\sin x),\qquad
-\arctan(1/2)\le x\le\arctan(1/2).
$$

The first example in Appendix G illustrates a regularity assumption. With $x=-y^3$, both $y$ and $y+1$ can decrease without bound, so it has no Pareto-optimal point.

## Reproduction

We ran **888 solves** in CPU float64 with Python 3.11.4, PyTorch 2.9.1+cu129 and NumPy 1.26.4. Seeds 0–5 determine the starts. For each seed, all four methods share 26 starts on the quartic problem and 11 on the circle. The two WC solvers each use one preference $(w,1-w)$ per start, with $w$ evenly spaced from 0.001 to 0.999 and reference $(0,0)$. MOML and FORUM use multiple starts without preference input.

- **Quartic** — Draw $x_0$ uniformly on $[0,3]$. Perturb the first two components of $y^*(x_0)$ independently by uniforms on $[-0.25,0.25]$ and draw the third on $[-0.3,0.3]$.
- **Circle** — Draw $x_0$ uniformly on $[-\pi/2,\pi/2]$ and perturb $y^*(x_0)$ by a uniform draw on $[-0.25,0.25]$.

These are LibMOON runs with solver-specific settings. The comparison measures coverage at the stated budgets. Iteration counts and per-step costs differ.

| Solver | Quartic iterations / step | Circle iterations / step | Other settings |
| --- | ---: | ---: | --- |
| MOML | 60 / 0.2 | 60 / 0.1 | 12 inner steps on quartic, 1 on circle |
| FORUM | 200 / 0.1 | 200 / 0.1 | 1 inner step, $\rho=1$ |
| WC-MHGD | 160 / 0.2 | 140 / 0.1 | 1 inner step, $u=4$, up to 3 and 2 CG steps respectively |
| WC-penalty | 6,000 / 0.0045 | 3,200 / 0.004 | $u=10$, $v=16$ |

The first three methods use an inner step size of 1. From the repository root with LibMOON, NumPy, PyTorch, Matplotlib and pytest installed, run the [experiment](../../scripts/bilevel_fronts.py) and [checks](../../tests/test_bilevel_fronts.py).

```bash
# Rerun all four methods into a separate directory. Adjust worker count as needed.
python -m scripts.bilevel_fronts --workers 14 --output build/bilevel

# Validate the recorded solutions and regenerate both plots and the summary.
python -m scripts.bilevel_fronts --plot-only --output results/bilevel
python -m pytest -q tests/test_bilevel.py tests/test_bilevel_fronts.py
```
