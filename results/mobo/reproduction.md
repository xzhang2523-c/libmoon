# Reproducing the MOBO curves

[Results](README.md) · [Runner](../../scripts/mobo_comparison/run.py) · [Analysis](../../scripts/mobo_comparison/report.py) · [Tests](../../tests/test_mobo_comparison.py)

## MOBO-OSD and log HV difference

[Paper](https://papers.neurips.cc/paper_files/paper/2025/hash/18e780ccbd60697ea4a0184f1e680660-Abstract-Conference.html) · [Author implementation](https://github.com/LamNgo1/mobo-osd/tree/114195634070ba3e111f9b25c5edd041c8c78398) · [LibMOON solver](../../libmoon/solver/mobo/osd.py) · [Tests](../../tests/test_mobo_osd.py)

Run from the project root. This command replays the recorded objectives and rebuilds the log plot and CSV without fitting any GPs.

```bash
python -m scripts.mobo_comparison.log_gap --archive --output build/gap
```

To regenerate the 20 paired MOBO-OSD runs and the separate ten-seed VLMOP2 panel, choose fresh directories. Reduce `--workers` to run fewer independent seeds at once.

```bash
python -m scripts.mobo_comparison.run_osd --output build/paired --workers 5
python -m scripts.mobo_comparison.log_gap --runs build/paired --output build/gap-new
python -m scripts.mobo_comparison.osd --runs build/osd-paper --workers 5 --report build/paper
```

The plot combines [80 original runs](data/runs.npz), [20 MOBO-OSD runs](data/osd-runs.npz), [40 STAGE-BO and MOCOBO runs](data/coverage-runs.npz) and [20 JES runs](data/jes-runs.npz). For each problem and seed, all eight series have identical initial designs. The script checks the physical bounds, re-evaluates 32,000 objective pairs and compares the recorded HV with an independent area sweep. In the CSV, `PSL-DirHV-EI-upstream` is the original update and `PSL-DirHV-EI` is Plus.

For each seed, subtract observed HV at every completed batch from the continuous-front HV under $(1.2,1.2)$. Take the arithmetic mean and sample standard error across seeds **before** applying the log axis. The plot uses no smoothing, clipping or offset.

| Problem | Continuous HV | Integration |
| :-- | --: | :-- |
| ZDT1 | 1.10666667 | Subtract $1/3$ from $1.2^2$ for the square-root front. |
| RE21 | 1.27957440 | Integrate the historical normalized objectives on the three segments below. |
| VLMOP1 | 1.27333333 | Subtract $1/6$ from $1.2^2$ for $(t^2,(1-t)^2)$. |
| VLMOP2 | 0.78211559 | Integrate $(1-e^{-4t^2},1-e^{-4(1-t)^2})$ over $[0,1]$, including the final strip to the reference. |

For RE21, minimizing a positive weighted sum separates over the four bars. With $s=\sqrt{2}$ and $v=\min(st,3)$ the optimal design is $(\max(1,t),\max(s,v),s,v)$ for $1/s\le t\le3$. The bounds change at $1$ and $3/s$. The [integrator](../../scripts/mobo_comparison/log_gap.py) uses the same historical Torch scaling as the recorded observations. The tests cross-check all four integrals with dense fronts.

The last command follows the authors' VLMOP2 batch-four setting only. It uses $[-2,2]^5$, seeds 1–10, 20 scrambled Sobol points, 45 adaptive batches and reference $(1,1)$ with $HV^*=0.34211559$. Use `--report-only` with the same run directory to redraw it. The eight-dimensional comparison instead uses Latin hypercubes, seeds 0–4 and batches of five.

LibMOON uses independent exact Matérn-5/2 GPs with analytic derivatives and SciPy optimizers. The authors use BoTorch and GPyTorch. Our implementation minimizes directly, filters infeasible restarts and breaks ties deterministically for equal hypervolume contributions. The results are independent measurements. The 20 paired runs retained 39 finite GP fits that stopped without a success flag. No paired or five-dimensional run needed random fallback points or repeated an input. The measurements used CPU float64, Python 3.12, Torch 2.6, NumPy 1.26.4, SciPy 1.14.1 and pymoo 0.6.2. Optimizer trajectories can vary across platforms.

## JES

Tu et al., [Joint Entropy Search for Multi-Objective Bayesian Optimization](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4086fe59dc3584708468fba0e459f6a7-Abstract-Conference.html), NeurIPS 2022. [Authors' code](https://github.com/benmltu/JES) · [LibMOON adapter](../../libmoon/solver/mobo/jes.py) · [Tests](../../tests/test_mobo_jes.py)

Run the 20 searches in a fresh directory. The last command combines them with the seven archived curves.

```bash
python -m pip install -e ".[mobo-modern,dev]"
python -m scripts.mobo_comparison.run_osd --methods JES --workers 5 --output build/jes-paired
python -m scripts.mobo_comparison.log_gap --jes-runs build/jes-paired --output build/gap-jes
```

Each round fits independent GPs to standardized, negated losses on unit-box inputs. BoTorch draws eight paired Pareto sets and fronts using 1,024 Sobol candidates per draw. Each draw contributes up to eight nondominated pairs, capped by the shortest sampled front. We jointly optimize the diagonal JES lower bound (`LB2`) with 128 raw samples, five restarts and up to 100 iterations. The last batch uses the remaining budget. Only evaluations of the true objectives count toward FE.

In a preliminary run, the full-covariance `LB` estimator produced nonfinite initialization weights on RE21. We used `LB2` for all four problems and all five seeds. No preliminary runs enter the curves.

Across 505 adaptive batches, BoTorch retried the acquisition optimizer 153 times. In 49 cases it still reported a warning on the second attempt. We kept the returned candidates and all seeds. All acquisition values were finite. All 4,000 evaluations succeeded, with no repeated input within a run.

We used CPU float64 with Python 3.11.4, PyTorch 2.6.0, BoTorch 0.11.3, GPyTorch 1.12, NumPy 1.26.4, SciPy 1.14.1 and pymoo 0.6.2. Use `--archive` to replay the recorded observations without refitting.

## STAGE-BO and MOCOBO

Run from the repository root. Use a fresh directory for the 40 searches. The second command replays all eight series and writes the plot, CSV and compressed observations to the output directory.

```bash
python -m scripts.mobo_comparison.run_osd --methods STAGE-BO MOCOBO --workers 5 --output build/coverage
python -m scripts.mobo_comparison.log_gap --coverage-runs build/coverage --output build/coverage-report
```

These are independent LibMOON measurements under the [shared protocol](#protocol). Both implementations use CPU float64, independent exact Matérn-5/2 GPs on unit-box inputs, standardized targets and an L-BFGS-B fit limit of 80 iterations. Each acquisition uses predictions in the problem's original reporting units. The HV reference is used only for evaluation. We used Python 3.12, PyTorch 2.6 CPU, NumPy 1.26.4, SciPy 1.14.1 and pymoo 0.6.2. Both methods had 7 of 1,010 GP fits end without a success flag. All outputs were finite, all seeds were retained and no run repeated a design. Exact search paths can vary across numerical environments. Use `--archive` for the recorded trajectories.

### STAGE-BO

Yang, Katt and Kaski, [Multi-Objective Bayesian Optimization via Adaptive ε-Constraints Decomposition](https://proceedings.mlr.press/v306/yang26af.html), ICML 2026. [Authors' code](https://github.com/YangYaohong1/STAGE-BO/tree/0334f55958af1a197af5bed823b94c78dc68c867) · [LibMOON solver](../../libmoon/solver/mobo/stage_bo.py)

1. Draw one posterior path per objective using 256 random Fourier features and a Matheron correction. Approximate its front with [pymoo](https://pymoo.org/)'s NSGA-II (64 individuals, 24 generations). Only surrogate predictions enter this search.
2. Choose the front point farthest from its nearest observation in range-normalized objective space. Rotate the primary objective every query. Set the other upper bounds to the target coordinates, clipped to the best observed losses.
3. Maximize log constrained EI using the paper's independent Gaussian formulation, an auxiliary weight of 0.001 and the best feasible observed augmented loss. Start five L-BFGS-B searches from the sampled front and 256 scrambled Sobol candidates, with at most 60 iterations per restart.

The paper selects one point at a time. To match batches of five, we condition on each pending point's predictive mean with fixed kernel parameters, then draw fresh paths for the next slot. Only measured batches enter the archive and the next GP fit. Set `batch=1` for sequential selection. This implementation uses analytic cEI for deterministic objectives. The authors' code uses a noisy Monte Carlo acquisition.

### MOCOBO

Maus et al., [Covering Multiple Objectives with a Small Set of Solutions Using Bayesian Optimization](https://papers.neurips.cc/paper_files/paper/2025/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract-Conference.html), NeurIPS 2025. [Authors' code](https://github.com/nataliemaus/mocobo/tree/aa9a2e0e2f28ae1b6ab7e6068608a4f12850e882) · [LibMOON solver](../../libmoon/solver/mobo/mocobo.py)

For minimization the cover loss is $L(S)=\sum_{j=1}^T\min_{x\in S} f_j(x)$. We keep the best greedy cover of size $K$ seen so far. Each center gets 500 scrambled Sobol candidates inside its trust region. We draw one joint latent GP sample per objective over that pool and rank points by the positive decrease in cover loss after greedy reselection. Ties are randomized with the run seed. We split the batch across regions and credit a success only when a new point from that region enters an improved cover. The initial side length is 0.8, with expansion after 10 successes and contraction after 32 failures.

Here $T=2$ and $K=1$, so the score reduces to the sum of losses as discussed in the paper. HV scores all observations, including points outside the incumbent cover. These tests measure front coverage under that special case. The paper's high-dimensional experiments use several centers and approximate GP models. For a multi-center example with three objectives, see the [budget and resume test](../../tests/test_mobo_stage_coverage.py).

## Protocol

We follow [LibMOON §4.5 and Figure 7](https://arxiv.org/pdf/2409.02969#page=10) for the problems, initialization and total evaluation budget. The [upstream shell script](https://github.com/xzhang2523/LibMOON/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/solver/mobo/tester/run_mobo.sh) sets the variable dimension to eight and uses seeds 0–4. Its current loop names a different test problem, so we supply the four problems listed in Figure 7. The [Python driver](https://github.com/xzhang2523/LibMOON/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/solver/mobo/tester/run_dirhvego.py) uses batches of five.

| Problem | Variables | Initial FE | Full batches | Final batch | Total FE |
| :-- | --: | --: | --: | --: | --: |
| [ZDT1](../../libmoon/problem/synthetic/zdt.py) | 8 | 87 | 22 | 3 | 200 |
| [RE21](../../libmoon/problem/synthetic/re_problem.py) | 4 | 43 | 31 | 2 | 200 |
| [VLMOP1](../../libmoon/problem/synthetic/vlmop.py) | 8 | 87 | 22 | 3 | 200 |
| [VLMOP2](../../libmoon/problem/synthetic/vlmop.py) | 8 | 87 | 22 | 3 | 200 |

Each seed generates one Latin hypercube with $11n-1$ rows in the unit cube, then maps it to the problem bounds. Every method starts from identical decision vectors for the same problem and seed. One function evaluation (FE) returns both minimized objectives. Initial points and repeated queries count toward the 200 FE. We use LibMOON's objective scales throughout, including RE21's ideal–nadir transformation and factor of 0.5 on its first objective.

A Gaussian process with a Matérn 5/2 kernel is fitted for each objective at each acquisition round. [DirHV-EGO](../../libmoon/solver/mobo/methods/dirhvego_solver.py) searches over 200 directions with 50 MOEA/D generations including initialization. Both [PSL methods](../../libmoon/solver/mobo/methods/base_solver_pslmobo.py) fit a new network with two 256-unit hidden layers per round, using 1,000 Adam steps at 0.001, ten preferences per update and 1,000 candidates. [PSL-MOBO](../../scripts/mobo_comparison/greedy.py) uses a lower confidence bound coefficient of 0.1. Its greedy batch selector computes the added area of each candidate with a vectorized two-dimensional sweep. Tests compare these decisions with exhaustive HV scoring.

## Reference points

For a prefix of evaluated objective vectors $y_i$, we compute the area of the union of rectangles $[y_{i1},r_1] \times [y_{i2},r_2]$ for points satisfying $y_i \preceq r$. We calculate HV separately per seed and batch before taking the arithmetic mean and sample standard deviation. The plot holds each value until the next complete batch. The shaded interval is clipped at zero.

The [original metric](https://github.com/xzhang2523/LibMOON/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/metrics/metrics.py) uses $(1,1)$ for these problems. The caption specifies $(1.2,1.2)$. Both scores use exactly the same queries. For example, the continuous ZDT1 front has $f_2=1-\sqrt{f_1}$ and HV $r^2-1/3$ for a diagonal reference $(r,r)$ with $r \ge 1$. Its limiting HV is about 0.6667 under the source setting and 1.1067 under the caption setting. This explains the large difference in vertical scale.

## PSL-DirHV-EI updates

Let $e_j$ denote the marginal expected improvement of objective $j$. The two updates differ in the factor multiplying each objective gradient.

| Run identifier | Gradient used to train the preference network |
| :-- | :-- |
| `PSL-DirHV-EI-upstream` | $e_1 \nabla e_1 + e_2 \nabla e_2$ |
| `PSL-DirHV-EI` | $e_2 \nabla e_1 + e_1 \nabla e_2$ |

The first row reproduces the training rule in the [original code](https://github.com/xzhang2523/LibMOON/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/solver/mobo/methods/psldirhvei_solver.py). We isolate it in a [comparison subclass](../../scripts/mobo_comparison/historical.py). It differentiates half the sum of squared marginal EIs. The second row is the [current Plus product rule](../../libmoon/solver/mobo/methods/numerics.py) for $e_1 e_2$. Both score batch candidates using the product. The other two methods use the same runs throughout. We keep the Plus numerical safeguards and exact FE counts, so a bitwise match with the historical runs is not expected.

The [first-step check](data/first-step.csv) compares the maximum absolute gradient across ten preference directions and all decision coordinates for RE21 and ZDT1. The check uses the first batch of preferences, including two near-axis directions with components floored at $10^{-6}$. It records gradients with respect to the candidate decisions before the network backward pass. Run `python -m scripts.mobo_comparison.probe` to repeat it. This diagnostic refits only the initial surrogate and leaves every recorded run untouched.

## Regenerate from saved observations

Run from the repository root in an environment with the library installed. The report checks every decision against its bounds, replays the Latin hypercube, evaluates all recorded decisions again for verification, and independently checks the solver's saved HV against a planar area sweep. Verification never feeds back into training.

```bash
python -m pip install -e ".[mobo,dev]"
python -m scripts.mobo_comparison.report --archive results/mobo/data/runs.npz --output work/mobo-check
python -m pytest -q tests/test_mobo_comparison.py tests/test_mobo.py
```

## Rerun the optimizers

```bash
python -m scripts.mobo_comparison.run --output work/mobo-runs --workers 4
python -m scripts.mobo_comparison.report --runs work/mobo-runs --output work/mobo-report
```

Use a fresh output directory. To distribute jobs, select disjoint subsets with `--methods`, `--problems` or `--seeds` and pass the resulting directories together after `--runs`. The report requires the 60 main runs and all 20 update checks. It prints Markdown tables and exports the plots, aggregate CSVs and compressed archive.

The CPU runs used two server environments. [Diagnostics](data/diagnostics.csv) records package versions, duplicate inputs, all scikit-learn convergence warnings and the subset concerning L-BFGS termination. A GP can hit a kernel bound or return parameters after a line search warning. We retained those fits and all seeds. Numerical differences between installed versions can change later acquisitions. The archived data provide a fixed basis for regenerating the figures.

## Data layout

- [runs.npz](data/runs.npz) stores each run under `{problem}_{method}_{seed}/`. Keys `x` and `y` contain the decisions and objective pairs in evaluation order. Keys `fe`, `hv` and `metadata` give the batch endpoints, caption-reference scores and JSON configuration. Load with `allow_pickle=False`.
- [osd-runs.npz](data/osd-runs.npz) and [coverage-runs.npz](data/coverage-runs.npz) use those same five fields. The latter includes STAGE-BO thresholds, MOCOBO trust regions and final cover indices in `metadata`.
- [jes-runs.npz](data/jes-runs.npz) uses the same fields. Its metadata records the JES settings, batch sizes, retained Pareto points per draw and acquisition values.
- [log-hv-difference.csv](data/log-hv-difference.csv) gives the continuous-front reference HV, individual gaps, mean gap and standard error at each checkpoint for all eight series.
- [curves.csv](data/curves.csv) contains one row per problem, method, diagonal reference coordinate and FE checkpoint, including five individual seed values.
- [final.csv](data/final.csv) selects FE 200 for both references. Table values are rounded only for display.
