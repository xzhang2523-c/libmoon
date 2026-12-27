# <img src="docs/figures/libmoon-plus.png" width="48" height="48" align="middle" alt=""> LibMOON+

[![LibMOON documentation](docs/figures/badges/docs.svg)](https://libmoondocs.readthedocs.io/en/latest/) [![License: MIT](docs/figures/badges/license.svg)](LICENSE) [![Bundled package: 0.2.2](docs/figures/badges/version.svg)](packages/) [![Python 3.11 or later](docs/figures/badges/python.svg)](setup.py) [![PyTorch 2.2.1 through 2.6.x](docs/figures/badges/pytorch.svg)](setup.py) [![Original LibMOON paper at NeurIPS 2024](docs/figures/badges/paper.svg)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html) [![VLMOP2 results and metric formulas](docs/figures/badges/benchmark.svg)](#pareto-solutions-on-vlmop2)

[![libmoon on PyPI](https://img.shields.io/pypi/v/libmoon.svg?label=PyPI)](https://pypi.org/project/libmoon/)

LibMOON+ is a PyTorch library for multi-objective optimization. Use a gradient solver, learn a conditional Pareto set, choose expensive queries, or train multi-objective control policies. The Python import is `libmoon`.

**Start here** · [Workflows and optional dependencies](docs/SUPPORTED_USER_WORKFLOWS.md) · [API](docs/API_REFERENCE.md) · [Verification](docs/CURRENT_SOFTWARE_EVIDENCE.md) · [Results](results/README.md) · [方法公式](academic/README.md) · [中文扩展说明](docs/EXTENSIONS_SINCE_NEURIPS2024.md)

For collaboration or questions, contact [xzhang2523-c@my.cityu.edu.hk](mailto:xzhang2523-c@my.cityu.edu.hk) or join the [QQ group](#contact).

## Supported solvers and problems

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview/solvers-dark.svg">
  <img src="docs/figures/overview/solvers.svg" alt="LibMOON+ solver and problem families. Zero-order MOO includes ES-LS, ES-MGDA, MOEA/D, NSGA-II and SMS-EMOA. SVH-PSL is a Pareto set learner. SPREAD supports finite-set and offline optimization. 49 synthetic benchmarks include DTLZ1–7, MaF1–15 and WFG1–9. The RE suite has 16 engineering problems.">
</picture>

[4K PNG](docs/figures/overview/solvers-4k.png) · [Light SVG](docs/figures/overview/solvers.svg) · [Dark SVG](docs/figures/overview/solvers-dark.svg)

**[Problem catalog](docs/PROBLEM_CATALOG.md)** · [49 synthetic benchmarks](docs/PROBLEM_CATALOG.md#synthetic-benchmarks) · [16 engineering problems](docs/PROBLEM_CATALOG.md#engineering-benchmarks)

RE objectives use fixed reference-front normalization by default. Pass `normalize=False` for raw values. Synthetic problems keep their standard objective scales.

**[Results by module](results/README.md)** · [Finite-set MOO](#pareto-solutions-on-vlmop2) · [Zero-order MOO](results/zero-order/README.md) · [PSL](results/PSL/README.md) · [MOBO](results/mobo/README.md) · [MORL](results/morl/README.md) · [MTL](results/mtl/README.md)

A dot marks a family with a [recorded run](docs/EVALUATION_RESULTS.md) or a worked example. A dash means no example is shown. **Many** covers [ManyObjective](docs/MANY_OBJECTIVE_WORKFLOW.md) problems with three or more objectives. Zero-order MOO covers the RE21 truss in the [ES benchmark](results/zero-order/README.md#objective-pairs) and three-objective DTLZ2 in the [MOEA benchmark](results/moea/README.md#hypervolume). MOBO under MTL covers [hyperparameter search on Adult](docs/ADULT_MOBO.md).

| Method family | Supported methods | Examples and results |
| --- | --- | --- |
| [Finite-set MOO](academic/finite.md) | [SPREAD][paper-spread], [MosT][paper-most], [PMGDA][paper-pmgda], [EPO][paper-epo], [MGDA-UB][paper-mgda-ub], [Box-MGDA][paper-box-mgda]†, [HVGrad][paper-hvgrad], [MOO-SVGD][paper-moo-svgd], [PMTL][paper-pmtl], [UMOD][paper-umod], [Random][paper-random], [DominanceRefiner][paper-dominancerefiner]† | [SPREAD example](examples/spread.py) · [MosT example](examples/most.py) · [VLMOP2 solutions](#pareto-solutions-on-vlmop2) |
| [Scalarization](academic/scalarization.md) | [LS][paper-ls], [Tche][paper-tche], [mTche][paper-mtche], [SmoothTche][paper-smoothtche], [Soft-mTche][paper-soft-mtche]†, [AASF][paper-aasf]†, [PNorm][paper-pnorm], [PBI][paper-pbi], [COSMOS][paper-cosmos], [InvAgg][paper-invagg]† | [Aggregation example](#solve-a-problem-with-three-preferences) · [VLMOP2 solutions](#pareto-solutions-on-vlmop2) |
| [Pareto set learning (PSL)](academic/psl.md) | [SVH-PSL][paper-svh-psl], [HyperNet][paper-hypernet], [LORPMAN][paper-lorpman], [DOMOO][paper-domoo], [PSL-HV1][paper-psl-hv1], [PSL-HV2][paper-psl-hv2], [LS][paper-ls], [Tche][paper-tche], [SmoothTche][paper-smoothtche], [COSMOS][paper-cosmos], [EPO][paper-epo], [PMGDA][paper-pmgda] | [SVH-PSL example](examples/svh_psl.py) · [HyperNet vs LORPMAN](results/PSL/README.md#hypernet-vs-lorpman) · [VLMOP2](results/PSL/README.md#vlmop2) |
| [Offline MOO](academic/offline.md) | [DOMOO][paper-domoo], [Offline SPREAD][paper-spread] | [DOMOO example](examples/domoo.py) · [SPREAD from fixed data](examples/offline_spread.py) |
| [Multi-task gradient rules](academic/multitask.md) | [MGDA][paper-mgda], [PCGrad][paper-pcgrad], [CAGrad][paper-cagrad], [FairGrad][paper-fairgrad], [FAMO][paper-famo], [Nash-MTL][paper-nash-mtl], [SDMGrad][paper-sdmgrad] | [Custom training loop](docs/CUSTOM_NEURAL_WORKFLOW.md) · [MTL results](results/mtl/README.md) |
| [Bayesian optimization (MOBO)](academic/black-box.md#dirhv-ego) | [SMOG][paper-smog], [DirHV-EGO][paper-dirhv-ego], [PSL-DirHV-EI][paper-psl-dirhv-ei], [PSL-MOBO][paper-psl-mobo], [qLogEHVI][paper-qlogehvi], [qLogNParEGO][paper-qlognparego]† | [SMOG example](examples/smog.py) · [Five-seed HV curves](results/mobo/README.md#hypervolume-curves) |
| [Zero-order MOO (ZO-MOO)](docs/ZEROTH_ORDER_WORKFLOW.md) | [ES-LS][paper-es-ls]†, [ES-MGDA][paper-es-mgda]†, [MOEA/D][paper-moea-d], [NSGA-II][paper-nsga-ii], [SMS-EMOA][paper-sms-emoa] | [ES curves](results/zero-order/README.md#hypervolume-curves) · [Final iterates](results/zero-order/README.md#final-iterates) · [MOEA example](examples/moea.py) · [MOEA curves](results/moea/README.md#hypervolume) |
| [Other value-only search](academic/black-box.md) | [MOEA/D-PFL][paper-moea-d-pfl]†, [Sobol][paper-sobol] | [Query budgets](docs/VALUE_ONLY_EA.md) · [Sobol baseline](results/zero-order/README.md#hypervolume-curves) |
| [Reinforcement learning (MORL)](academic/morl.md) | [PPO][paper-ppo] ([LS][paper-ls], [mTche][paper-mtche], [PMGDA][paper-pmgda]), [PG-MORL][paper-pg-morl], [MORL/D][paper-morl-d], [CAPQL][paper-capql], [GPI-LS][paper-gpi-ls] | [MO-Ant](results/morl/README.md#mo-ant) · [MO-HalfCheetah](results/morl/README.md#mo-halfcheetah) |

Method names link to papers. † marks a variant linked to its underlying method or related work.

[paper-svh-psl]: https://ojs.aaai.org/index.php/AAAI/article/view/34167
[paper-spread]: https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb74d3d956cc960f693716b3595593d7-Abstract-Conference.html
[paper-most]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/8d6f2ca7efed7db6f4cc585a025dae2a-Abstract-Conference.html
[paper-pmgda]: https://arxiv.org/abs/2402.09492
[paper-epo]: https://proceedings.mlr.press/v119/mahapatra20a.html
[paper-mgda-ub]: https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html
[paper-box-mgda]: https://optimization-online.org/2009/09/2410/ "Projected gradient methods for constrained vector optimization"
[paper-hvgrad]: https://arxiv.org/abs/2102.04523
[paper-moo-svgd]: https://proceedings.neurips.cc/paper/2021/hash/7bb16972da003e87724f048d76b7e0e1-Abstract.html
[paper-pmtl]: https://proceedings.neurips.cc/paper/2019/hash/685bfde03eb646c27ed565881917c71c-Abstract.html
[paper-umod]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/040d3b6af368bf71f952c18da5713b48-Abstract.html
[paper-random]: https://arxiv.org/abs/2111.10603
[paper-dominancerefiner]: https://www.gams.com/modlib/adddocs/epscm.pdf "Related formulation — the epsilon-constraint method"
[paper-ls]: https://arxiv.org/pdf/2409.02969#page=11 "LibMOON, Appendix A.2, Eq. (4) — linear scalarization"
[paper-tche]: https://ieeexplore.ieee.org/abstract/document/4358754 "MOEA/D, Section II.B — Tchebycheff approach"
[paper-mtche]: https://ieeexplore.ieee.org/abstract/document/7927726
[paper-smoothtche]: https://proceedings.mlr.press/v235/lin24y.html
[paper-soft-mtche]: https://proceedings.mlr.press/v235/lin24y.html "Smooth Tchebycheff scalarization with reciprocal weights in LibMOON+"
[paper-aasf]: https://arxiv.org/pdf/2409.02969#page=12 "LibMOON, Appendix A.2, Eq. (10) — LibMOON+ smooths the maximum"
[paper-pnorm]: https://arxiv.org/pdf/2409.02969#page=12 "LibMOON, Appendix A.2, Eq. (9) — weighted p-norm"
[paper-pbi]: https://ieeexplore.ieee.org/abstract/document/4358754 "MOEA/D, Section II.C — penalty-based boundary intersection"
[paper-cosmos]: https://arxiv.org/abs/2103.13392
[paper-invagg]: https://arxiv.org/abs/1506.01113 "Related objective — maximizing the product of reference gaps"
[paper-hypernet]: https://arxiv.org/abs/2010.04104
[paper-lorpman]: https://proceedings.mlr.press/v235/chen24x.html
[paper-domoo]: https://arxiv.org/abs/2606.15115
[paper-psl-hv1]: https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=5 "Hypervolume Maximization, Eq. (7) — rays from the reference point"
[paper-psl-hv2]: https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=5 "Hypervolume Maximization, Eq. (8) — rays from the ideal point"
[paper-mgda]: https://www.numdam.org/item/CRMATH_2012__350_5-6_313_0/
[paper-pcgrad]: https://arxiv.org/abs/2001.06782
[paper-cagrad]: https://arxiv.org/abs/2110.14048
[paper-fairgrad]: https://proceedings.mlr.press/v235/ban24a.html
[paper-famo]: https://arxiv.org/abs/2306.03792
[paper-nash-mtl]: https://proceedings.mlr.press/v162/navon22a.html
[paper-sdmgrad]: https://arxiv.org/abs/2305.18409
[paper-smog]: https://arxiv.org/abs/2601.22131v2
[paper-dirhv-ego]: https://ieeexplore.ieee.org/abstract/document/10093980
[paper-psl-dirhv-ei]: https://arxiv.org/pdf/2409.02969#page=6 "LibMOON, Section 3.4 — combining PSL and directional hypervolume improvement"
[paper-psl-mobo]: https://arxiv.org/abs/2210.08495
[paper-qlogehvi]: https://arxiv.org/abs/2310.20708
[paper-qlognparego]: https://arxiv.org/abs/2105.08195 "Noisy ParEGO with the log acquisition used in LibMOON+"
[paper-es-ls]: https://arxiv.org/abs/1703.03864 "Antithetic evolution strategies applied to a weighted sum"
[paper-es-mgda]: https://www.mdpi.com/2227-7390/13/4/627 "Related work on zeroth-order multi-gradient descent"
[paper-sms-emoa]: https://www.sciencedirect.com/science/article/pii/S0377221706005443
[paper-nsga-ii]: https://ieeexplore.ieee.org/abstract/document/996017
[paper-moea-d]: https://ieeexplore.ieee.org/abstract/document/4358754
[paper-moea-d-pfl]: https://arxiv.org/abs/2402.09486 "UMOEA/D — Pareto front learning for decomposition"
[paper-sobol]: https://www.mathnet.ru/eng/zvmmf7334
[paper-ppo]: https://arxiv.org/abs/1707.06347
[paper-pg-morl]: https://proceedings.mlr.press/v119/xu20h.html
[paper-morl-d]: https://arxiv.org/abs/2311.12495
[paper-capql]: https://mlanthology.org/iclr/2023/lu2023iclr-multiobjective/
[paper-gpi-ls]: https://arxiv.org/abs/2301.07784

The [multi-task learning (MTL) results](results/mtl/) cover MultiMNIST, Multi-Fashion-MNIST and fairness classification on Credit, Adult and COMPAS.

The [MORL study](results/morl/) compares LS, mTche and PMGDA on MO-Ant and MO-HalfCheetah with six preference rays and six training seeds. PMGDA uses **σ = 0.10** on both tasks. See [how preference correction differs from mTche](results/morl/#why-tune-sigma).

## Pareto solutions on VLMOP2

The red curve shows the true Pareto front. Black dots mark the eight solutions from seed 0, and dashed rays show the target preferences. PMGDA places a solution near each ray, while the linear scalarization (Agg-LS) concentrates solutions at the two ends of the front.

![Ten solvers on VLMOP2, with PMGDA in the first panel](docs/figures/vlmop2/pareto-solutions.png)

We ran each solver for 500 steps at a step size of 0.01, with ten decision variables initialized uniformly in [−0.25, 0.25]. The table reports the mean and population standard deviation over five seeds (0–4). Hypervolume uses the reference point (1, 1).

![Five-seed results for eleven solvers on VLMOP2. PMGDA achieved a mean hypervolume of 0.281 and a mean preference angle of 0.417 degrees.](docs/figures/vlmop2/solver-metrics.png)

## Pareto set learning on VLMOP2

[Reproduce the benchmark](academic/vlmop2-psl.md) · [Training and evaluation code](scripts/vlmop2_psl/) · [Regression tests](tests/test_vlmop2_psl.py) · [PSL 公式](academic/psl.md) · [PSL 理论](academic/psl-theory.md)

Each method trains a network to map a preference vector to a decision. We trained each network for 3,000 Adam steps with a batch size of 128 and a learning rate of 0.001, then evaluated it at 20 evenly spaced preferences.

The panels show seed 0. Each thin line connects a preference (blue, scaled by 0.4 for display) to the predicted objectives (orange). The red curve is the true Pareto front.

![Six Pareto set learning methods on VLMOP2. EPO and PMGDA cover the front, while Agg-LS clusters near the endpoints.](docs/figures/vlmop2/psl-solutions.png)

Across five seeds (0–4), EPO and PMGDA both reached a mean hypervolume of 0.319. Agg-LS spanned nearly the full range of each objective but left the middle of the front empty, giving a mean hypervolume of 0.044.

![Nine metrics for six Pareto set learning methods, reported as mean (population standard deviation). Mean preference angles were 0.336 degrees for EPO and 0.343 degrees for PMGDA.](docs/figures/vlmop2/psl-metrics.png)

## Metric formulas

The first experiment uses $n=8$ solutions per seed and Pareto set learning (PSL) uses $n=20$. For each seed we pair the final objective vectors $y_i$ with their original preference vectors $p_i$ in row order. Both objectives are minimized. The preferences are $p_i=(w_i,1-w_i)$ with $w_i$ equally spaced from 0.01 to 0.99. Write $u_i=p_i/\lVert p_i\rVert_2$ for a unit direction and $a_i=y_i^\top u_i$ for the projection onto it.

Let $d_{ij}=\lVert y_i-y_j\rVert_2$, $d_i=\min_{j\ne i}d_{ij}$ and $\bar d=\frac{1}{n}\sum_i d_i$. For Sparsity, sort each objective separately across the $m$ nondominated solutions. Write $z_{k,j}$ for the $k$-th smallest value of objective $j$.

For HV, list the same nondominated points as $(x_k,v_k)$ in order of increasing first objective and set $x_{m+1}=1$. Each point contributes one vertical strip of width $x_{k+1}-x_k$ and height $1-v_k$.

| Metric | Formula for one seed | Interpretation |
| --- | --- | --- |
| $\ell_{\min}$ ↑ | $\min_{i\ne j} d_{ij}$ | Distance between the closest pair. |
| $s\ell_{\min}$ ↑ | $-\frac{1}{20}\log\left(\sum_{i\ne j}\exp(-20d_{ij})\right)$ | Smooth minimum over all $n(n-1)$ ordered pairs. It can be negative. |
| Spacing ↓ | $\sqrt{\frac{1}{n}\sum_i(d_i-\bar d)^2}$ | Population standard deviation of nearest-neighbor distances. |
| Sparsity ↓ | $\frac{1}{m-1}\sum_{j=1}^{2}\sum_{k=1}^{m-1}(z_{k+1,j}-z_{k,j})^2$ | Squared gaps along the front. Defined as zero for $m\le 1$. |
| HV ↑ | $\sum_{k=1}^{m}(x_{k+1}-x_k)(1-v_k)$ | Area dominated up to $(1,1)$. Each strip counts once. |
| IP ↓ | $\frac{1}{n}\sum_i y_i^\top p_i$ | Mean inner product using the original preference weights. |
| Cross Angle ↓ | $\frac{180}{\pi n}\sum_i\arccos\left(\frac{a_i}{\lVert y_i\rVert_2}\right)$ | Mean angle to the assigned preference ray, in degrees. |
| PBI ↓ | $\frac{1}{n}\sum_i\left(a_i+5\lVert y_i-a_i u_i\rVert_2\right)$ | Mean projection plus five times the perpendicular distance. |
| Span ↑ (PSL) | $\min_{j=1,2}(\max_i y_{ij}-\min_i y_{ij})$ | Smaller of the two objective ranges. |

For five seed scores $b_s$, each cell shows $\bar b=\frac{1}{5}\sum_{s=0}^4 b_s$ with $\sqrt{\frac{1}{5}\sum_{s=0}^4(b_s-\bar b)^2}$ in parentheses. Bold marks the highest (↑) or lowest (↓) unrounded mean.

Identical points can give zero Spacing, so check HV and the plot as well. The first table reports raw Spacing and Sparsity. The PSL table multiplies both by 100, following [`compute_indicators`](libmoon/metrics/metrics.py). Both experiments use the same HV reference point (1, 1).

## Install the bundled wheel

Start in the repository root with a new Python 3.11 environment. The commands below use Linux and CPU PyTorch. On Windows, activate with `.venv\Scripts\Activate.ps1`. Use the packaged files under `packages/` from this checkout together. Different development builds share version `0.2.2`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install packages/libmoon-0.2.2-py3-none-any.whl
python -m pip check
```

To build from source, run `python -m pip install .` in a clean environment with PyTorch installed. For a packaged source installation, use `python -m pip install packages/libmoon-0.2.2.tar.gz`. The [CPU constraints](constraints/cpu-tested.txt) record a previously tested configuration. Optional backends have their own requirements.

## Solve a problem with three preferences

```python
import torch
from libmoon.util import get_problem
from libmoon.solver.gradient.methods.base_solver import GradAggSolver

problem = get_problem("ZDT1", n_var=5)
prefs = torch.tensor([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]], dtype=torch.float64)
x_init = torch.full((3, 5), 0.5, dtype=torch.float64)
solver = GradAggSolver(problem, prefs, agg_name="Tche", step_size=0.01,
                       n_epoch=30, tol=None, hv_ref=[1.2, 10.0])
result = solver.solve(x_init)
print(result["y"])  # One objective vector per solution.
```

Each row of `result["y"]` contains two objectives for one decision vector. For a file-based example, use separate processes to save and independently check the result. No dataset or GPU is needed.

```bash
python -I examples/synthetic_workflow.py --method tche --device cpu --epochs 30 --output build/first-run/result.npz
python -I examples/synthetic_workflow.py --verify build/first-run/result.npz
python -I scripts/verify_results.py
```

## Choose a workflow

| Available inputs | Entry point | What you can keep |
|---|---|---|
| Differentiable objectives | [Built-in and custom solvers](docs/EXTENDING_LIBMOON.md) | Decisions, objective vectors and optional histories |
| Conditional model | [PSL](docs/INHERITED_PSL_MOBO_WORKFLOWS.md) and [image workflows](docs/MULTIMNIST_CONDITIONAL_PSL.md) | Trained predictor and optimizer state |
| Objective values and box bounds | [Zero-order MOO](docs/ZEROTH_ORDER_WORKFLOW.md) · [MOEA](docs/VALUE_ONLY_EA.md#moea-on-a-libmoon-problem) | Evaluated decisions, nondominated solutions and hypervolume |
| Expensive evaluations | [MOBO](docs/MOBO_BOUNDED_WORKFLOW.md) and [value-only search](docs/VALUE_ONLY_EA.md) | Counted queries and resumable state |
| Continuous control | [MORL](docs/MORL_BASELINES.md) and [GPI-LS](docs/GPI_LS_WORKFLOW.md) | Policies, replay state and interaction counts |
| Your own model and losses | [Neural example](docs/CUSTOM_NEURAL_WORKFLOW.md) | Model, optimizer and sampler state |

For modern Bayesian optimization, add `python -m pip install "packages/libmoon-0.2.2-py3-none-any.whl[mobo-modern]"`. Other extras include `images`, `value-only-ea` and `morl-gpils`. The full control stack is tested on Linux. Supply real datasets separately as described in the [dataset notes](libmoon/third_party/DATASETS.md). Only load trusted checkpoints.

## 版本与复核

本仓库保留 `libmoon` 包名和 `0.2.2` 版本号。请用同一提交的安装包、示例和说明，按 `packages/SHA256SUMS` 核对文件摘要后安装。可直接运行上面的 CPU 示例，再用第二个进程读回并复核目标值。

[结果表](docs/EVALUATION_RESULTS.md)区分实际验收的运行、不可行的求解、同一路径的不同评价与应用级模型数。复核脚本只读取随库指标，不加载数据集或训练模型。历史数值仍属于各自的运行版本。

[License](LICENSE) · [Third-party notices](libmoon/third_party/README.md)

## Development

See [testing and private build checks](docs/TESTING.md) for the platform matrix,
coverage gates and build commands. Run `python -I scripts/verify_bundle.py` to compare
the bundled archives to this checkout before installation. The [RE37 EPO guide](docs/RE37_EPO.md)
explains how to capture a failed linear program and verify an infeasibility report.

## Contact

For collaboration or questions, contact Xiaoyuan Zhang at [xzhang2523-c@my.cityu.edu.hk](mailto:xzhang2523-c@my.cityu.edu.hk).

**QQ group**

<p align="center">
  <img src="img/qq_group.jpg" alt="LibMOON QQ group QR code" width="200">
</p>

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=xzhang2523/libmoon&type=Date)](https://star-history.com/#xzhang2523/libmoon&Date)

## Citation

If you find our work useful, please cite [LibMOON](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html).

```bibtex
@inproceedings{NEURIPS2024_03ce7122,
  author    = {Zhang, Xiaoyuan and Zhao, Liang and Yu, Yingying and Lin, Xi and Chen, Yifan and Zhao, Han and Zhang, Qingfu},
  title     = {{LibMOON}: A Gradient-based {MultiObjective} {OptimizatioN} Library in {PyTorch}},
  booktitle = {Advances in Neural Information Processing Systems},
  editor    = {A. Globerson and L. Mackey and D. Belgrave and A. Fan and U. Paquet and J. Tomczak and C. Zhang},
  volume    = {37},
  pages     = {2026--2044},
  year      = {2024},
  publisher = {Curran Associates, Inc.},
  doi       = {10.52202/079017-0065},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2024/file/03ce71224741e6596059b8680a62978b-Paper-Datasets_and_Benchmarks_Track.pdf}
}
```
