# <img src="docs/figures/libmoon-plus.png" width="48" height="48" align="middle" alt=""> LibMOON+ · Multi-objective optimization in PyTorch

[![LibMOON documentation](docs/figures/badges/docs.svg)](https://libmoondocs.readthedocs.io/en/latest/) [![License: MIT](docs/figures/badges/license.svg)](LICENSE) [![Package version](docs/figures/badges/version.svg)](libmoon/_version.py) [![Python 3.11 or later](docs/figures/badges/python.svg)](setup.py) [![PyTorch 2.2.1 through 2.6.x](docs/figures/badges/pytorch.svg)](setup.py) [![Original LibMOON paper at NeurIPS 2024](docs/figures/badges/paper.svg)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html) [![VLMOP2 results and metric formulas](docs/figures/badges/benchmark.svg)](#pareto-solutions-on-vlmop2)

[![libmoon on PyPI](https://img.shields.io/pypi/v/libmoon.svg?label=PyPI)](https://pypi.org/project/libmoon/)

LibMOON+ is a PyTorch library for multi-objective optimization (MOO) in Python. [Install this checkout](#install-this-checkout) and [find three trade-offs on ZDT1](#solve-a-problem-with-three-preferences) on CPU. The original LibMOON paper describes the gradient-based methods. The Python import is `libmoon`.

[Gradient API](docs/GRADIENT_API.md) · [Method evidence](docs/GRADIENT_EVIDENCE.md) · [Contribute](CONTRIBUTING.md) · [Roadmap and replications](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [Cite](CITATION.cff)

The [maintained repository](https://github.com/xzhang2523-c/libmoon) continues the [original LibMOON project](https://github.com/xzhang2523/libmoon). The PyPI release and online manual can differ from a development checkout. Cite the paper and include the commit you ran.

If you'd like to help maintain or develop LibMOON+ or suspect that our implementation unintentionally overstates or understates a method's performance, please email the maintainer at [xzhang2523-c@my.cityu.edu.hk](mailto:xzhang2523-c@my.cityu.edu.hk).

| What do you want to do? | Python example | Results |
| --- | --- | --- |
| Find a Pareto front with gradient-based multi-objective optimization | [Optimize a set of designs](examples/synthetic_workflow.py) | [VLMOP2](#pareto-solutions-on-vlmop2) |
| Generate designs for new preferences with Pareto set learning (PSL) | [Train SVH-PSL](examples/conditional_psl_workflow.py) | [HyperNet vs LORPMAN](results/PSL/README.md) |
| Choose expensive evaluations with multi-objective Bayesian optimization (MOBO) | [Resume a search](examples/mobo_bounded_workflow.py) | [Hypervolume gaps](results/mobo/README.md#log-hv-difference) |
| Compare policies in multi-objective reinforcement learning (MORL) | [Inspect vector rewards](examples/morl_environments.py) | [MO-Ant and MO-HalfCheetah](results/morl/README.md#six-seed-results) |
| Balance shared gradients in multi-task learning (MTL) | [Train with MGDA or FAMO](examples/custom_neural_workflow.py) | [MultiMNIST](results/mtl/README.md#multimnist) |

**Start here** · [Workflows and optional dependencies](docs/SUPPORTED_USER_WORKFLOWS.md) · [API](docs/API_REFERENCE.md) · [Verification](docs/CURRENT_SOFTWARE_EVIDENCE.md) · [Results](results/README.md) · [Method formulas](academic/README.md) · [Extensions (in Chinese)](docs/EXTENSIONS_SINCE_NEURIPS2024.md) · [QQ group](#contact)

## Supported solvers and problems

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview/solvers-dark.svg">
  <img src="docs/figures/overview/solvers.svg" alt="LibMOON+ solver and problem families. Zero-order MOO includes ES-LS, ES-MGDA, MOEA/D, NSGA-II and SMS-EMOA. SVH-PSL is a Pareto set learner. SPREAD supports finite-set and offline optimization. 49 synthetic benchmarks include DTLZ1–7, MaF1–15 and WFG1–9. The RE suite has 16 engineering problems.">
</picture>

**Browse** · [Methods](#methods) · [Problems](#problems) · [Problem catalog](docs/PROBLEM_CATALOG.md)

**[Results by module](results/README.md)** · [Finite-set MOO](#pareto-solutions-on-vlmop2) · [Zero-order MOO](results/zero-order/README.md) · [PSL](results/PSL/README.md) · [Bilevel MOO](results/bilevel/README.md) · [MOBO](results/mobo/README.md) · [MORL](results/morl/README.md) · [MTL](results/mtl/README.md)

A dot marks a [recorded run](docs/EVALUATION_RESULTS.md) or a worked example. A dash means no example is shown.

### Methods

Each label identifies the linked paper by author, year and venue. A dagger (†) marks a variant that cites its base method or related work.

#### [Finite-set MOO](academic/finite.md)

| Method&nbsp;family | Supported methods |
| --- | --- |
| **Preference-guided** | [EPO][paper-epo]<sub>【Mahapatra & Rajan 2020 ICML】</sub>&ensp;[PMGDA][paper-pmgda]<sub>【Zhang et al. 2026 IEEE TETCI】</sub>&ensp;[PMTL][paper-pmtl]<sub>【Lin et al. 2019 NeurIPS】</sub>&ensp;[FERERO][paper-ferero]<sub>【Chen et al. 2024 NeurIPS】</sub>&ensp;[FOOPS][paper-foops]<sub>【Chen et al. 2025 ICML】</sub>&ensp;[PMM][paper-pmm]<sub>【Roy et al. 2025 NeurIPS】</sub>&ensp;[ParetoM³][paper-paretom3]<sub>【Tang & Lu 2026 NeurIPS】</sub> |
| **Diversity-driven** | [HVGrad][paper-hvgrad]<sub>【Deist et al. 2023 EMO】</sub>&ensp;[MOO-SVGD][paper-moo-svgd]<sub>【Liu et al. 2021 NeurIPS】</sub>&ensp;[UMOD][paper-umod]<sub>【Zhang et al. 2024 NeurIPS】</sub>&ensp;[SPREAD][paper-spread]<sub>【Hotegni & Peitz 2026 ICLR】</sub>&ensp;[SURF][paper-surf]<sub>【Jiang et al. 2026 NeurIPS】</sub>&ensp;[PHN-HVVS][paper-phn-hvvs]<sub>【Chen et al. 2025 ICML】</sub>&ensp;[POM][paper-pom]<sub>【Li et al. 2026 ICML】</sub>&ensp;[ParetoFlow][paper-paretoflow]<sub>【Yuan et al. 2025 ICLR】</sub> |
| **[Many-objective](docs/problems/many-objective-radar.md)** | [MosT][paper-most]<sub>【Li et al. 2025 ICLR】</sub>&ensp;[STCH-Set][paper-stch-set]<sub>【Lin et al. 2025 ICLR】</sub> |

PHN-HVVS can train a hypernetwork or optimize a finite set directly. POM selects a batch from posterior samples. ParetoFlow generates designs from fixed offline data.

#### [Pareto set learning (PSL)](academic/psl.md)

| Method&nbsp;family | Supported methods |
| --- | --- |
| **Models and training** | [HyperNet][paper-hypernet]<sub>【Navon et al. 2021 ICLR】</sub>&ensp;[PaLoRA][paper-palora]<sub>【Dimitriadis et al. 2025 ICLR】</sub>&ensp;[LORPMAN][paper-lorpman]<sub>【Chen & Kwok 2024 ICML】</sub>&ensp;[MOSEL][paper-mosel]<sub>【Celik et al. 2026 NeurIPS】</sub>&ensp;[Neural-ES][paper-neural-es]<sub>【Lu et al. 2025 NeurIPS】</sub>&ensp;[DOMOO][paper-domoo]<sub>【Zhu et al. 2026 ICML】</sub> |
| **Hypervolume and diversity** | [PSL-HV1][paper-psl-hv1]<sub>【Zhang et al. 2023 NeurIPS】</sub>&ensp;[PSL-HV2][paper-psl-hv2]<sub>【Zhang et al. 2023 NeurIPS】</sub>&ensp;[PHN-HVVS][paper-phn-hvvs]<sub>【Chen et al. 2025 ICML】</sub>&ensp;[SVH-PSL][paper-svh-psl]<sub>【Nguyen et al. 2025 AAAI】</sub> |
| **Preference-guided updates** | [LS][paper-ls]<sub>【Zhang et al. 2024 NeurIPS】</sub>&ensp;[Tche][paper-tche]<sub>【Zhang & Li 2007 IEEE TEVC】</sub>&ensp;[SmoothTche][paper-smoothtche]<sub>【Lin et al. 2024 ICML】</sub>&ensp;[COSMOS][paper-cosmos]<sub>【Ruchte & Grabocka 2021 ICDM】</sub>&ensp;[EPO][paper-epo]<sub>【Mahapatra & Rajan 2020 ICML】</sub>&ensp;[PMGDA][paper-pmgda]<sub>【Zhang et al. 2026 IEEE TETCI】</sub> |

#### [Zero-order MOO (ZO-MOO)](docs/ZEROTH_ORDER_WORKFLOW.md)

| Method&nbsp;family | Supported methods |
| --- | --- |
| **Evolution strategies** | [ES-LS][paper-es-ls]†<sub>【Salimans et al. 2017 arXiv】</sub>&ensp;[ES-MGDA][paper-es-mgda]†<sub>【Li et al. 2025 Mathematics】</sub> |
| **Reference-guided MOEAs** | [MOEA/D][paper-moea-d]<sub>【Zhang & Li 2007 IEEE TEVC】</sub>&ensp;[NSGA-III][paper-nsga-iii]<sub>【Deb & Jain 2014 IEEE TEVC】</sub>&ensp;[U-NSGA-III][paper-u-nsga-iii]<sub>【Seada & Deb 2016 IEEE TEVC】</sub>&ensp;[R-NSGA-II][paper-r-nsga-ii]<sub>【Deb & Sundar 2006 GECCO】</sub>&ensp;[R-NSGA-III][paper-r-nsga-iii]<sub>【Vesikar et al. 2018 SSCI】</sub>&ensp;[RVEA][paper-rvea]<sub>【Cheng et al. 2016 IEEE TEVC】</sub>&ensp;[C-TAEA][paper-c-taea]<sub>【Li et al. 2019 IEEE TEVC】</sub> |
| **Dominance and indicators** | [NSGA-II][paper-nsga-ii]<sub>【Deb et al. 2002 IEEE TEVC】</sub>&ensp;[SPEA2][paper-spea2]<sub>【Zitzler et al. 2001 ETH Zürich】</sub>&ensp;[SMS-EMOA][paper-sms-emoa]<sub>【Beume et al. 2007 EJOR】</sub>&ensp;[AGE-MOEA][paper-age-moea]<sub>【Panichella 2019 GECCO】</sub>&ensp;[AGE-MOEA2][paper-age-moea2]<sub>【Panichella 2022 GECCO】</sub>&ensp;[GDE3][paper-gde3]<sub>【Kukkonen & Lampinen 2005 IEEE CEC】</sub> |

**Results** · [ES-LS and ES-MGDA](results/zero-order/README.md#hypervolume-curves) · [MOEA/D, NSGA-II and SMS-EMOA](results/moea/README.md#hypervolume)

All [13 MOEAs](docs/MOEA_CATALOG.md) support native `backend="libmoon"` and [pymoo](https://pymoo.org/) (`backend="pymoo"`, default). When using pymoo, please cite [Blank & Deb (2020)](https://doi.org/10.1109/ACCESS.2020.2990567) and the corresponding algorithm paper. [BibTeX](docs/MOEA_CATALOG.md#citation)

#### Other methods

| Method&nbsp;family | Supported methods |
| --- | --- |
| [Baselines and refinements](academic/finite.md) | [MGDA-UB][paper-mgda-ub]<sub>【Sener & Koltun 2018 NeurIPS】</sub>&ensp;[Box-MGDA][paper-box-mgda]†<sub>【Fukuda & Graña Drummond 2011 Optimization】</sub>&ensp;[Random][paper-random]<sub>【Lin et al. 2022 TMLR】</sub>&ensp;[DominanceRefiner][paper-dominancerefiner]†<sub>【Mavrotas 2009 Appl. Math. Comput.】</sub> |
| [Scalarization](academic/scalarization.md) | [LS][paper-ls]<sub>【Zhang et al. 2024 NeurIPS】</sub>&ensp;[Tche][paper-tche]<sub>【Zhang & Li 2007 IEEE TEVC】</sub>&ensp;[mTche][paper-mtche]<sub>【Ma et al. 2018 IEEE TEVC】</sub>&ensp;[SmoothTche][paper-smoothtche]<sub>【Lin et al. 2024 ICML】</sub>&ensp;[Soft-mTche][paper-soft-mtche]†<sub>【Lin et al. 2024 ICML】</sub>&ensp;[AASF][paper-aasf]†<sub>【Zhang et al. 2024 NeurIPS】</sub>&ensp;[PNorm][paper-pnorm]<sub>【Zhang et al. 2024 NeurIPS】</sub>&ensp;[PBI][paper-pbi]<sub>【Zhang & Li 2007 IEEE TEVC】</sub>&ensp;[COSMOS][paper-cosmos]<sub>【Ruchte & Grabocka 2021 ICDM】</sub>&ensp;[InvAgg][paper-invagg]†<sub>【Miranda & Von Zuben 2015 arXiv】</sub> |
| [Bilevel MOO](academic/bilevel.md) | [MOML][paper-moml]<sub>【Ye et al. 2021 NeurIPS / 2024 AIJ】</sub>&ensp;[MORBiT][paper-morbit]<sub>【Gu et al. 2023 ICLR】</sub>&ensp;[FORUM][paper-forum]<sub>【Ye et al. 2024 ECAI】</sub>&ensp;[WC-MHGD][paper-wc-mhgd]<sub>【Zhang et al. 2026 AAAI】</sub>&ensp;[WC-penalty][paper-wc-penalty]<sub>【Zhang et al. 2026 ICML】</sub> |
| [Online MOO](academic/online.md) | [OMD-TCH][paper-omd-tch]<sub>【Liu et al. 2026 TMLR】</sub>&ensp;[AdaOMD-TCH][paper-adaomd-tch]<sub>【Liu et al. 2026 TMLR】</sub> |
| [Offline MOO](academic/offline.md) | [PCD][paper-pcd]<sub>【Shrestha et al. 2026 ICLR】</sub>&ensp;[ParetoFlow][paper-paretoflow]<sub>【Yuan et al. 2025 ICLR】</sub>&ensp;[DOMOO][paper-domoo]<sub>【Zhu et al. 2026 ICML】</sub>&ensp;[Offline SPREAD][paper-spread]<sub>【Hotegni & Peitz 2026 ICLR】</sub> |
| [Bayesian optimization (MOBO)](results/mobo/README.md) | [JES][paper-jes]<sub>【Tu et al. 2022 NeurIPS】</sub>&ensp;[STAGE-BO][paper-stage-bo]<sub>【Yang et al. 2026 ICML】</sub>&ensp;[MOCOBO][paper-mocobo]<sub>【Maus et al. 2025 NeurIPS】</sub>&ensp;[MOBO-OSD][paper-mobo-osd]<sub>【Ngo et al. 2025 NeurIPS】</sub>&ensp;[SMOG][paper-smog]<sub>【Papenmeier & Tighineanu 2026 arXiv】</sub>&ensp;[DirHV-EGO][paper-dirhv-ego]<sub>【Zhao & Zhang 2024 IEEE TEVC】</sub>&ensp;[PSL-DirHV-EI][paper-psl-dirhv-ei]<sub>【Zhang et al. 2024 NeurIPS】</sub>&ensp;[PSL-MOBO][paper-psl-mobo]<sub>【Lin et al. 2022 NeurIPS】</sub>&ensp;[qLogEHVI][paper-qlogehvi]<sub>【Ament et al. 2023 NeurIPS】</sub>&ensp;[qLogNParEGO][paper-qlognparego]†<sub>【Daulton et al. 2021 NeurIPS】</sub> |
| [Reinforcement learning (MORL)](academic/morl.md) | [PPO][paper-ppo]<sub>【Schulman et al. 2017 arXiv】</sub> +&nbsp;[LS][paper-ls]<sub>【Zhang et al. 2024 NeurIPS】</sub> +&nbsp;[mTche][paper-mtche]<sub>【Ma et al. 2018 IEEE TEVC】</sub> +&nbsp;[PMGDA][paper-pmgda]<sub>【Zhang et al. 2026 IEEE TETCI】</sub>&ensp;[PG-MORL][paper-pg-morl]<sub>【Xu et al. 2020 ICML】</sub>&ensp;[MORL/D][paper-morl-d]<sub>【Felten et al. 2024 JAIR】</sub>&ensp;[CAPQL][paper-capql]<sub>【Lu et al. 2023 ICLR】</sub>&ensp;[GPI-LS][paper-gpi-ls]<sub>【Alegre et al. 2023 AAMAS】</sub> |

### Problems

Select a problem to see its objectives, Pareto set (PS) and Pareto front (PF).

| Problem family | Supported problems |
| --- | --- |
| [Synthetic functions](docs/PROBLEM_CATALOG.md#synthetic-benchmarks) | [ZDT1](docs/problems/synthetic.md#zdt1), [ZDT2](docs/problems/synthetic.md#zdt2), [ZDT3](docs/problems/synthetic.md#zdt3), [ZDT4](docs/problems/synthetic.md#zdt4), [ZDT5](docs/problems/synthetic.md#zdt5), [ZDT6](docs/problems/synthetic.md#zdt6)<br>[VLMOP1](docs/problems/synthetic.md#vlmop1), [VLMOP2](docs/problems/synthetic.md#vlmop2)<br>[UF1](docs/problems/synthetic.md#uf1), [UF2](docs/problems/synthetic.md#uf2), [UF3](docs/problems/synthetic.md#uf3), [UF4](docs/problems/synthetic.md#uf4), [UF5](docs/problems/synthetic.md#uf5), [UF6](docs/problems/synthetic.md#uf6), [UF7](docs/problems/synthetic.md#uf7), [UF8](docs/problems/synthetic.md#uf8), [UF9](docs/problems/synthetic.md#uf9), [UF10](docs/problems/synthetic.md#uf10) |
| [ManyObjective](docs/MANY_OBJECTIVE_WORKFLOW.md) | [DTLZ1](docs/problems/dtlz.md#dtlz1), [DTLZ2](docs/problems/dtlz.md#dtlz2), [DTLZ3](docs/problems/dtlz.md#dtlz3), [DTLZ4](docs/problems/dtlz.md#dtlz4), [DTLZ5](docs/problems/dtlz.md#dtlz5), [DTLZ6](docs/problems/dtlz.md#dtlz6), [DTLZ7](docs/problems/dtlz.md#dtlz7)<br>[MaF1](docs/problems/maf.md#maf1), [MaF2](docs/problems/maf.md#maf2), [MaF3](docs/problems/maf.md#maf3), [MaF4](docs/problems/maf.md#maf4), [MaF5](docs/problems/maf.md#maf5), [MaF6](docs/problems/maf.md#maf6), [MaF7](docs/problems/maf.md#maf7), [MaF8](docs/problems/maf.md#maf8), [MaF9](docs/problems/maf.md#maf9), [MaF10](docs/problems/maf.md#maf10), [MaF11](docs/problems/maf.md#maf11), [MaF12](docs/problems/maf.md#maf12), [MaF13](docs/problems/maf.md#maf13), [MaF14](docs/problems/maf.md#maf14), [MaF15](docs/problems/maf.md#maf15)<br>[WFG1](docs/problems/wfg.md#wfg1), [WFG2](docs/problems/wfg.md#wfg2), [WFG3](docs/problems/wfg.md#wfg3), [WFG4](docs/problems/wfg.md#wfg4), [WFG5](docs/problems/wfg.md#wfg5), [WFG6](docs/problems/wfg.md#wfg6), [WFG7](docs/problems/wfg.md#wfg7), [WFG8](docs/problems/wfg.md#wfg8), [WFG9](docs/problems/wfg.md#wfg9)<br>**[STCH-Set](docs/MANY_OBJECTIVE_WORKFLOW.md#stch-set)** <sub>【Lin et al. 2025 ICLR】</sub><br>[Convex quadratic](docs/problems/stch-set.md#convex-quadratic) (128 or 1,024 objectives)<br>[Mixed linear regression](docs/problems/stch-set.md#mixed-linear-regression) (1,000 objectives)<br>[Mixed nonlinear regression](docs/problems/stch-set.md#mixed-nonlinear-regression) (1,000 objectives) |
| [Multi-task learning](results/mtl/README.md) | [MultiMNIST](docs/problems/mtl.md#multimnist), [Multi-Fashion-MNIST](docs/problems/mtl.md#multi-fashion-mnist), [Adult](docs/problems/mtl.md#adult), [Credit](docs/problems/mtl.md#credit), [COMPAS](docs/problems/mtl.md#compas) |
| [Federated learning · FMOL](docs/problems/federated.md) | [Multi-MNIST](docs/problems/federated.md#multi-mnist) · 2 tasks, [2MNIST+FMNIST](docs/problems/federated.md#mixed-digits-and-fashion) · 3 tasks<br>[CIFAR-100](docs/problems/federated.md#cifar-100) · 2 tasks, [CelebA](docs/problems/federated.md#celeba) · 40 tasks · [DREAM results](docs/problems/federated.md#multi-mnist-results) · [Client radars](docs/problems/federated.md#radar-coverage) |
| [Engineering design](docs/PROBLEM_CATALOG.md#engineering-benchmarks) | [RE21](docs/problems/engineering.md#re21), [RE22](docs/problems/engineering.md#re22), [RE23](docs/problems/engineering.md#re23), [RE24](docs/problems/engineering.md#re24), [RE25](docs/problems/engineering.md#re25)<br>[RE31](docs/problems/engineering.md#re31), [RE32](docs/problems/engineering.md#re32), [RE33](docs/problems/engineering.md#re33), [RE34](docs/problems/engineering.md#re34), [RE35](docs/problems/engineering.md#re35), [RE36](docs/problems/engineering.md#re36), [RE37](docs/problems/engineering.md#re37)<br>[RE41](docs/problems/engineering.md#re41), [RE42](docs/problems/engineering.md#re42), [RE61](docs/problems/engineering.md#re61), [RE91](docs/problems/engineering.md#re91) |
| [Power systems · UC & SCUC](docs/problems/scuc.md) | [SCUC-GMLC-3D](docs/problems/scuc.md#scuc-gmlc-3d), [SCUC-GMLC-36D](docs/problems/scuc.md#scuc-gmlc-36d) · 73 buses, 36 hours<br>[SCUC-RTS24](docs/problems/scuc.md#scuc-rts24), [SCUC-RTS24-SPEED](docs/problems/scuc.md#scuc-rts24-speed) · 24 buses, 6 hours<br>[SCUC-UCJL30](docs/problems/scuc.md#scuc-ucjl30) · UnitCommitment.jl, 30 buses, 36 hours<br>[PGLIB-UC-RTS](docs/problems/scuc.md#pglib-uc-rts) · IEEE PES PGLib-UC, 73 thermal units, 48 hours<br>[NSGA-III Pareto fronts](docs/problems/scuc.md#nsga-iii-pareto-fronts) |
| [Continuous control](docs/problems/morl.md) | [MO-Ant](docs/problems/morl.md#mo-ant), [MO-HalfCheetah](docs/problems/morl.md#mo-halfcheetah), [MO-Hopper](docs/problems/morl.md#mo-hopper), [MO-Walker2d](docs/problems/morl.md#mo-walker2d), [MO-Swimmer](docs/problems/morl.md#mo-swimmer), [MO-Humanoid](docs/problems/morl.md#mo-humanoid) |

The [49 synthetic benchmarks](docs/PROBLEM_CATALOG.md#synthetic-benchmarks) use their standard objective scales. The three STCH-Set problems use the authors’ code defaults. The [16 engineering problems](docs/PROBLEM_CATALOG.md#engineering-benchmarks) use [reference-front normalization](docs/PROBLEM_CATALOG.md#objective-normalization) by default. Pass `normalize=False` for raw RE values.

The [MORL study](results/morl/) compares LS, mTche and PMGDA on MO-Ant and MO-HalfCheetah with six preference rays and six seeds. PMGDA uses **σ = 0.10** on both tasks.

[paper-ferero]: https://arxiv.org/abs/2412.01773
[paper-foops]: https://proceedings.mlr.press/v267/chen25bw.html
[paper-pmm]: https://openreview.net/forum?id=4qE0rnS93Z
[paper-paretom3]: https://arxiv.org/abs/2611.18252
[paper-pom]: https://proceedings.mlr.press/v306/li26iu.html
[paper-stch-set]: https://arxiv.org/abs/2405.19650
[paper-palora]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/384c7fe3f5c377efb5f9d1282ae98b81-Abstract-Conference.html
[paper-phn-hvvs]: https://proceedings.mlr.press/v267/chen25br.html
[paper-neural-es]: https://papers.nips.cc/paper_files/paper/2025/hash/fa7b618cb7f8b35ba06e9418c2cd1c1c-Abstract-Conference.html
[paper-mosel]: https://arxiv.org/abs/2610.06397
[paper-moml]: https://proceedings.neurips.cc/paper_files/paper/2021/hash/b23975176653284f1f7356ba5539cfcb-Abstract.html
[paper-morbit]: https://openreview.net/forum?id=PvDY71zKsvP "Min-Max Multi-Objective Bilevel Optimization with Applications in Robust Machine Learning"
[paper-forum]: https://arxiv.org/abs/2401.09257
[paper-wc-mhgd]: https://arxiv.org/abs/2511.07824
[paper-wc-penalty]: https://proceedings.mlr.press/v306/zhang26er.html
[paper-omd-tch]: https://openreview.net/forum?id=MUTRffB3af "Adaptive Online Mirror Descent for Tchebycheff Scalarization in Multi-Objective Learning"
[paper-adaomd-tch]: https://openreview.net/forum?id=MUTRffB3af "Adaptive Online Mirror Descent for Tchebycheff Scalarization in Multi-Objective Learning"
[paper-pcd]: https://proceedings.iclr.cc/paper_files/paper/2026/hash/d5bda93cd36f470fc9b175bbcd9cddab-Abstract-Conference.html
[paper-paretoflow]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/b4a9d138ff496b3fe2f386dcf278f10c-Abstract-Conference.html
[paper-surf]: https://arxiv.org/abs/2605.20619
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
[paper-jes]: https://proceedings.neurips.cc/paper_files/paper/2022/hash/4086fe59dc3584708468fba0e459f6a7-Abstract-Conference.html
[paper-stage-bo]: https://proceedings.mlr.press/v306/yang26af.html
[paper-mocobo]: https://papers.neurips.cc/paper_files/paper/2025/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract-Conference.html
[paper-mobo-osd]: https://papers.neurips.cc/paper_files/paper/2025/hash/18e780ccbd60697ea4a0184f1e680660-Abstract-Conference.html
[paper-smog]: https://arxiv.org/abs/2601.22131v2
[paper-dirhv-ego]: https://ieeexplore.ieee.org/abstract/document/10093980
[paper-psl-dirhv-ei]: https://arxiv.org/pdf/2409.02969#page=6 "LibMOON, Section 3.4 — combining PSL and directional hypervolume improvement"
[paper-psl-mobo]: https://arxiv.org/abs/2210.08495
[paper-qlogehvi]: https://arxiv.org/abs/2310.20708
[paper-qlognparego]: https://arxiv.org/abs/2105.08195 "Noisy ParEGO with the log acquisition used in LibMOON+"
[paper-es-ls]: https://arxiv.org/abs/1703.03864 "Antithetic evolution strategies applied to a weighted sum"
[paper-es-mgda]: https://www.mdpi.com/2227-7390/13/4/627 "Related work on zeroth-order multi-gradient descent"
[paper-nsga-iii]: https://doi.org/10.1109/TEVC.2013.2281535
[paper-u-nsga-iii]: https://doi.org/10.1109/TEVC.2015.2459718
[paper-r-nsga-ii]: https://doi.org/10.1145/1143997.1144112
[paper-r-nsga-iii]: https://doi.org/10.1109/SSCI.2018.8628819
[paper-spea2]: https://doi.org/10.3929/ethz-a-004284029
[paper-rvea]: https://doi.org/10.1109/TEVC.2016.2519378
[paper-age-moea]: https://doi.org/10.1145/3321707.3321839
[paper-age-moea2]: https://doi.org/10.1145/3512290.3528732
[paper-c-taea]: https://doi.org/10.1109/TEVC.2018.2855411
[paper-gde3]: https://doi.org/10.1109/CEC.2005.1554717
[paper-sms-emoa]: https://www.sciencedirect.com/science/article/pii/S0377221706005443
[paper-nsga-ii]: https://ieeexplore.ieee.org/abstract/document/996017
[paper-moea-d]: https://ieeexplore.ieee.org/abstract/document/4358754
[paper-ppo]: https://arxiv.org/abs/1707.06347
[paper-pg-morl]: https://proceedings.mlr.press/v119/xu20h.html
[paper-morl-d]: https://arxiv.org/abs/2311.12495
[paper-capql]: https://mlanthology.org/iclr/2023/lu2023iclr-multiobjective/
[paper-gpi-ls]: https://arxiv.org/abs/2301.07784

## Pareto solutions on VLMOP2

The red curve shows the true Pareto front. Black dots mark the eight solutions from seed 0, and dashed rays show the target preferences. PMGDA places a solution near each ray, while the linear scalarization (Agg-LS) concentrates solutions at the two ends of the front.

![Ten solvers on VLMOP2, with PMGDA in the first panel](docs/figures/vlmop2/pareto-solutions.png)

We ran each solver for 500 steps at a step size of 0.01, with ten decision variables initialized uniformly in [−0.25, 0.25]. The table reports the mean and population standard deviation over five seeds (0–4). Hypervolume uses the reference point (1, 1).

![Five-seed results for eleven solvers on VLMOP2. PMGDA achieved a mean hypervolume of 0.281 and a mean preference angle of 0.417 degrees.](docs/figures/vlmop2/solver-metrics.png)

## Pareto set learning on VLMOP2

[Reproduce the benchmark](academic/vlmop2-psl.md) · [Training and evaluation code](scripts/vlmop2_psl/) · [Regression tests](tests/test_vlmop2_psl.py) · [PSL formulas](academic/psl.md) · [PSL theory](academic/psl-theory.md)

Each method trains a network to map a preference vector to a decision. We trained each network for 3,000 Adam steps with a batch size of 128 and a learning rate of 0.001, then evaluated it at 20 evenly spaced preferences.

The panels show seed 0. Each thin line connects a preference (blue, scaled by 0.4 for display) to the predicted objectives (orange). The red curve is the true Pareto front.

![Six Pareto set learning methods on VLMOP2. EPO and PMGDA cover the front, while Agg-LS clusters near the endpoints.](docs/figures/vlmop2/psl-solutions.png)

Across five seeds (0–4), EPO and PMGDA both reached a mean hypervolume of 0.319. Agg-LS spanned nearly the full range of each objective but left the middle of the front empty, giving a mean hypervolume of 0.044.

![Nine metrics for six Pareto set learning methods, reported as mean (population standard deviation). Mean preference angles were 0.336 degrees for EPO and 0.343 degrees for PMGDA.](docs/figures/vlmop2/psl-metrics.png)

## Metric formulas

For finite-set MOO and PSL, each seed pairs $n$ final objective vectors $y_i$ with their preferences $p_i$ in row order ($n=8$ for finite-set MOO, $n=20$ for PSL). Both objectives are minimized. The federated metric uses client accuracies, where higher is better.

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
| [Radar coverage](docs/problems/federated.md#radar-coverage) ↑ (FMOL) | $\frac{A(\bigcup_{s=1}^{S} P_s)}{A(P_\star)}$ | Fraction of the full client radar covered by any model. Overlap counts once. |

<details>
<summary>Notation for the formulas</summary>

- **Preferences.** $p_i=(w_i,1-w_i)$ with $w_i$ evenly spaced from 0.01 to 0.99. The unit direction is $u_i=p_i/\lVert p_i\rVert_2$ and the projection is $a_i=y_i^\top u_i$.
- **Distances.** $d_{ij}=\lVert y_i-y_j\rVert_2$, $d_i=\min_{j\ne i}d_{ij}$ and $\bar d=\frac{1}{n}\sum_i d_i$.
- **Sparsity.** Among the $m$ nondominated solutions, $z_{k,j}$ is the $k$-th smallest value of objective $j$.
- **Radar coverage.** $A(P)$ denotes the area of polygon $P$. For each of $S$ models, $P_s$ connects its held-out accuracies on $C$ equally spaced client axes in fixed ID order. The all-ones polygon $P_\star$ has area $\frac{C}{2}\sin(2\pi/C)$. Keep the client order, split and model budget fixed. [Formula and examples](docs/problems/federated.md#radar-coverage) · [Python metric](libmoon/metrics/radar.py)
- **HV.** Sort the same points $(x_k,v_k)$ by increasing $x_k$ and set $x_{m+1}=1$.

</details>

<details>
<summary><strong>Federated learning example · Multi-MNIST radar · 36.88% coverage</strong></summary>

![Five DREAM Step models evaluated on 100 clients, with 36.88% radar coverage](docs/figures/fmol-multi-radar.png)

Each spoke shows one client's mean accuracy on the left and right digits. Five DREAM Step models use different task preferences. The black outline encloses their union, which covers **36.88%** of the area of a perfect radar. A model scoring 50% on every client would cover 25%.

[Experiment and other datasets](docs/problems/federated.md#radar-coverage) · [Client scores](results/federated/profiles/) · [Plot the example](examples/plot_federated_profiles.py)

</details>

For five seed scores $b_s$, each cell shows $\bar b=\frac{1}{5}\sum_{s=0}^4 b_s$ with $\sqrt{\frac{1}{5}\sum_{s=0}^4(b_s-\bar b)^2}$ in parentheses. Bold marks the highest (↑) or lowest (↓) unrounded mean.

Identical points can give zero Spacing, so check HV and the plot as well. The first table reports raw Spacing and Sparsity. The PSL table multiplies both by 100, following [`compute_indicators`](libmoon/metrics/metrics.py). Both experiments use the same HV reference point (1, 1).

## Install this checkout

Start in the repository root with a new Python 3.11 environment. The commands below use Linux and CPU PyTorch. On Windows, activate with `.venv\Scripts\Activate.ps1`. The [development version](libmoon/_version.py) may be newer than PyPI. Use the same revision for the examples and the installed package.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -I -c "import libmoon; print(libmoon.__version__)"
python -m pip check
```

The base install supports scalarization and two-objective MGDA. For EPO, PMGDA, MGDA with three or more objectives, FERERO or Nash-MTL, install `python -m pip install ".[solvers]"`. Seaborn is available through `.[plots]`. The [gradient guide](docs/GRADIENT_API.md) also covers training with `lm.backward`, method registration and backend selection.

For a verified wheel, follow [packaging and version checks](docs/TESTING.md). The [CPU constraints](constraints/cpu-tested.txt) record a previously tested configuration. Optional backends have their own requirements.

## Solve a problem with three preferences

```python
import libmoon as lm

problem = lm.problem("ZDT1", n_var=5)
prefs = lm.Preference([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]], "scalarization_weight")
result = lm.minimize(problem, method="Tche", n_solutions=3, steps=30, seed=42,
                     preferences=prefs, step_size=0.01, hv_ref=[1.2, 10.0])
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
| Expensive evaluations | [MOBO](docs/MOBO_BOUNDED_WORKFLOW.md) | Counted queries and resumable state |
| Continuous control | [MORL](docs/MORL_BASELINES.md) and [GPI-LS](docs/GPI_LS_WORKFLOW.md) | Policies, replay state and interaction counts |

For modern Bayesian optimization, add `python -m pip install ".[mobo-modern]"`. Other extras include `images`, `value-only-ea` and `morl-gpils`. The full control stack is tested on Linux. Supply real datasets separately as described in the [dataset notes](libmoon/third_party/DATASETS.md). Only load trusted checkpoints.

[License](LICENSE) · [Third-party notices](libmoon/third_party/README.md)

## Acknowledgments

We thank [Ke Shang](https://ai.szu.edu.cn/english/info/1102/1606.htm) (Shenzhen University), [Genghui Li](https://bigdata.szu.edu.cn/info/1010/1331.htm) (Shenzhen University), [Lisha Chen](https://lisha-chen.github.io/www/index.html) (University of Rochester), and [Zizhuo Wang](https://mypage.cuhk.edu.cn/academics/wangzizhuo/) (The Chinese University of Hong Kong, Shenzhen) for their valuable discussions and suggestions during the development of LibMOON+.

## Contact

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
