# <img src="docs/figures/libmoon-plus.png" width="48" height="48" align="middle" alt=""> LibMOON+

[![LibMOON documentation](docs/figures/badges/docs.svg)](https://libmoondocs.readthedocs.io/en/latest/) [![License: MIT](docs/figures/badges/license.svg)](LICENSE) [![Bundled package: 0.2.2](docs/figures/badges/version.svg)](packages/) [![Python 3.11 or later](docs/figures/badges/python.svg)](setup.py) [![PyTorch 2.2.1 through 2.6.x](docs/figures/badges/pytorch.svg)](setup.py) [![Original LibMOON paper at NeurIPS 2024](docs/figures/badges/paper.svg)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html) [![VLMOP2 results and metric formulas](docs/figures/badges/benchmark.svg)](#pareto-solutions-on-vlmop2)

[![libmoon on PyPI](https://img.shields.io/pypi/v/libmoon.svg?label=PyPI)](https://pypi.org/project/libmoon/)

LibMOON+ is a PyTorch library for multi-objective optimization. Find Pareto solutions, learn a Pareto set, choose which designs to evaluate or train control policies.

**Start here** · [Workflows](docs/SUPPORTED_USER_WORKFLOWS.md) · [API](docs/API_REFERENCE.md) · [Verification](docs/CURRENT_SOFTWARE_EVIDENCE.md) · [Results](results/README.md) · [Method formulas](academic/README.md) · [Extensions since NeurIPS 2024](docs/EXTENSIONS_SINCE_NEURIPS2024.md)

For collaboration or questions, contact [xzhang2523-c@my.cityu.edu.hk](mailto:xzhang2523-c@my.cityu.edu.hk) or join the [QQ group](#contact).

## Supported solvers and problems

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview/solvers-dark.svg">
  <img src="docs/figures/overview/solvers.svg" alt="LibMOON+ solver and problem families. Zero-order MOO includes ES-LS, ES-MGDA, MOEA/D, NSGA-II and SMS-EMOA. SVH-PSL is a Pareto set learner. SPREAD supports finite-set and offline optimization. 49 synthetic benchmarks include DTLZ1–7, MaF1–15 and WFG1–9. The RE suite has 16 engineering problems.">
</picture>

**Browse** · [Methods](#methods) · [Problems](#problems) · [Problem catalog](docs/PROBLEM_CATALOG.md)

**[Results by module](results/README.md)** · [Finite-set MOO](#pareto-solutions-on-vlmop2) · [Zero-order MOO](results/zero-order/README.md) · [PSL](results/PSL/README.md) · [Bilevel MOO](results/bilevel/README.md) · [MOBO](results/mobo/README.md) · [MORL](results/morl/README.md) · [MTL](results/mtl/README.md)

A dot marks a [recorded run](docs/EVALUATION_RESULTS.md) or a worked example. A dash means no example is shown.

### Methods

Method names link to papers. A dagger (†) marks a variant that cites its base method or related work.

#### [Finite-set MOO](academic/finite.md)

| Strategy | Supported methods | Examples and results |
| --- | --- | --- |
| **Preference-guided** | [EPO][paper-epo] <sub>[Mahapatra & Rajan 2020 ICML]</sub><br>[PMGDA][paper-pmgda] <sub>[Zhang et al. 2026 IEEE TETCI]</sub><br>[PMTL][paper-pmtl] <sub>[Lin et al. 2019 NeurIPS]</sub><br>[FERERO][paper-ferero] <sub>[Chen et al. 2024 NeurIPS]</sub><br>[PMM][paper-pmm] <sub>[Roy et al. 2025 NeurIPS]</sub><br>[ParetoM³][paper-paretom3] <sub>[Tang & Lu 2026 NeurIPS]</sub> | [VLMOP2 solutions](#pareto-solutions-on-vlmop2) · [FERERO](examples/ferero.py) · [PMM and ParetoM³](examples/preference.py) |
| **Diversity-driven** | [HVGrad][paper-hvgrad] <sub>[Deist et al. 2023 EMO]</sub><br>[MOO-SVGD][paper-moo-svgd] <sub>[Liu et al. 2021 NeurIPS]</sub><br>[UMOD][paper-umod] <sub>[Zhang et al. 2024 NeurIPS]</sub><br>[SPREAD][paper-spread] <sub>[Hotegni & Peitz 2026 ICLR]</sub><br>[SURF][paper-surf] <sub>[Jiang et al. 2026 NeurIPS]</sub><br>[PHN-HVVS][paper-phn-hvvs] <sub>[Chen et al. 2025 ICML]</sub><br>[POM][paper-pom] <sub>[Li et al. 2026 ICML]</sub><br>[ParetoFlow][paper-paretoflow] <sub>[Yuan et al. 2025 ICLR]</sub> | [SPREAD](examples/spread.py) · [SURF](examples/surf.py) · [PHN-HVVS](examples/psl_methods.py) · [POM](examples/pom.py) · [ParetoFlow](examples/offline_generators.py) |
| **Many-objective** | [MosT][paper-most] <sub>[Li et al. 2025 ICLR]</sub><br>[STCH-Set][paper-stch-set] <sub>[Lin et al. 2025 ICLR]</sub> | [MosT](examples/most.py) · [STCH-Set](examples/stch_set.py) |

PHN-HVVS can train a hypernetwork or optimize a finite set directly. POM selects a batch from posterior samples. ParetoFlow generates designs from fixed offline data.

#### Other methods

| Method family | Supported methods | Examples and results |
| --- | --- | --- |
| [Baselines and refinements](academic/finite.md) | [MGDA-UB][paper-mgda-ub] <sub>[Sener & Koltun 2018 NeurIPS]</sub><br>[Box-MGDA][paper-box-mgda]† <sub>[Fukuda & Graña Drummond 2011 Optimization]</sub><br>[Random][paper-random] <sub>[Lin et al. 2022 TMLR]</sub><br>[DominanceRefiner][paper-dominancerefiner]† <sub>[Mavrotas 2009 Appl. Math. Comput.]</sub> | [VLMOP2 solutions](#pareto-solutions-on-vlmop2) |
| [Scalarization](academic/scalarization.md) | [LS][paper-ls] <sub>[Zhang et al. 2024 NeurIPS]</sub><br>[Tche][paper-tche] <sub>[Zhang & Li 2007 IEEE TEVC]</sub><br>[mTche][paper-mtche] <sub>[Ma et al. 2018 IEEE TEVC]</sub><br>[SmoothTche][paper-smoothtche] <sub>[Lin et al. 2024 ICML]</sub><br>[Soft-mTche][paper-soft-mtche]† <sub>[Lin et al. 2024 ICML]</sub><br>[AASF][paper-aasf]† <sub>[Zhang et al. 2024 NeurIPS]</sub><br>[PNorm][paper-pnorm] <sub>[Zhang et al. 2024 NeurIPS]</sub><br>[PBI][paper-pbi] <sub>[Zhang & Li 2007 IEEE TEVC]</sub><br>[COSMOS][paper-cosmos] <sub>[Ruchte & Grabocka 2021 ICDM]</sub><br>[InvAgg][paper-invagg]† <sub>[Miranda & Von Zuben 2015 arXiv]</sub> | [Aggregation example](#solve-a-problem-with-three-preferences) · [VLMOP2 solutions](#pareto-solutions-on-vlmop2) |
| [Pareto set learning (PSL)](academic/psl.md) | [PaLoRA][paper-palora] <sub>[Dimitriadis et al. 2025 ICLR]</sub><br>[PHN-HVVS][paper-phn-hvvs] <sub>[Chen et al. 2025 ICML]</sub><br>[MOSEL][paper-mosel] <sub>[Celik et al. 2026 NeurIPS]</sub><br>[SVH-PSL][paper-svh-psl] <sub>[Nguyen et al. 2025 AAAI]</sub><br>[HyperNet][paper-hypernet] <sub>[Navon et al. 2021 ICLR]</sub><br>[LORPMAN][paper-lorpman] <sub>[Chen & Kwok 2024 ICML]</sub><br>[DOMOO][paper-domoo] <sub>[Zhu et al. 2026 ICML]</sub><br>[PSL-HV1][paper-psl-hv1] <sub>[Zhang et al. 2023 NeurIPS]</sub><br>[PSL-HV2][paper-psl-hv2] <sub>[Zhang et al. 2023 NeurIPS]</sub><br>[LS][paper-ls] <sub>[Zhang et al. 2024 NeurIPS]</sub><br>[Tche][paper-tche] <sub>[Zhang & Li 2007 IEEE TEVC]</sub><br>[SmoothTche][paper-smoothtche] <sub>[Lin et al. 2024 ICML]</sub><br>[COSMOS][paper-cosmos] <sub>[Ruchte & Grabocka 2021 ICDM]</sub><br>[EPO][paper-epo] <sub>[Mahapatra & Rajan 2020 ICML]</sub><br>[PMGDA][paper-pmgda] <sub>[Zhang et al. 2026 IEEE TETCI]</sub> | [PaLoRA](examples/palora.py) · [PHN-HVVS and MOSEL](examples/psl_methods.py) · [SVH-PSL example](examples/svh_psl.py) · [HyperNet vs LORPMAN](results/PSL/README.md#hypernet-vs-lorpman) · [VLMOP2](results/PSL/README.md#vlmop2) |
| [Bilevel MOO](academic/bilevel.md) | [MOML][paper-moml] <sub>[Ye et al. 2021 NeurIPS / 2024 AIJ]</sub><br>[FORUM][paper-forum] <sub>[Ye et al. 2024 ECAI]</sub><br>[WC-MHGD][paper-wc-mhgd] <sub>[Zhang et al. 2026 AAAI]</sub><br>[WC-penalty][paper-wc-penalty] <sub>[Zhang et al. 2026 ICML]</sub> | [PF comparison](results/bilevel/README.md) · [Four solvers](examples/bilevel.py) · [Preference sweep](academic/bilevel.md#preference-sweep) |
| [Offline MOO](academic/offline.md) | [PCD][paper-pcd] <sub>[Shrestha et al. 2026 ICLR]</sub><br>[ParetoFlow][paper-paretoflow] <sub>[Yuan et al. 2025 ICLR]</sub><br>[DOMOO][paper-domoo] <sub>[Zhu et al. 2026 ICML]</sub><br>[Offline SPREAD][paper-spread] <sub>[Hotegni & Peitz 2026 ICLR]</sub> | [PCD and ParetoFlow](examples/offline_generators.py) · [DOMOO example](examples/domoo.py) · [SPREAD from fixed data](examples/offline_spread.py) |
| [Bayesian optimization (MOBO)](academic/black-box.md#dirhv-ego) | [SMOG][paper-smog] <sub>[Papenmeier & Tighineanu 2026 arXiv]</sub><br>[DirHV-EGO][paper-dirhv-ego] <sub>[Zhao & Zhang 2024 IEEE TEVC]</sub><br>[PSL-DirHV-EI][paper-psl-dirhv-ei] <sub>[Zhang et al. 2024 NeurIPS]</sub><br>[PSL-MOBO][paper-psl-mobo] <sub>[Lin et al. 2022 NeurIPS]</sub><br>[qLogEHVI][paper-qlogehvi] <sub>[Ament et al. 2023 NeurIPS]</sub><br>[qLogNParEGO][paper-qlognparego]† <sub>[Daulton et al. 2021 NeurIPS]</sub> | [SMOG example](examples/smog.py) · [Five-seed HV curves](results/mobo/README.md#hypervolume-curves) |
| [Zero-order MOO (ZO-MOO)](docs/ZEROTH_ORDER_WORKFLOW.md) | [ES-LS][paper-es-ls]† <sub>[Salimans et al. 2017 arXiv]</sub><br>[ES-MGDA][paper-es-mgda]† <sub>[Li et al. 2025 Mathematics]</sub><br>[MOEA/D][paper-moea-d] <sub>[Zhang & Li 2007 IEEE TEVC]</sub><br>[NSGA-II][paper-nsga-ii] <sub>[Deb et al. 2002 IEEE TEVC]</sub><br>[SMS-EMOA][paper-sms-emoa] <sub>[Beume et al. 2007 EJOR]</sub><br>[NSGA-III][paper-nsga-iii] <sub>[Deb & Jain 2014 IEEE TEVC]</sub><br>[U-NSGA-III][paper-u-nsga-iii] <sub>[Seada & Deb 2016 IEEE TEVC]</sub><br>[R-NSGA-II][paper-r-nsga-ii] <sub>[Deb & Sundar 2006 GECCO]</sub><br>[R-NSGA-III][paper-r-nsga-iii] <sub>[Vesikar et al. 2018 SSCI]</sub><br>[SPEA2][paper-spea2] <sub>[Zitzler et al. 2001 ETH Zürich]</sub><br>[RVEA][paper-rvea] <sub>[Cheng et al. 2016 IEEE TEVC]</sub><br>[AGE-MOEA][paper-age-moea] <sub>[Panichella 2019 GECCO]</sub><br>[AGE-MOEA2][paper-age-moea2] <sub>[Panichella 2022 GECCO]</sub><br>[C-TAEA][paper-c-taea] <sub>[Li et al. 2019 IEEE TEVC]</sub><br>[GDE3][paper-gde3] <sub>[Kukkonen & Lampinen 2005 IEEE CEC]</sub> | [ES curves](results/zero-order/README.md#hypervolume-curves) · [Final iterates](results/zero-order/README.md#final-iterates) · [All 13 MOEAs](docs/MOEA_CATALOG.md) · [Example](examples/moea_catalog.py) · [MOEA curves](results/moea/README.md#hypervolume) |
| [Reinforcement learning (MORL)](academic/morl.md) | [PPO][paper-ppo] <sub>[Schulman et al. 2017 arXiv]</sub><br>&nbsp;&nbsp;+ [LS][paper-ls] <sub>[Zhang et al. 2024 NeurIPS]</sub><br>&nbsp;&nbsp;+ [mTche][paper-mtche] <sub>[Ma et al. 2018 IEEE TEVC]</sub><br>&nbsp;&nbsp;+ [PMGDA][paper-pmgda] <sub>[Zhang et al. 2026 IEEE TETCI]</sub><br>[PG-MORL][paper-pg-morl] <sub>[Xu et al. 2020 ICML]</sub><br>[MORL/D][paper-morl-d] <sub>[Felten et al. 2024 JAIR]</sub><br>[CAPQL][paper-capql] <sub>[Lu et al. 2023 ICLR]</sub><br>[GPI-LS][paper-gpi-ls] <sub>[Alegre et al. 2023 AAMAS]</sub> | [MO-Ant](results/morl/README.md#mo-ant) · [MO-HalfCheetah](results/morl/README.md#mo-halfcheetah) |

All [13 MOEAs](docs/MOEA_CATALOG.md) support native `backend="libmoon"` and [pymoo](https://pymoo.org/) (`backend="pymoo"`, default). When using pymoo, please cite [Blank & Deb (2020)](https://doi.org/10.1109/ACCESS.2020.2990567) and the corresponding algorithm paper. [BibTeX](docs/MOEA_CATALOG.md#citation)

### Problems

Select a problem to see its objectives, Pareto set (PS) and Pareto front (PF).

| Problem family | Supported problems |
| --- | --- |
| [Synthetic functions](docs/PROBLEM_CATALOG.md#synthetic-benchmarks) | [ZDT1](docs/problems/synthetic.md#zdt1), [ZDT2](docs/problems/synthetic.md#zdt2), [ZDT3](docs/problems/synthetic.md#zdt3), [ZDT4](docs/problems/synthetic.md#zdt4), [ZDT5](docs/problems/synthetic.md#zdt5), [ZDT6](docs/problems/synthetic.md#zdt6)<br>[VLMOP1](docs/problems/synthetic.md#vlmop1), [VLMOP2](docs/problems/synthetic.md#vlmop2)<br>[UF1](docs/problems/synthetic.md#uf1), [UF2](docs/problems/synthetic.md#uf2), [UF3](docs/problems/synthetic.md#uf3), [UF4](docs/problems/synthetic.md#uf4), [UF5](docs/problems/synthetic.md#uf5), [UF6](docs/problems/synthetic.md#uf6), [UF7](docs/problems/synthetic.md#uf7), [UF8](docs/problems/synthetic.md#uf8), [UF9](docs/problems/synthetic.md#uf9), [UF10](docs/problems/synthetic.md#uf10) |
| [ManyObjective](docs/MANY_OBJECTIVE_WORKFLOW.md) | [DTLZ1](docs/problems/dtlz.md#dtlz1), [DTLZ2](docs/problems/dtlz.md#dtlz2), [DTLZ3](docs/problems/dtlz.md#dtlz3), [DTLZ4](docs/problems/dtlz.md#dtlz4), [DTLZ5](docs/problems/dtlz.md#dtlz5), [DTLZ6](docs/problems/dtlz.md#dtlz6), [DTLZ7](docs/problems/dtlz.md#dtlz7)<br>[MaF1](docs/problems/maf.md#maf1), [MaF2](docs/problems/maf.md#maf2), [MaF3](docs/problems/maf.md#maf3), [MaF4](docs/problems/maf.md#maf4), [MaF5](docs/problems/maf.md#maf5), [MaF6](docs/problems/maf.md#maf6), [MaF7](docs/problems/maf.md#maf7), [MaF8](docs/problems/maf.md#maf8), [MaF9](docs/problems/maf.md#maf9), [MaF10](docs/problems/maf.md#maf10), [MaF11](docs/problems/maf.md#maf11), [MaF12](docs/problems/maf.md#maf12), [MaF13](docs/problems/maf.md#maf13), [MaF14](docs/problems/maf.md#maf14), [MaF15](docs/problems/maf.md#maf15)<br>[WFG1](docs/problems/wfg.md#wfg1), [WFG2](docs/problems/wfg.md#wfg2), [WFG3](docs/problems/wfg.md#wfg3), [WFG4](docs/problems/wfg.md#wfg4), [WFG5](docs/problems/wfg.md#wfg5), [WFG6](docs/problems/wfg.md#wfg6), [WFG7](docs/problems/wfg.md#wfg7), [WFG8](docs/problems/wfg.md#wfg8), [WFG9](docs/problems/wfg.md#wfg9)<br>**[STCH-Set](docs/MANY_OBJECTIVE_WORKFLOW.md#stch-set)** <sub>[Lin et al. 2025 ICLR]</sub><br>[Convex quadratic](docs/problems/stch-set.md#convex-quadratic) (128 or 1,024 objectives)<br>[Mixed linear regression](docs/problems/stch-set.md#mixed-linear-regression) (1,000 objectives)<br>[Mixed nonlinear regression](docs/problems/stch-set.md#mixed-nonlinear-regression) (1,000 objectives) |
| [Multi-task learning](results/mtl/README.md) | [MultiMNIST](docs/problems/mtl.md#multimnist), [Multi-Fashion-MNIST](docs/problems/mtl.md#multi-fashion-mnist), [Adult](docs/problems/mtl.md#adult), [Credit](docs/problems/mtl.md#credit), [COMPAS](docs/problems/mtl.md#compas) |
| [Engineering design](docs/PROBLEM_CATALOG.md#engineering-benchmarks) | [RE21](docs/problems/engineering.md#re21), [RE22](docs/problems/engineering.md#re22), [RE23](docs/problems/engineering.md#re23), [RE24](docs/problems/engineering.md#re24), [RE25](docs/problems/engineering.md#re25)<br>[RE31](docs/problems/engineering.md#re31), [RE32](docs/problems/engineering.md#re32), [RE33](docs/problems/engineering.md#re33), [RE34](docs/problems/engineering.md#re34), [RE35](docs/problems/engineering.md#re35), [RE36](docs/problems/engineering.md#re36), [RE37](docs/problems/engineering.md#re37)<br>[RE41](docs/problems/engineering.md#re41), [RE42](docs/problems/engineering.md#re42), [RE61](docs/problems/engineering.md#re61), [RE91](docs/problems/engineering.md#re91) |
| [Power systems · SCUC](docs/problems/scuc.md#libmoon-results) | [SCUC-GMLC-3D](docs/problems/scuc.md#scuc-gmlc-3d), [SCUC-GMLC-36D](docs/problems/scuc.md#scuc-gmlc-36d) · 73 buses, 36 hours<br>[SCUC-RTS24](docs/problems/scuc.md#scuc-rts24), [SCUC-RTS24-SPEED](docs/problems/scuc.md#scuc-rts24-speed) · 24 buses, 6 hours |
| [Continuous control](docs/problems/morl.md) | [MO-Ant](docs/problems/morl.md#mo-ant), [MO-HalfCheetah](docs/problems/morl.md#mo-halfcheetah), [MO-Hopper](docs/problems/morl.md#mo-hopper), [MO-Walker2d](docs/problems/morl.md#mo-walker2d), [MO-Swimmer](docs/problems/morl.md#mo-swimmer), [MO-Humanoid](docs/problems/morl.md#mo-humanoid) |

The [49 synthetic benchmarks](docs/PROBLEM_CATALOG.md#synthetic-benchmarks) use their standard objective scales. The three STCH-Set problems use the authors’ code defaults. The [16 engineering problems](docs/PROBLEM_CATALOG.md#engineering-benchmarks) use [reference-front normalization](docs/PROBLEM_CATALOG.md#objective-normalization) by default. Pass `normalize=False` for raw RE values.

The [MORL study](results/morl/) compares LS, mTche and PMGDA on MO-Ant and MO-HalfCheetah with six preference rays and six seeds. PMGDA uses **σ = 0.10** on both tasks.

[paper-ferero]: https://arxiv.org/abs/2412.01773
[paper-pmm]: https://openreview.net/forum?id=4qE0rnS93Z
[paper-paretom3]: https://arxiv.org/abs/2611.18252
[paper-pom]: https://proceedings.mlr.press/v306/li26iu.html
[paper-stch-set]: https://arxiv.org/abs/2405.19650
[paper-palora]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/384c7fe3f5c377efb5f9d1282ae98b81-Abstract-Conference.html
[paper-phn-hvvs]: https://proceedings.mlr.press/v267/chen25br.html
[paper-mosel]: https://arxiv.org/abs/2610.06397
[paper-moml]: https://proceedings.neurips.cc/paper_files/paper/2021/hash/b23975176653284f1f7356ba5539cfcb-Abstract.html
[paper-forum]: https://arxiv.org/abs/2401.09257
[paper-wc-mhgd]: https://arxiv.org/abs/2511.07824
[paper-wc-penalty]: https://proceedings.mlr.press/v306/zhang26er.html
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

Red shows the exact Pareto front, black dots show the eight solutions from seed 0, and dashed lines show preference rays. PMGDA follows the rays. Agg-LS clusters at the endpoints.

![Ten solvers on VLMOP2, with PMGDA in the first panel](docs/figures/vlmop2/pareto-solutions.png)

Each solver ran for 500 steps at a step size of 0.01, starting from ten variables sampled uniformly in $[-0.25,0.25]$.

![Five-seed results for eleven solvers on VLMOP2. PMGDA achieved a mean hypervolume of 0.281 and a mean preference angle of 0.417 degrees.](docs/figures/vlmop2/solver-metrics.png)

## Pareto set learning on VLMOP2

[Reproduction](academic/vlmop2-psl.md) · [Code](scripts/vlmop2_psl/) · [Tests](tests/test_vlmop2_psl.py) · [PSL formulas](academic/psl.md) · [PSL theory](academic/psl-theory.md)

Each network maps preferences to decisions. We trained for 3,000 Adam steps (batch size 128, learning rate 0.001) and evaluated 20 evenly spaced preferences.

For seed 0, each line connects a preference (blue, scaled by 0.4) to its predicted objectives (orange). Red shows the exact front.

![Six Pareto set learning methods on VLMOP2. EPO and PMGDA cover the front, while Agg-LS clusters near the endpoints.](docs/figures/vlmop2/psl-solutions.png)

EPO and PMGDA both reached a mean HV of 0.319. Agg-LS covered the endpoints but missed the middle (HV 0.044).

![Nine metrics for six Pareto set learning methods, reported as mean (population standard deviation). Mean preference angles were 0.336 degrees for EPO and 0.343 degrees for PMGDA.](docs/figures/vlmop2/psl-metrics.png)

## Metric formulas

Both objectives are minimized. Each seed pairs $n$ solutions $y_i$ with their preferences $p_i$ in row order ($n=8$ for finite-set MOO and $n=20$ for PSL).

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

<details>
<summary>Notation for the formulas</summary>

- **Preferences.** $p_i=(w_i,1-w_i)$ with $w_i$ evenly spaced from 0.01 to 0.99. The unit direction is $u_i=p_i/\lVert p_i\rVert_2$ and the projection is $a_i=y_i^\top u_i$.
- **Distances.** $d_{ij}=\lVert y_i-y_j\rVert_2$, $d_i=\min_{j\ne i}d_{ij}$ and $\bar d=\frac{1}{n}\sum_i d_i$.
- **Sparsity.** Among the $m$ nondominated solutions, $z_{k,j}$ is the $k$-th smallest value of objective $j$.
- **HV.** Sort the same points $(x_k,v_k)$ by increasing $x_k$ and set $x_{m+1}=1$.

</details>

Both tables show the mean (population SD) across seeds 0–4. **Bold** marks the best unrounded mean. HV uses $(1,1)$. Only the PSL table [scales Spacing and Sparsity by 100](libmoon/metrics/metrics.py).

## Install the bundled wheel

Run these commands from the repository root on Linux with Python 3.11. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -I scripts/verify_bundle.py
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install packages/libmoon-0.2.2-py3-none-any.whl
python -m pip check
```

Use the wheel and [checksums](packages/SHA256SUMS) from the same commit. Several builds share version `0.2.2`. To install from source, run `python -m pip install .` or `python -m pip install packages/libmoon-0.2.2.tar.gz`. See [tested CPU versions](constraints/cpu-tested.txt).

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

To save and independently verify a CPU run, use the commands below. The last command checks the [recorded results](docs/EVALUATION_RESULTS.md) without retraining.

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

For modern MOBO, run `python -m pip install "packages/libmoon-0.2.2-py3-none-any.whl[mobo-modern]"`. Other extras include `images`, `value-only-ea`, `scuc` and `morl-gpils`. Use Linux for the full control stack. See [dataset requirements](libmoon/third_party/DATASETS.md) and load only trusted checkpoints.

## Development

[Testing and builds](docs/TESTING.md) · [RE37 EPO diagnostics](docs/RE37_EPO.md) · [License](LICENSE) · [Third-party notices](libmoon/third_party/README.md)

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
