# Results

[MTL](mtl/) · [MORL](morl/) · [PSL](PSL/) · [Bilevel MOO](bilevel/) · [MOBO](mobo/) · [Zero-order MOO](zero-order/)

## [Multi-task learning](mtl/)

Compare PMGDA and nine other solvers on five datasets. The [full report](mtl/) includes loss plots, objective definitions and links to the measured coordinates.

[Adult](mtl/#adult) · [Credit](mtl/#credit) · [COMPAS](mtl/#compas) · [MultiMNIST](mtl/#multimnist) · [Multi-Fashion-MNIST](mtl/#multi-fashion-mnist)

[Reproduction](mtl/#reproduction)

## [Multi-objective reinforcement learning](morl/)

[MO-Ant](morl/#mo-ant) and [MO-HalfCheetah](morl/#mo-halfcheetah) use six rays, six evaluation seeds and a fixed step size of 0.0002. PMGDA uses **σ = 0.1** on both tasks. Its mean HV reached 97.38% of LS on Ant and 101.27% on HalfCheetah.

[Return plots](morl/figures/returns.png) · [Why tune σ?](morl/#why-tune-sigma) · [Reproduction](morl/#reproduction) · [Earlier three-task study](morl/three-task/)

## [Pareto set learning (PSL)](PSL/)

[HyperNet vs LORPMAN](PSL/#hypernet-vs-lorpman) compares preference mappings and hypervolume on MultiMNIST, Multi-Fashion-MNIST and VLMOP1 across six seeds.

[Mapping figure](PSL/#preference-mapping) · [Six-seed table](PSL/#six-seed-hypervolume) · [Training curves](PSL/#training-progress) · [Reproduction](PSL/reproduction.md)

[VLMOP2](PSL/#vlmop2) compares six methods at 20 preferences per model. See the [predicted solutions](PSL/#predicted-solutions), [five-seed results](PSL/#five-seed-results) and [training instructions](PSL/#reproduction).

## [Bilevel MOO](bilevel/)

Compare MOML, FORUM, WC-MHGD and WC-penalty with the exact Pareto fronts on the quartic and unit-circle examples from Appendix G of the WC-penalty paper. The comparison uses six paired seeds.

[PF plots](bilevel/#pareto-fronts) · [Coverage and feasibility](bilevel/#coverage-and-feasibility) · [Reproduction](bilevel/#reproduction)

## [Multi-objective Bayesian optimization (MOBO)](mobo/)

[Log HV difference](mobo/README.md#log-hv-difference) compares eight curves, including JES, STAGE-BO and MOCOBO, at the same evaluation budgets.

We compared DirHV-EGO, PSL-DirHV-EI and PSL-MOBO on ZDT1, RE21, VLMOP1 and VLMOP2 over five paired seeds. At 200 evaluations with reference (1, 1), DirHV-EGO led on ZDT1 and RE21. PSL-MOBO led on VLMOP1 and VLMOP2.

[HV curves](mobo/#hypervolume-curves) · [Reference points](mobo/#figure-caption-reference) · [PSL-DirHV-EI updates](mobo/#psl-dirhv-ei-updates) · [Reproduction](mobo/reproduction.md)

## [Zero-order multi-objective optimization](zero-order/)

### [Evolution strategies (ES)](zero-order/#hypervolume-curves)

ES-LS, ES-MGDA and scrambled Sobol sampling use 5,448 evaluations per seed on the same four problems. ES-LS had the highest mean archive HV across five seeds on each problem. On VLMOP2, ES-MGDA retained more coverage in its final eight points.

[HV curves](zero-order/#hypervolume-curves) · [Objective pairs](zero-order/#objective-pairs) · [Final iterates](zero-order/#final-iterates) · [Reproduction](zero-order/reproduction.md)

### [Multi-objective evolutionary algorithms (MOEA)](moea/)

Compare MOEA/D, NSGA-II and SMS-EMOA on ZDT1, VLMOP2 and three-objective DTLZ2. Each run uses 1,800 evaluations, including 45 initial designs shared by the methods for each seed.

[Five-seed HV curves and table](moea/#hypervolume) · [Per-seed measurements](moea/hypervolume.csv) · [Reproduction](moea/#reproduction)
