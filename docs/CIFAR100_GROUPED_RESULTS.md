# Grouped CIFAR-100 results

The known-task evaluation covers **63 fixed models**. The initial 45 models
used LS, Tche and PMGDA. The extension added 15 EPO models and 3 MGDA models.
Each model completed 100 epochs and 22,500 updates. Its final evaluation
used 10,000 official test images with the coarse task ID supplied.

[Five-method table](../results/mtl/README.md#grouped-cifar-100) ·
[Per-model losses and accuracies](../results/mtl/cifar100.json) ·
[Training interface](CIFAR100_GROUPED_MOO.md)

Test hypervolume minimizes the two group mean cross-entropies with reference
(3, 3). For each seed, LS, Tche, PMGDA and EPO supply five models apiece.
MGDA supplies a single point with no preference index. Point counts differ,
so a hypervolume ranking alone cannot establish a uniform per-model advantage.
Macro accuracy averages the equally sized tasks and then models per method.

The [conditional HV2](CIFAR100_CONDITIONAL_HV2.md) single-seed development
check is separate. Run `python -I scripts/verify_results.py` to recompute
the two-dimensional test hypervolumes from the supplied loss pairs.
