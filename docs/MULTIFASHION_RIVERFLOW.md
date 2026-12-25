# MultiFashion and RiverFlow RF1 workflows

The example `examples/supervised_families.py` provides local data loading,
eight method routes, epoch checkpoints, independent evaluation and inference
bundles. Its default is a two-epoch development run on selected training rows.
Dataset files are supplied by the user; the library does not download them.

```bash
python examples/supervised_families.py --family multifashion --data /data/multi_fashion.pickle --method pcgrad --output /results/fashion-dev
python examples/supervised_families.py --family rf1 --data /data/rf1.arff --method mgda --output /results/rf1-dev
```

The eight method names are `ls`, `mgda`, `pcgrad`, `famo`, `fairgrad`, `cagrad`,
`nashmtl` and `sdmgrad`. `--device cuda` selects CUDA explicitly. `--resume`
loads a complete epoch checkpoint; `--epochs` then counts additional epochs.
Use a new output directory. Exact continuation requires the same runtime,
device backend, numerical settings, method configuration and source rows.

## Data identities and preprocessing

MultiFashion is the two-garment dataset `multi_fashion.pickle` linked by
[EPOSearch](https://github.com/dbmptr/EPOSearch/tree/19f14dd61e1d137fe157d8abada68cba8ae04f83/multiMNIST)
and the [ParetoMTL authors](https://github.com/Xi-L/ParetoMTL).
It differs from `multi_fashion_and_mnist.pickle`. Its four numeric arrays
contain training images/labels followed by test images/labels. The training-only
loader constructs the first two arrays and skips the serialized test payloads.
It checks 120,000 training rows, 36x36 grayscale shape and two labels in [0,9].
Numeric NPZ training exports are also supported. Pixel values are preserved
and cast to float32; normalization, resizing and augmentation are not inferred.
The example selects disjoint training and development evaluation rows from
this training pool and never evaluates the official test arrays.

RF1 has 64 features and eight regression targets. The schema and preprocessing
follow [EPOSearch's data notebook](https://github.com/dbmptr/EPOSearch/blob/19f14dd61e1d137fe157d8abada68cba8ae04f83/mtr/data/DataExploration.ipynb):
drop rows with missing values, use the last eight columns as targets, then
`train_test_split(test_size=.3, random_state=42)`. Features and targets are cast
to float32 without scaling. The provider file
[OpenML RF1 v2, id 41483](https://www.openml.org/api/v1/json/data/41483)
contains 9,125 rows; this procedure removes 120 rows and yields 6,303 training
and 2,702 reserved rows. Its MD5 is `744a74485a48f744cb68fd7f8a5dd1b5`.
Call `load_rf1_training(path, expected_md5=...)` to enforce that provider
identity. The original EPO local ARFF checksum is unavailable, so this mirror
is not asserted to be byte-identical to the original experiment file.
Reserved rows are excluded from development training and evaluation.

## Models, loss and method semantics

MultiFashion reuses the author-shaped `pmtl_2019` MultiLeNet: shared convolutional
and feature layers, two private ten-class heads, two cross-entropy losses.
Method semantics, Adam settings and complete method states are those of
`MultiMNISTTrainer`. This library configuration differs from the EPO scripts'
SGD and optional Xavier initialization; it is not an exact replay of those scripts.

RF1 uses the active graph in
[EPO's regression model](https://github.com/dbmptr/EPOSearch/blob/19f14dd61e1d137fe157d8abada68cba8ae04f83/mtr/model_fnn.py):
64→32→16→8→8, tanh after each hidden layer, eight separate mean squared errors.
All 2,816 active parameters are shared; there are zero private parameters.
EPO also declares eight Linear(50,10) layers that its forward never uses.
Those 4,080 unused parameters are omitted. A locked author fixture checks exact
forward, loss and active-gradient equivalence. SGD uses learning rate 1e-4,
momentum zero and batch size 256. No formal training budget is inferred from
the author's `niter=100` loop, which actually includes epochs 0 through 100.

RF1 LS averages the eight losses. MGDA combines their complete active-parameter
gradients. PCGrad sums projected gradients; CAGrad uses alpha=.5 and rescale=1.
The RF1 CAGrad route has an explicit `cagrad_regression_scaled_dual_fp64.v2`
identity. Large raw RF1 losses caused the original SLSQP solve to fail. This
route computes the same dual formula in float64, multiplies its objective by
one positive constant and supplies its analytic derivative. The minimizer and
epsilon=1e-8 are preserved; model gradients and the returned direction remain
float32. It retains the 100-iteration budget, uses ftol=1e-15 and checks a
normalized simplex dual gap no greater than 1e-7. The existing image CAGrad
route is unchanged. Independent SOCP comparisons cover multiple gradient scales.
FairGrad, Nash-MTL and FAMO reuse the existing gradient clipping and method
states. FAMO updates its task state after the model update using the same batch.
SDMGrad uses three independently sampled batches with the existing FP64 core
(lambda=.3, twenty coefficient iterations). The paired primary order and its
two auxiliary sampling streams are saved separately. No missing-task padding
or invented private heads are used.

## Evaluation, reload and source license

`evaluate_regression` accumulates per-target squared errors in float64 over
all supplied rows, including a short final batch. It retains the model's prior
train/eval modes. `save_riverflow_bundle` writes model weights and JSON metadata;
`load_riverflow_bundle` verifies schema, architecture, dtype and state digest.
Bundles support CPU prediction independently of the optimizer and dataset.
Epoch checkpoints additionally retain model/optimizer/method state, counters,
primary/auxiliary RNGs and Python/NumPy/Torch RNGs.

EPO source is locked at `19f14dd61e1d137fe157d8abada68cba8ae04f83` under MIT;
its license is included at `libmoon/third_party/EPOSearch-LICENSE.txt`.
Dataset redistribution rights are separate from code licensing. This workflow
does not bundle raw datasets or issue a release.
