# Portable tabular LoRA model bundles

`MTLPSLLoRAModel.save_bundle` exports a fitted model for prediction without the
original training CSV, split generation or preprocessing fit. Load it through
`libmoon.model.tabular_predictor.TabularPredictor`. Schema 1 supports the existing
float32 M1/rank-5 network for Adult, Credit and both explicit COMPAS profiles.
The library must be installed in the inference environment.

## Train, export and predict

```python
import pandas as pd
from libmoon.model.lora_model import MTLPSLLoRAModel
from libmoon.model.tabular_predictor import TabularPredictor

model = MTLPSLLoRAModel("adult", data_root="data").to("cuda")
model.optimize(1)  # Short workflow check, not a convergence experiment.
model.save_bundle("results/adult/bundle", threshold=0.5)

# This part can run in another directory/process with no training data.
predictor = TabularPredictor.load("results/adult/bundle", device="cpu")
raw = pd.read_csv("new_rows.csv")
prediction = predictor.predict(raw, [[0.2, 0.8], [0.5, 0.5]], batch_size=128)
print(prediction["probabilities"])
print(prediction["unknown_category_counts"])
```

Export requires a new output directory and fails if it already exists. The bundle
contains `metadata.json` and `weights.pt`. JSON records dataset, feature profile,
raw column names, fitted category order, encoded feature names, training means
and scales, architecture/recipe versions, class meaning and fixed threshold.
Weights contain CPU tensors, loaded with `weights_only=True` and a SHA-256
consistency check. Optimizer state and training rows are not included; this is an
inference bundle, not a training-resume checkpoint.

The training and inference models share the same network implementation and state
dictionary keys. Preprocessing at inference uses the saved numerical state, not
a serialized sklearn estimator. No call to `fit` or `fit_transform` is needed.
The deterministic raw-feature preparation functions are shared with the training
loaders and identified by a recipe version. The format does not promise support
for arbitrary custom networks or transformers.

## Input contract

Pass a nonempty pandas DataFrame in the **original raw CSV feature conventions**,
before one-hot encoding or standardization. Required columns are listed in
`predictor.metadata['raw_columns']`.

| Input situation | Behavior |
| --- | --- |
| Columns appear in a different order | Reordered by saved names before transformation |
| Extra columns, including labels/groups | Ignored; not added to the model input |
| A required column is absent | Explicit error listing missing columns |
| Duplicate column names or empty input | Explicit error |
| Missing predictor value / invalid date / nonfinite numerical value | Error; no implicit imputation |
| String values in a numeric predictor | Error; no silent type conversion |
| Unseen category of the expected type | All-zero one-hot block before scaling, matching the fitted `handle_unknown='ignore'` policy; count reported per column |

Adult retains the historical explicit `?` substitutions and education/marital
grouping. Those substitutions are distinct from missing values such as NaN,
which the new prediction API rejects. Credit preserves its categorical column
selection and category values. Fitted category order and numeric feature order
are saved, including the StandardScaler transformation applied after encoding.

COMPAS `baseline` needs only age, c_charge_degree, race, age_cat and priors_count.
It does not require outcomes, sex, dates or the fields used to select the training
cohort. `legacy` preserves its historical outcome-containing inputs; it requires
c_jail_in/c_jail_out and computes floor-to-days length_of_stay with the same
recipe. The profile is stored in the bundle and cannot be switched at prediction
time. See the feature audit for interpretation.

Prediction does **not** apply the retrospective COMPAS cohort filter. All supplied
rows remain in their original order; using the API on a new population does not
establish the model's validity on that population. Training/evaluation cohort
selection remains unchanged in the data loader.

Preferences have shape `(n_preferences, 2)`, must be finite and nonnegative, and
each row must sum to one within 1e-6. They are inputs to the existing LoRA model;
passing one does not certify any target trade-off was attained. The historical
network uses the first component for its low-rank adaptation; the simplex
constraint fixes the second component accordingly.

## Prediction output and command-line use

`logits`, `probabilities` and `predicted_labels` have shape
`(n_preferences, n_input_rows)`. `row_positions` are positional indices into the
supplied DataFrame, independent of its pandas index labels. Classification uses
the saved probability threshold, with equality assigned to class 1. Thresholding
is computed in logit space; the threshold is never fitted on the new data.
`unknown_category_counts` reports each categorical column, and `threshold`
records the classification threshold. Labels and group membership are only needed
if the caller subsequently computes evaluation/fairness metrics.

The training example now exports `bundle/`, `prefs.json`, and `val-inputs.csv` /
`test-inputs.csv`, alongside its previous objectives and prediction reports. The
CSV rows match the order of the corresponding saved prediction arrays. The
existing `model.pt` remains a weights-only compatibility artifact; use `bundle/`
for independent inference.

```powershell
python examples/tabular_workflow.py --dataset adult --data-root libmoon/problem/mtl/mtl_data --device cuda --output-dir build/results/adult-portable
python examples/tabular_predict.py --bundle build/results/adult-portable/bundle --input build/results/adult-portable/test-inputs.csv --prefs build/results/adult-portable/prefs.json --device cpu --output build/results/adult-portable/reloaded.npz
```

Use an activated environment with LibMOON installed. The training command above
requires CUDA-enabled Torch and an available GPU; select `--device cpu` for a CPU
environment. Run from the checkout so the example and data paths resolve. Choose
a new output directory for each training run because bundle export refuses to
overwrite an existing bundle. Prediction overwrites its output NPZ if present.

The prediction command can run from another directory when its arguments point
to the transferred bundle, predictor CSV and preferences JSON. It has no
`--data-root` argument and defaults to CPU. Its NPZ contains the output arrays,
preferences and JSON-encoded unknown-category counts, readable with
`allow_pickle=False`.

## Numerical reproducibility contract

Portability means the bundle carries the fitted preprocessing and model state
needed for inference without training data. It does not promise identical floating
point outputs across devices, batch sizes, library versions or hardware.

| Layer | What is checked | What it does not establish |
| --- | --- | --- |
| Bundle integrity | Weight-file SHA256, schema/architecture, strict state loading and saved preprocessing | Integrity alone does not certify prediction accuracy |
| Same-environment replay | Fixed rows, preferences, float32 state, batch size and recorded runtime settings; compare against a stated reference | A fixed device name alone does not imply bitwise reproducibility |
| Cross-device replay | Row/preference identity and caller-declared numerical thresholds, with CPU/CUDA context preserved | No universal CPU/CUDA tolerance or bitwise-equality guarantee |

The current product comparison uses `tabular-float32-v1`, with
`rtol=1e-5, atol=1e-5`, through `libmoon.metrics.prediction.assert_logits_close`.
The same entry point is used by examples, tests and portable evaluation. Earlier
workflow checks used absolute tolerances of 1e-6 or 2e-6; those are historical
records. See [the current policy and its validation](PREDICTION_NUMERICS.md).

For an elementwise comparison with reference `b`, the allowed error is
`atol + rtol * abs(b)`. Record the reference direction, maximum absolute error,
number of exceeding elements and chosen tolerances. Small aggregate metric
changes do not replace this check. Predictions near the classification threshold
can change class under small rounding differences; unchanged labels on existing
fixtures do not guarantee unchanged labels on other inputs.

Keep batch size and arithmetic settings fixed when reproducing a result. Diagnose
a mismatch by checking weights, metadata, row order, preferences and preprocessing
before considering device arithmetic. Changes to the policy require accuracy justification, regression checks and
consistent revalidation of all affected runs, including both prior successes
and failures.

## Prediction context

`predictor.prediction_context(batch_size=128)` returns a JSON-serializable snapshot
of device/dtype, Python/Torch/NumPy versions, CPU thread counts, deterministic and
matrix-precision settings, CUDA runtime/GPU name, CUBLAS workspace setting, model
mode, predictor source hash and the original bundle weight hash. It observes the
settings without changing them. Capture it next to a prediction using that batch
size. Matching contexts are diagnostic evidence, not proof of exact equivalence;
they are not an exhaustive hardware or native-library inventory. The weight hash
identifies the loaded bundle, not any subsequent manual parameter edits.

The prediction CLI now writes an additional scalar string array,
`prediction_context_json`, into the NPZ. It also records hashes of the raw input
CSV, preference JSON and bundle metadata. Read it without enabling pickle:

```python
import json
import numpy as np

with np.load("reloaded.npz", allow_pickle=False) as saved:
    context = json.loads(saved["prediction_context_json"].item())
```

Old bundles remain loadable: bundle schema 1 is unchanged. Old prediction files
lack this extra context; do not invent their missing runtime settings. Existing
prediction arrays and the `predict()` result dictionary are unchanged.

## Validation scope

A fresh Windows/Python 3.11/Torch 2.6 CPU installation also loaded historical
Adult, Credit and COMPAS integration bundles from outside the checkout. The
standalone prediction CLI matched archived logits within `rtol=1e-5, atol=1e-6`
for all three datasets. See the clean-install evidence（历史材料未随本快照提供）.
This is a portability check using existing workflow fixtures, not new training
or the final Adult/Credit performance evaluation.

Tests cover all four dataset/profile combinations on CPU and CUDA, compare
transformed features exactly against the existing sklearn pipeline, remove the
original dataset path before loading, and prohibit fitting during inference.
A separate process test trains on CUDA when available, hides CUDA from the CPU
child, runs in a fresh directory and compares predictions. Column reordering,
unknown categories, invalid values, corrupted weights and COMPAS row preservation
are checked explicitly.

Real CSV equivalence checks compare feature/label/group/row-index hashes for all
12 dataset-profile/split combinations with the prior installed version. Their
saved evidence is `build/validation/round12-cuda/loader-equivalence.json`. Short
training checks measure workflow correctness, not generalization or convergence.

The context addition was checked with CPU/CUDA regression cases and three older
model bundles. Their saved CPU logits, probabilities, labels and row positions
were reproduced exactly in the checked environment. This is bounded compatibility
evidence, not a general cross-device equality claim. See the
validation receipt.
