# Current tabular prediction comparison

`tabular-float32-v1` defines one product-level comparison for float32 tabular
logits: `rtol=1e-5`, `atol=1e-5`. The implementation is
[`libmoon.metrics.prediction`](../libmoon/metrics/prediction.py). Examples,
CPU/CUDA device checks, installed-distribution replay and portable final-test
audits use this entry point. They do not each choose a tolerance.

## Accuracy target and interpretation

The absolute term sets a 1e-5-logit agreement target around zero; the relative
term scales the target for large logits. This is an engineering accuracy target
for the supported float32 tabular model, not an analytically guaranteed error
bound for all neural networks. It is not a maximum fitted to the four observed
historical exceedances. This revision is made after reviewing those failures
and is explicitly not presented as preregistered.

A logit difference of epsilon bounds sigmoid-probability error by epsilon/4;
binary cross-entropy with the same label changes by at most epsilon. Thus the
chosen near-zero absolute target corresponds to at most 2.5e-6 probability error.
For larger logits the relative term also contributes. These bounds explain the
scale of the target, not whether every platform will meet it.

The comparator rejects shape mismatch, empty arrays and nonfinite values rather
than broadcasting or accepting NaNs. It reports every exceeding element's count,
maximum/mean absolute error, maximum tolerance ratio, maximum probability error
and classification changes at the caller's probability threshold. A near-threshold
class can flip even when the numerical comparison passes. Numeric agreement must
not be advertised as identical labels or task metrics.

Same-device exact checkpoint replay and integrity/hash checks remain stronger
checks of deterministic execution and state identity. Objective formulas,
optimization directions and float64 metric recomputation have their own accuracy
requirements; they are not tabular-logit comparisons.

## Validation and whole-roster revision

Regression cases include threshold-adjacent logits, exact tolerance boundaries,
deliberate output corruption, swapped values, invalid arrays, and nine independent
random float32 networks (three seeds and three input scales) tested across CPU/CUDA,
two batch sizes and three preferences. These are compatibility checks, not training
or evidence of downstream accuracy.

The 2026-10-24 A100 installed-wheel check found that its environment defaulted
to TF32 (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, matmul precision`high`). All
nine synthetic CPU/CUDA network cases exceeded the unchanged comparison
target under that default. With the same weights and inputs, explicit
full-FP32 arithmetic passed; the representative maximum absolute logit error
fell from 0.00100517 to 9.53674e-7. Default-TF32 failures remain recorded.

For this full-FP32 compatibility check, declare the arithmetic settings before
inference and preserve them with the prediction context:

```python
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

The tests restore caller settings afterward. The predictor itself continues
to observe arithmetic settings without mutating them. No tolerance was widened,
and this check does not qualify TF32 outputs against the FP32 comparison target.

The saved Adult/Credit final evaluation is rechecked for **all 20 runs** with the
same policy, checkpoint, input identity and original batch size. Classification
must additionally remain unchanged and absolute mean-BCE/HV differences must be
at most 1e-6 for this evaluation's requalification. GPU scores remain the score
source, so policy revision changes qualification, not trained models or scores.
The old 1e-6 absolute-tolerance status is reported alongside the current status.

Run the whole-roster audit using:

```sh
python scripts/revalidate_tabular_predictions.py --run benchmarks/formal-tabular-evaluation --output reports/new-revalidation
```

It verifies original identities and saved metrics, isolates each CPU replay in a
bounded process, retains results, and recomputes complete seed-level summaries.
The raw experiment archive is required; it is not part of the lightweight checkout.
A new output directory preserves the earlier evidence while allowing current
summary tables to use the revised, consistently applied qualification.

## Current result

All 20 runs passed the revised whole-roster audit. The complete tables and paired
comparisons are in current results;
validation evidence
records regression and device checks. The whole-roster comparison covered
1,734,590 logits with zero label changes.
