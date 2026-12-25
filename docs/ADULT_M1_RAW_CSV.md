# Original Adult M1: saved training preprocessing and raw CSV inference

`AdultM1Predictor` exports and consumes an existing `FullyConnected` M1 with
128/128 hidden units. The bundle includes its fitted **training split**
vocabulary, scaling statistics and float32 weights. Prediction accepts raw
Adult rows and performs no fitting. This is a separate inference schema from
the conditional LoRA model.

```python
from libmoon.model.adult_m1_predictor import (
    AdultM1Predictor, save_adult_m1_bundle,
)
from libmoon.problem.mtl.loaders.adult_loader import Adult
from libmoon.model.fair_model import FullyConnected
import pandas as pd
import torch

# Use the same training CSV/split and existing M1 that produced the weights.
training = Adult("train", data_root="/data/mtl")
model = FullyConnected((training.x.shape[1],), architecture="M1").float()
model.load_state_dict(torch.load("existing_m1_weights.pt", weights_only=True))
save_adult_m1_bundle(model, training, "adult_m1_bundle")

# This part may run in a fresh process, with only the bundle and raw rows.
predictor = AdultM1Predictor.load("adult_m1_bundle", device="cpu")
result = predictor.predict(pd.read_csv("unlabelled_adult_rows.csv"))
print(result["probabilities"], result["predicted_labels"])
```

The fitted dataset must be the actual training dataset used for the model;
the exporter cannot establish that identity from a weight tensor alone. Keep
the model's training provenance with the bundle's user metadata. Exporting
does not train the model, choose a threshold or use validation labels.

For a script entry, copy or run `examples/adult_m1_predict.py`:

```shell
python adult_m1_predict.py --bundle adult_m1_bundle \
  --csv unlabelled_adult_rows.csv --output predictions --batch-size 128
```

The output contains logits, probabilities, predicted labels, row positions and
unknown category counts. `income` and `gender` are not needed for inference.
Extra columns are ignored. Previously unseen categorical values use an all-zero
one-hot block before the saved standardization; the vocabulary is never fitted
again on inference rows. CSV row order is preserved. Output directories and
bundle directories must be new, which preserves previous artifacts.

The actual input dimension follows the train-only vocabulary. The verified
Adult case has **87 input features and 27,905 parameters**; the historical
whole-data vocabulary produced 88 features. The train-only case is an explicit
safe revision and does not reproduce that historical preprocessing trajectory.

The finite workflow validation reused two existing LS/EPO models without
training, exported 288 label-free raw rows per model and reproduced the original
features and logits in fresh CPU processes. The installed-wheel check ran
outside the checkout. This verifies the inference path; it does not establish
a full-data fairness result. Hard TPR/FPR/equalized-odds metrics require labels
and group attributes and are separate from the historical differentiable DEO
surrogate used as a training objective.
