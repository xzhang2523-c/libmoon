# Use existing cores with your own neural network

`examples/custom_neural_workflow.py` owns its model, losses, data loop, optimizer,
checkpoint and inference code. Copy it into a user project after installing
LibMOON. It imports `MGDAUBCore` and `FAMOCore` from `libmoon.solver.gradient`;
neither a model registry edit nor an image trainer is required.

The example model has seven features, a shared12-unit tanh layer and three
regression heads. The generated101/32 train/development rows illustrate the
interface. Their errors are not a real-data benchmark or method ranking. Change
the user model and loss functions in the example to define a different task.
The built-in MultiMNIST trainer retains its documented MultiLeNet restrictions.

```bash
python custom_neural_workflow.py --method mgda --epochs 1 --output mgda-prefix
python custom_neural_workflow.py --method mgda --epochs 2 --checkpoint mgda-prefix/checkpoint.pt --output mgda-final
python custom_neural_workflow.py --method famo --epochs 1 --output famo-prefix
python custom_neural_workflow.py --method famo --epochs 2 --checkpoint famo-prefix/checkpoint.pt --output famo-final
```

`--epochs` means additional complete epochs. With batch24, each example epoch
contains five model updates, including the five-row tail. To supply local data,
use `--data dataset.npz` with `train_x`, `train_y`, `dev_x`, `dev_y`: inputs are
N×7 and targets are N×3 finite arrays. Both processes must use the same data.

| Method | Information and model update | Private heads / state |
|---|---|---|
| Shared-parameter MGDA | Per-task shared gradients enter the existing minimum-norm core; returned coefficients weight one loss backward | Each head receives its weighted own loss; no representation-gradient MGDA-UB equivalence claim |
| FAMO | Loss/state API, one weighted model backward, shared-only clip1, then a same-batch post-model forward and task-weight update | Heads follow the same weighted objective; task logits and their separate Adam state are saved; no full model-task Jacobian |

The checkpoint preserves model Adam, FAMO's complete state when selected,
shuffle generator, counters, loss history and the input identity. Saving during
an incomplete epoch is rejected. After an interruption, `load_state_dict()` can
restore a complete saved boundary on the same `UserLoop` instance or a new one.
The model has no dropout; all training randomness is the saved local sampler.
Same-stack CPU continuation is the documented contract. An inference model is
a separate artifact.

For prediction, save an NPZ containing `x` with N×7 new inputs. Labels and
training data are unnecessary:

```bash
python custom_neural_workflow.py --consume famo-final/model.pt --inputs new-inputs.npz --output prediction
```

The output contains `predictions.npz` and a JSON result. An optional `y` array
adds MSE reporting. Inference constructs only the user model; it does not load
the training checkpoint or create an optimizer. Complete application state
remains the user's responsibility, as illustrated by this executable example.

## User edits and a second model

To define a different application, edit the model, task loss function, data
validation, parameter partition and saved model constructor in the user's
script. The library cores remain unchanged. This is an executable template
contract; the built-in image trainers retain their own architecture limits.

`examples/custom_multitask_classifier.py` supplies a different user template:
five inputs, a9-unit SiLU trunk, four-class and scalar heads, cross-entropy and
Huber losses, and SGD with momentum. Both MGDA and FAMO use the same public
imports. Copy it outside the checkout, then run:

```bash
python custom_multitask_classifier.py --method famo --steps 2 --output prefix
python custom_multitask_classifier.py --method famo --steps 2 --checkpoint prefix/checkpoint.pt --output final
python custom_multitask_classifier.py --consume final/model.pt --inputs new-inputs.npz --output prediction
```

The input-only NPZ contains finite N×5 `x`. Prediction uses the model constructor
owned by this script and needs neither labels nor training data. Invalid feature
shapes are rejected before prediction output is created. Recovery is at a
completed model/method update in the same CPU numerical stack.

## Positive losses in FAMO

The first regression example defines `MSE + .05` with zero declared lower bounds.
The constant keeps positive loss distances. It leaves individual MSE gradients
unchanged, but FAMO uses inverse loss distances and pre/post-model log progress:
the effective weighted model gradient, task-logit update and resulting model
step can change. The constant is an application choice, not a method-neutral
rescaling or a reason to treat two such trajectories as equivalent.

The classifier example similarly declares its `.02`/`.01` loss floors. Users
must choose valid task losses and justified lower bounds for their problem;
`FAMOCore.set_min_losses` configures the latter, and nonpositive distances after
epsilon are rejected. A loss translation with unchanged bounds must retain its
own method/application identity.
