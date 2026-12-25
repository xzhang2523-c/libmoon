# Source-defined Swimmer preference PPO

`PGMorlPPO('MO-Swimmer-v2', preference, seed)` supports training, full-state
boundary recovery and separate CPU policy evaluation for the pinned PG-MORL
task migration. The source is `mit-gfx/PGMORL` commit
`71fd9ac1128ca129de4a7c8725d5f650e329379f`; the environment keeps its bundled XML,
eight observations, two physical actions, deterministic initial reset and
500-step episode limit. Its vector reward is x velocity and
`0.3 - 0.15*sum(applied_action**2)`; both are maximized without normalization.
Gymnasium 1.2.3 / MuJoCo 3.3.7 is an explicit migration from the legacy backend.

The earlier modern Swimmer path uses `PreferencePPO` and
`examples/morl_swimmer_train.py`. Its model, reward/reset/episode identity and
completed 131,072-transition paths retain their original evidence. They do not
serve as training results for this source task.

Install the matching candidate with the `morl` extra and take examples from its
matching source distribution. A finite train/save/resume/evaluate path is:

```sh
python examples/morl_pgmorl_train.py --environment MO-Swimmer-v2 --preference .5 .5 --seed 260 --budget 6144 --stop-after 1024 --checkpoint-every 1 --device cpu --output results/source-swimmer-prefix
python examples/morl_pgmorl_train.py --resume results/source-swimmer-prefix/update-0002.pt --device cpu --output results/source-swimmer-resumed
python examples/morl_pgmorl_train.py --evaluate results/source-swimmer-resumed/policy.pt --episodes 2 --eval-mode stochastic --eval-reset-seed 520260 --eval-action-seed 530260 --device cpu --output results/source-swimmer-evaluation
```

For CUDA, select `--device cuda` in both training commands. Full-state training
recovery preserves the numerical backend, original budget/configuration, model,
Adam, CPU action/minibatch generator, MuJoCo integration state, environment RNG,
episode counters and histories. Evaluation independently loads the policy on CPU;
its probe gates remain atol 2e-6 / rtol 2e-5. Output directories are exclusive.

The finite development check used one seed/preference, two environments x 256
steps, four PPO epochs and minibatch 64, with the existing two-layer 64-unit
actor/vector critic. Each complete update uses 512 interactions and 32 Adam
steps. Paired CPU/CUDA paths each finished 12 updates and 6,144 interactions.
Fresh-process update2-to4 controls each used another 1,024 interactions and
matched the uninterrupted complete numerical state exactly, excluding duration
fields only. Total training/control cost was 14,336 interactions; six final CPU
evaluation episodes used 3,000 additional interactions. All twelve action and
minibatch sampler boundaries match between backends.

| Hardware / execution | Measured transitions/s |
|---|---:|
| Single-thread local CPU | 751.85 |
| Local RTX 4060 Laptop GPU | 328.45 |

Rates use the final ten of twelve updates and include sampling, GAE and PPO,
excluding construction/import/checkpoint I/O. CPU throughput was
2.289 times GPU throughput in this small-network recipe.
Other low-priority local validation work was present, so these are practical
resource measurements rather than an isolated hardware benchmark. CPU is the
resource choice for this recipe; other batching/networks require measurement.

Same-backend recovery passed, while final CPU/CUDA model parameters differed by
up to 0.00985137. Matched initial state and
random streams do not establish cross-backend training equivalence. No inference
tolerance or environment definition was changed. This is finite development
qualification, without a new multi-seed formal policy-quality claim. See
the dated source/evidence summary.
