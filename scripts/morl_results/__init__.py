"""Six uniformly spaced angles on the PG-MORL fronts, one grid per task."""
import math

TASKS = ("Ant", "HalfCheetah", "Swimmer")
# Red marker centers in the Ours row, Xu et al., Supplementary Fig. 9.
ENDPOINTS = {
    "Ant": ((872.52, 2777.41), (2680.61, 1137.40)),
    "HalfCheetah": ((500.35, 2499.74), (2452.61, 1483.18)),
    "Swimmer": ((12.59, 149.98), (258.85, 27.17)),
}
COUNT = 6


def angles(task):
    left, right = (math.atan2(y, x) for x, y in ENDPOINTS[task])
    return tuple(left + i * (right - left) / (COUNT - 1) for i in range(COUNT))


def rays(task):
    return tuple((math.cos(t) / (math.cos(t) + math.sin(t)),
                  math.sin(t) / (math.cos(t) + math.sin(t))) for t in angles(task))


RAYS = {task: rays(task) for task in TASKS}
SEEDS = (0, 1, 2)
EVALUATIONS = 10
UPDATES = 512
STEPS = 256
ENVS = 8
BATCH = STEPS * ENVS
EXTRA_UPDATES = 128
PAPER_SIGMAS = (0.85, 0.95, 0.99)
LOWER_SIGMAS = (0.05, 0.30, 0.60)
CANDIDATES = LOWER_SIGMAS + PAPER_SIGMAS
VALIDATION_SEEDS = (3, 4)
VALIDATION_UPDATES = 256
