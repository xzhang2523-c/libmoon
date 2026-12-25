"""Fixed Figure 7 protocol. No optimizer or optional dependency is imported here."""

PROBLEMS = {"ZDT1": 8, "RE21": 4, "VLMOP1": 8, "VLMOP2": 8}
METHODS = ("DirHV-EGO", "PSL-DirHV-EI", "PSL-MOBO")
UPSTREAM = "PSL-DirHV-EI-upstream"
ALL_METHODS = (*METHODS, UPSTREAM)
SEEDS = tuple(range(5))
BUDGET = 200
BATCH = 5
PAPER_REF = (1.2, 1.2)
SOURCE_REF = (1.0, 1.0)


def checkpoints(problem):
    return [*range(11 * PROBLEMS[problem] - 1, BUDGET, BATCH), BUDGET]


def stem(problem, method, seed):
    return f"{problem}_{method}_{seed}"
