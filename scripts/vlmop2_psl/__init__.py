"""CPU reproduction of the six VLMOP2 Pareto set learning experiments."""

from pathlib import Path

DEFAULT_OUTPUT = Path("build/vlmop2-psl")
METHODS = {
    "COSMOS": "agg_cosmos",
    "Agg-LS": "agg_ls",
    "Agg-Tche": "agg_tche",
    "SmoothTche": "agg_stche",
    "EPO": "epo",
    "PMGDA": "pmgda",
}
D, B, T, LR, N, EPS = 10, 128, 3000, 1e-3, 20, 0.01
SEEDS = range(5)
