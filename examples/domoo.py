"""Train on a frozen design. Query the true VLMOP2 only for the final check."""

import numpy as np

from libmoon.solver.psl import DOMOO
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP2", n_var=2)
    x = np.random.default_rng(2).uniform(-1, 1, size=(512, 2))
    y = problem.evaluate(x)
    model = DOMOO([problem.lbound, problem.ubound], seed=2)
    model.fit(x, y)
    selected = model.select(8, pool_size=64)
    print("Sources", selected["source"])
    print("Selected designs evaluated after training")
    print(problem.evaluate(selected["x"]).round(4))


if __name__ == "__main__":
    main()
