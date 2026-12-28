"""Select two distinct designs from joint posterior draws, both losses minimized."""

import numpy as np
from libmoon.solver.gradient import pom_gaussian_samples, select_pom


def main():
    mean = np.array([[0.1, 0.9], [0.5, 0.5], [0.8, 0.2], [0.9, 0.9]])
    draws = mean + np.random.default_rng(0).normal(0, 0.02, (64, *mean.shape))
    print("POM-CDF", select_pom(draws, 2))
    print("POM-H", select_pom(draws, 2, reference=[1, 1]))
    observed = [[0.25, 0.95], [0.65, 0.6], [0.9, 0.4]]
    boxes = pom_gaussian_samples(mean, np.full_like(mean, 0.1), observed, seed=7)
    print("Gaussian boxes", select_pom(boxes, 2, observed=observed))


if __name__ == "__main__":
    main()
