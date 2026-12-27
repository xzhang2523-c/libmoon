"""Shared pymoo algorithms for in-memory and checkpointed minimization."""

import math

MOEA_METHODS = ("moead", "nsga2", "smsemoa")


def canonical_method(method):
    """Accept paper labels in addition to the compact command-line names."""
    if not isinstance(method, str):
        raise ValueError("Expected a method name")
    key = method.strip().lower().replace("-", "").replace("/", "")
    return {"nsgaii": "nsga2", "nsgda2": "nsga2", "smsmoea": "smsemoa"}.get(key, key)


def make_algorithm(config, initial):
    """Construct an independent backend with a paired unit-cube initial design."""
    method = config["method"]
    size = config["population_size"]
    operators = {}
    if config.get("binary"):
        from pymoo.operators.crossover.pntx import TwoPointCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation

        initial = initial.astype(bool)
        operators = dict(crossover=TwoPointCrossover(), mutation=BitflipMutation())
    if method == "moead":
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.decomposition.tchebicheff import Tchebicheff
        from pymoo.util.ref_dirs import get_reference_directions

        m, p = config["n_obj"], config["reference_partitions"]
        if math.comb(m + p - 1, p) != size:
            raise ValueError("MOEA/D population must equal the reference lattice size")
        directions = get_reference_directions("das-dennis", m, n_partitions=p)
        return MOEAD(ref_dirs=directions, n_neighbors=min(10, size), prob_neighbor_mating=0.9,
                     decomposition=Tchebicheff(), sampling=initial, **operators)
    if method == "nsga2":
        from pymoo.algorithms.moo.nsga2 import NSGA2

        return NSGA2(pop_size=size, sampling=initial, **operators)
    if method == "smsemoa":
        from pymoo.algorithms.moo.sms import SMSEMOA

        # Steady state: exactly one child competes with the parent population.
        # The selection reference is internal to pymoo, separate from reported HV.
        return SMSEMOA(pop_size=size, sampling=initial, n_offsprings=1, normalize=True, **operators)
    raise ValueError(f"Unknown evolutionary method: {method}")
