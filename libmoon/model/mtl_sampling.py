"""Checkpointable auxiliary sampling, independent of paired primary epoch order."""
import copy

import numpy as np


class AuxiliaryBatchSampler:
    def __init__(self, seed):
        self.seed = seed
        self.generators = [np.random.default_rng(seed + 1000003 * (i + 1)) for i in range(2)]
        self.calls, self.samples = [0, 0], [0, 0]

    def config(self):
        return dict(identity='two_PCG64_choice_without_replacement.v1', seed=self.seed,
                    stream_seeds=[self.seed + 1000003, self.seed + 2000006],
                    sampling='fresh_uniform_subset_each_update_independent_of_primary')

    def choose(self, population, count, stream):
        if stream not in (0, 1) or count < 1 or population < count:
            raise ValueError('Invalid auxiliary sample request')
        indices = self.generators[stream].choice(population, size=count, replace=False)
        self.calls[stream] += 1
        self.samples[stream] += count
        return indices

    def state_dict(self):
        return dict(schema='libmoon.auxiliary_sampling.v1', config=self.config(),
                    states=[copy.deepcopy(g.bit_generator.state) for g in self.generators],
                    calls=self.calls.copy(), samples=self.samples.copy())

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('schema') != 'libmoon.auxiliary_sampling.v1'
                or state.get('config') != self.config()):
            raise ValueError('Auxiliary sampler checkpoint configuration mismatch')
        for key in ('calls', 'samples'):
            if (not isinstance(state.get(key), list) or len(state[key]) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in state[key])):
                raise ValueError('Invalid auxiliary sampling counters')
        if len(state['states']) != 2:
            raise ValueError('Expected two auxiliary generator states')
        for generator, saved in zip(self.generators, state['states']):
            generator.bit_generator.state = copy.deepcopy(saved)
        self.calls, self.samples = state['calls'].copy(), state['samples'].copy()
