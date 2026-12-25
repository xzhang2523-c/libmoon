"""Value-only adapter for a user-supplied RE-suite Python implementation.

No engineering formulas or external source files are redistributed here.
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np


class REValueProblem:
    """RE21/RE34/RE35/RE37 raw minimization values in physical coordinates.

    ``source`` is the caller's RE-suite Python file. RE34 is the five-variable,
    three-response vehicle crashworthiness benchmark; no constraint-penalty
    objective or local copy of the external formulas is added by this adapter.
    RE35 retains its rounded third decision variable and the supplied author's
    third objective aggregating eleven original constraint violations. These
    are objective values, not an additional constrained-solver interface.
    """
    def __init__(self, source, name):
        if name not in ('RE21','RE34','RE35','RE37'): raise ValueError('Supported engineering cases: RE21, RE34, RE35, RE37')
        source = Path(source)
        self.source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        spec = importlib.util.spec_from_file_location('libmoon_external_re_'+self.source_sha256[:12],source)
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.problem = getattr(module,name)()
        original = 11 if name == 'RE35' else 0
        if self.problem.n_constraints or self.problem.n_original_constraints != original:
            if name != 'RE35':
                raise ValueError('This adapter expects bound-only RE21/RE34/RE37 definitions')
            raise ValueError('Unexpected original constraint/objective contract')
        if name == 'RE35' and (self.problem.n_variables != 7 or self.problem.n_objectives != 3):
            raise ValueError('RE35 requires seven variables and three supplied objectives')
        self.name=name;self.n_var=int(self.problem.n_variables);self.n_obj=int(self.problem.n_objectives)
        self.bounds=np.stack([self.problem.lbound,self.problem.ubound]).astype(np.float64)
        self.identity=f'external_re_suite.{name}.{self.source_sha256}'
        self.original_constraints = original
        self.rounded_variables = (2,) if name == 'RE35' else ()
        self.constraint_contract = ('author_third_objective_sum_of_11_violations'
                                    if name == 'RE35' else 'bound_only')

    def evaluate(self, x):
        values=np.asarray(x,dtype=np.float64)
        if values.ndim!=2 or values.shape[1]!=self.n_var or not np.isfinite(values).all():
            raise ValueError('Expected finite N x D physical coordinates')
        if (values<self.bounds[0]).any() or (values>self.bounds[1]).any():
            raise ValueError('Engineering input outside the declared physical bounds')
        output=np.asarray([self.problem.evaluate(point.copy()) for point in values],dtype=np.float64)
        if output.shape!=(len(values),self.n_obj) or not np.isfinite(output).all():
            raise ValueError('Engineering implementation returned invalid objective vectors')
        return output
