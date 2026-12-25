# External engineering value problems

`REValueProblem` accepts a caller-supplied Python implementation of the RE
engineering suite. The supported unconstrained cases are RE21 (four-bar truss,
four variables and two objectives), RE34 (vehicle crashworthiness response
surfaces, five variables and three objectives), and RE37 (four variables and
three engineering response surfaces). All objectives are minimized. The adapter
does not add a constraint penalty or redistribute the external formulas.

```python
import numpy as np
from libmoon.problem.engineering.re_suite import REValueProblem

problem = REValueProblem('/path/to/reproblem.py', 'RE34')
physical_x = np.mean(problem.bounds, axis=0, keepdims=True)
raw_objectives = problem.evaluate(physical_x)
```

Inputs are finite `N × n_var` arrays in the original physical bounds. Outputs
are raw `N × n_obj` values, with no automatic objective rescaling. Invalid
dimensions, nonfinite values and coordinates outside the bounds are rejected.
The adapter copies each input row before calling the external implementation.
Its identity includes the external source content, so a changed problem file
cannot silently stand in for a previously bound oracle.

For MOBO, pass `problem.evaluate`, `problem.bounds` and `problem.n_obj` to
`libmoon.solver.mobo.unified_workflow.run_mobo`. Supply a fixed physical
reference point and a shared **unit-cube** initial design. The common workflow
maps that design to physical coordinates. Reused initial observations still
count against each method's total vector-query budget. See
[the common MOBO workflow](INHERITED_PSL_MOBO_WORKFLOWS.md) for query accounting
and explicit checkpoint continuation.

These are analytic engineering benchmarks, not new physical-device experiments.
The external implementation is the
[Tanabe–Ishibuchi RE problem suite](https://github.com/ryojitanabe/reproblems).
An available adapter establishes software support; numerical performance must
come from separately identified experiment records.
