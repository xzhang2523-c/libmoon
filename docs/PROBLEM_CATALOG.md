# Problem catalog and validation scope

This catalog describes the current checkout's public `get_problem` factory.
It separates callable definitions, numerical checks and completed optimization
experiments. A family name does not imply every member is implemented.

## Public synthetic problem names

Names are case-sensitive. The factory signature is
`get_problem(problem_name, n_var=10)`; it does not accept `n_obj`.

| Exact names | Decision variables through the factory | Objectives through the factory | Current evidence |
| --- | --- | --- | --- |
| `ZDT1`, `ZDT2`, `ZDT3`, `ZDT4`, `ZDT6` | `n_var` argument | 2 | NumPy/Torch agreement and independent pymoo definition checks; formal final comparisons cover ZDT1/2 |
| `DTLZ1`, `DTLZ2`, `DTLZ3`, `DTLZ4` | `n_var` argument | 3 by default | NumPy/Torch agreement and independent pymoo definition checks; the formal DTLZ2 comparison explicitly uses 2 objectives instead |
| `VLMOP1`, `VLMOP2` | `n_var` argument | 2 | Numerical checks; separate VLMOP1 studies; formal final comparison includes VLMOP2 with 2 variables |
| `MAF1` | `n_var` argument | 3 by default | NumPy/Torch agreement and finite gradient checks; not in the formal 240-run comparison |
| `RE21`, `RE22`, `RE23`, `RE24`, `RE25` | Fixed: 4, 3, 4, 2, 3 respectively | 2 | Selected-point finite evaluation and NumPy/Torch agreement; selected members also have finite-difference gradient checks |
| `RE31`, `RE37` | Fixed: 3, 4 respectively | 3 | Selected-point numerical checks; no formal final comparison here |
| `RE41`, `RE42` | Fixed: 7, 6 respectively | 4 | Selected-point numerical/gradient checks; no formal final comparison here |
| `MOKL`, `regression`, `moogaussian` | Factory-specific defaults | Inspect the returned object | Additional factory entries; not included in this catalog's numerical certification or the formal final comparison |

The fixed-dimension RE constructors ignore the factory's `n_var` argument.
The table's dimensions were checked by constructing the 21 listed ZDT/DTLZ/
VLMOP/MAF/RE entries on CPU. Constructor success is not evidence of objective
correctness; the numerical evidence is in [problem tests](../tests/test_problems.py)
and [formal problem checks](../tests/test_formal_problems.py).

`WFG1`, `UF1`, `ZDT5`, `DTLZ5`–`DTLZ7`, and `MAF2` are not registered names
in this factory. Historical modules and old family-level documentation do not
establish a supported public entry point. See the [factory source](../libmoon/util/problems.py)
for the complete current list and its explicit unknown-name error.

## Construct the problem you intend to compare

```python
from libmoon.util import get_problem
from libmoon.problem.synthetic.dtlz import DTLZ2

zdt = get_problem("ZDT1", n_var=30)
print(zdt.n_var, zdt.n_obj)  # 30, 2

default_dtlz = get_problem("DTLZ2", n_var=10)
print(default_dtlz.n_var, default_dtlz.n_obj)  # 10, 3

two_objective_dtlz = DTLZ2(n_var=10, n_obj=2)
print(two_objective_dtlz.n_var, two_objective_dtlz.n_obj)  # 10, 2
```

Direct construction allows the explicit DTLZ2 objective count shown here.
For an executable three-/five-objective solve, saved result and independent
CPU verification, see the [many-objective workflow](MANY_OBJECTIVE_WORKFLOW.md).
This does not establish that every solver supports every objective count.
Match the solver's preference shape, objective-domain requirements and reference
point to the chosen problem; see the [support matrix](SUPPORTED_USER_WORKFLOWS.md).

## Completed formal comparison

| Task | Decision variables | Objectives | Completed method/seed coverage |
| --- | ---: | ---: | --- |
| ZDT1 | 30 | 2 | 6 methods × 10 final seeds |
| ZDT2 | 30 | 2 | 6 methods × 10 final seeds |
| VLMOP2 | 2 | 2 | 6 methods × 10 final seeds |
| DTLZ2 | 10 | 2 | 6 methods × 10 final seeds |

The methods are LS, Tche, MGDA, EPO, PMGDA and NSGA-II. The
240-run result overview（历史材料未随本快照提供） records their
quality and scope. All four tasks are bi-objective. These results therefore do
not establish many-objective scaling, broad engineering-problem performance,
or support for general constraints. The earlier ZDT3 and VLMOP1 studies have
their own source snapshots and protocols; do not pool them into this table.

## Where additional evaluation would add coverage

These are coverage gaps identified from the current code and experiments,
not a new approved experiment grid:

- More than two objectives: selected DTLZ classes provide an implementation
  starting point, but solver contracts, reference sets and metrics must be
  checked for the chosen objective count before running a comparison.
- More ZDT cases: ZDT3/4/6 definitions are available, but are outside the
  completed formal final grid. They require their own declared budget and
  method-domain eligibility rather than being appended after inspecting scores.
- Engineering problems: selected RE definitions exist, but finite values and
  local gradient checks are not complete domain/constraint validation.
- Additional families: WFG/UF would require an explicit implementation or
  adapter, correctness checks and public documentation before being advertised.

The current Adult/Credit evaluation continues under its frozen protocol.
Extending this catalog does not add new jobs to that running experiment.
