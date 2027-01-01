# Gradient method evidence

This register covers the decision and training methods exposed by the
top-level gradient API. Algorithms in other modules retain their
[existing workflow evidence](CURRENT_SOFTWARE_EVIDENCE.md).

## How to read a status

- **Experimental** means an implementation can run.
- **Tested** adds functional and boundary cases.
- **Numerically Verified** requires an independent equation, analytic example or numerical oracle for the stated claim.
- **Reproduced** requires matching a specified paper experiment with the stated budget, seeds and agreement criterion.
- **Independently Reproduced** requires a linked independent team's evidence for that experiment.

No level implies that every trajectory matches a paper or that a method
outperforms another. The tests use minimization. Unless indicated below,
Adam uses the supplied step size (default 0.001), then box projection.
The step tolerance is off by default. Gradients are not normalized across
tasks by default. Numerical scaling of a subproblem is distinct from
changing the relative weights assigned to objectives.

## MGDA and MGDA-Adam · Numerically Verified for the raw direction

[Sener and Koltun, Eq. (3)](https://papers.nips.cc/paper_files/paper/2018/file/432aca3a1e345e339f35a30c8f65edce-Paper.pdf)
defines the simplex minimum-norm combination. The
[author implementation](https://github.com/isl-org/MultiObjectiveOptimization/tree/bf5bbb30371489a47f6440691d8934b70f7dfc3b)
clips endpoint solutions. LibMOON allows exact endpoints. For two
objectives the batch implementation projects the origin onto each segment.
For M > 2, it scales each Jacobian by a common maximum absolute entry,
forms double-precision Gram matrices on the original device and sends
only those matrices to CVXOPT. Feasibility must hold within 1e-10.
The checked primal-dual gap limit is max(1e-12, 1e-10 times the absolute dual value).
[Independent active-set tests](../tests/test_mgda_optimality.py) compare
directions. [Batched tests](../tests/test_jacobian_backends.py) check KKT
inequalities and degenerate inputs. At a smooth unconstrained point, a
zero minimum norm certifies first-order Pareto stationarity. Neither the
Adam step nor projection inherits the raw common descent guarantee.

The old synthetic `MGDAUBSolver` remains a compatibility subclass of
`MGDASolver`. Both use the full decision Jacobian. Use `MGDASolver` for
new code. To estimate weights on a representation choose `lm.backward`
with `method="MGDAUB"` and provide `representation`.

## MGDAUB and parameter MGDA · Tested for streamed training

[Eq. (6) and the upper-bound problem in Section 3.3](https://papers.nips.cc/paper_files/paper/2018/file/432aca3a1e345e339f35a30c8f65edce-Paper.pdf)
motivate the representation variant. The preceding author revision is a
reference for the underlying method. The streamed parameter implementation
is specific to LibMOON. [Explicit-gradient tests](../tests/test_backward_api.py)
exercise a non-isometric representation, weighted heads, accumulation and
unused parameters. A representation optimum need not be a parameter-space
optimum for a rank-deficient representation map. Compare like target sets.

## Line searches

- **MGDA-Armijo · Tested.** A LibMOON variant of Eq. (3) above. Start at
  step 1. Halve up to 40 times and require feasible straight-line trials
  satisfying Armijo with coefficient 1e-4 for every objective. A blocked
  face, vanishing slope or roundoff can stall a row. No constrained
  certificate is claimed. See the [quadratic case](../tests/test_minimize_api.py).
- **BoxMGDA · Numerically Verified for the bounded direction.** This
  library-specific two-objective extension solves the
  [bounded minimax model](../academic/finite.md#box-mgda) with dual-gap
  diagnostics. The native default stationarity tolerance is 1e-6.
  [Independent checks](../tests/test_box_mgda.py) cover boundaries.
  The default interior margin is 1e-5. It changes the feasible box and
  invalidates conclusions about optima on the original face.

## Scalarizations · Tested

[LibMOON, Appendix A, Eqs. (4), (5) and (7)](https://arxiv.org/pdf/2409.02969#page=11)
give LS, Tche and smooth Tche. The [functions](../libmoon/util/scalarization.py)
use a fixed zero reference and `mu=0.1` for STche. These entries are local
implementations, with no separate third-party source revision asserted.
A weighted sum can miss unsupported efficient points. At a Tche tie, a max
selects a subgradient. Smoothing changes the objective. The tests check
[fixed starts and weights](../tests/test_minimize_api.py) and the
[scalarization rules](../academic/scalarization.md).

## EPO · Numerically Verified for LP construction and feasibility

[Mahapatra and Rajan, LP (24)](https://proceedings.mlr.press/v119/mahapatra20a/mahapatra20a.pdf)
and the [author code](https://github.com/dbmptr/EPOSearch/tree/19f14dd61e1d137fe157d8abada68cba8ae04f83)
use importance weights. LibMOON accepts positive target rays and inverts
them. The imbalance tolerance is 1e-4. The LP expects strictly positive
objectives. Infeasibility is exposed. See [independent LP and Adam
checks](../tests/test_public_solve_acceptance.py), [numerical
policies](METHOD_CONFIGURATION.md) and [the RE37 failure](../tests/test_re37_epo_infeasibility.py).

## PMGDA · Numerically Verified for subproblems

[Algorithm 1 and Eqs. (11), (16) and (19)](https://arxiv.org/pdf/2402.09492)
specify prediction, correction and weight conversion. The
[LibMOON implementation](../libmoon/solver/gradient/methods/pmgda_solver.py)
is the reference for this variant. No separate upstream commit is asserted.
Prediction uses the tangent projection. Correction uses normalized gradients.
The default band is 0.01 and sigma is 0.95. The default directional
backtracking uses an inward fallback at active faces. The historical Adam
variant is still available in the lower-level solver.
[Direction checks](../tests/test_pmgda_directional_step.py) include an
Adam reversal. A feasible subproblem does not guarantee progress after
projection, and final satisfaction is reported per row.
