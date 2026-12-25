# Engineering application comparison contracts

Finite-set MOO, conditional PSL, MOBO and value-only search consume different
feedback and produce different kinds of sets. Report the execution revision,
problem, precision, budget, reference and output contract with each result.
Do not transfer a value-only HV into a gradient-update or conditional-model
cell merely because the problem name matches.

## Initialization across execution profiles

The RE21 engineering PSL application has exact initial-parameter pairing
within its LS/Tche/HV1 execution group and within its EPO/PMGDA group. The
three existing LS and EPO initial states have the same keys, shapes and
float32 dtypes across the two groups, but their values are not bitwise equal:
the maximum absolute difference is 5.960464477539063e-8 for each seed0/1/2.
They must be described as numerical initializations across execution profiles,
not as proof of identical parameters for every method. The existing HV2-to-HV1
RE21 pairing witness does not extend that exact claim to the other group or
to RE37. Saved endpoint results remain descriptive observations; neither
matching seeds nor small initial differences establish a pure algorithmic
causal comparison across profiles.

## Reverse-mode cost units

The finite-set application metadata `gradient_passes_per_update` in the
3d90222/0984777 execution was a target-count field for non-aggregation methods,
not the actual number of reverse-mode calls. Keep the original records and
use the following source-derived counts per successful native update. N is
the number of decision points and M the number of objectives.

| Route | Objective reverse-mode calls | Additional loss-space differentiation |
|---|---:|---|
| Agg-* | 1 | None in the Jacobian path |
| EPO, MGDA-UB | N times M | Solver arithmetic is separate |
| PMGDA | N times M | N PBI-constraint derivatives |
| PMTL, HVGrad, Random | N times M plus 1 | Core arithmetic is separate |
| MOO-SVGD | N times M | One kernel derivative |

`get_moo_Jacobian_batch` explicitly extracts every point/objective diagonal
block. PMTL/HVGrad/Random additionally differentiate the weighted objective
loss. Thus RE21 (N=19,M=2) uses 38 or 39 objective reverse calls for those
non-aggregation routes; RE37 (N=28,M=3) uses 84 or 85. These counts are not
FLOPs, oracle vectors, internal QP/LP iterations or wall time. Keep successful
retained updates, recovery controls, failed/discarded work, objective vectors
and measured time separate. The original field alone cannot rank total cost.

## PMTL precision revision

The historical panel used FP64 decisions and objective evaluation. Its PMTL
route created intermediate tensors with `torch.Tensor(np_array)` under the
FP32 default before the MGDA core converted them to double, and returned
FP32 coefficients. Calling that entire path FP64 would conceal rounding.
Historical endpoints keep that mixed-precision identity.

The current implementation uses `torch.as_tensor` for NumPy QP vectors and
returns coefficients in the input Jacobian's dtype/device. The MGDA backend
retains its own double-precision policy. This is a numerical implementation
revision, not evidence that the old panel ran with the new arithmetic; no
historical endpoints or thresholds are replaced.
