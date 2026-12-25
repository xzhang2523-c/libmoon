libmoon.metrics
===============

Import public evaluation functions from ``libmoon.metrics``.
The following example uses two minimization objectives and two assigned
positive rays. Each rectangle has area 0.16 and the overlap is 0.04,
so their union has area 0.28.

.. code-block:: python

   import numpy as np
   from libmoon.metrics import compute_hv, preference_ray_report

   points = np.array([[0.2, 0.8], [0.8, 0.2]])
   rays = np.array([[0.2, 0.8], [0.8, 0.2]])
   hv = compute_hv(points, ref_point=[1.0, 1.0])
   np.testing.assert_allclose(hv, 0.28)
   report = preference_ray_report(points, rays)
   print(report["summary"]["mean_angle_degrees"])

Coverage and distribution
-------------------------

``compute_hv(sols, problem_name=None, ref_point=None)``
   Supply a fixed reference point with one finite coordinate per objective
   or a problem name with a suitable default. A point outside the reference
   box contributes no volume. Larger is better under the same protocol.

``compute_indicators(objs, prefs, problem_name="ZDT1", ref_point=None)``
   Supply at least two rows, each paired with its original preference.
   The result includes hypervolume, minimum distance, smooth minimum
   distance, spacing, sparsity, span, inner product, cross angle and
   penalty-based boundary intersection. The summary multiplies spacing
   and sparsity by 100. Identical points can have zero spacing even when
   coverage is poor.

Preference and fairness diagnostics
-----------------------------------

``preference_ray_report(objectives, preferences, *, epo_tol=1e-4, pmgda_tol=0.01)``
   Supply nonnegative, nonzero objective rows and strictly positive target
   rays with matching shapes. The function preserves row assignment and
   returns angular and perpendicular errors. Close alignment alone gives
   no guarantee of Pareto optimality.

``binary_fairness_report(logits, labels, sensitive, *, threshold=0.5)``
   Supply one-dimensional logits, binary labels and binary groups.
   Choose a threshold strictly between zero and one. Rates with a zero
   denominator remain undefined. Distinguish these hard classification
   rates from the relaxed objectives used in training.

`Metric definitions <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/metrics/metrics.py>`__ ·
`Ray diagnostics <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/metrics/preference.py>`__ ·
`Fairness report <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/metrics/fairness.py>`__
