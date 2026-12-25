"""Metrics for one training seed's raw maximization policy-return vectors."""
import numpy as np

from libmoon.metrics import compute_hv


def policy_set_metrics(vectors,*,reference):
    values=np.asarray(vectors,dtype=np.float64);reference=np.asarray(reference,dtype=np.float64)
    if values.ndim!=2 or values.shape[1] not in (2,3) or not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite nonempty N x 2/3 return matrix required')
    if reference.shape!=(values.shape[1],) or not np.isfinite(reference).all():raise ValueError('Reference dimension mismatch')
    unique=np.unique(values,axis=0)
    nondominated=np.array([not np.any(np.all(unique>=row,axis=1)&np.any(unique>row,axis=1)) for row in unique])
    front=unique[nondominated]
    # PG-MORL utils.py sums squared adjacent gaps sorted independently per axis.
    sparsity=(float(np.square(np.diff(np.sort(front,axis=0),axis=0)).sum()/(len(front)-1))
              if len(front)>=2 else None)
    hv=compute_hv(-front,ref_point=-reference)
    return dict(policies=len(values),unique_vectors=len(unique),nondominated_count=len(front),
        nondominated_vectors=front.tolist(),hypervolume=hv,reference=reference.tolist(),
        hypervolume_direction='maximize_returns_via_negating_points_and_reference',
        strict_reference_region_points=int(np.all(front>reference,axis=1).sum()),
        sparsity=sparsity,sparsity_formula='sum_over_objectives_and_adjacent_sorted_gaps_squared_divided_by_n_minus_1',
        fewer_than_two_front_points='sparsity_null',duplicates='exact_float64_rows_no_rounding',
        objective_min=values.min(0).tolist(),objective_max=values.max(0).tolist(),
        empirical_nondominated_fraction=len(front)/len(values),true_front_coverage=None,igd=None)
