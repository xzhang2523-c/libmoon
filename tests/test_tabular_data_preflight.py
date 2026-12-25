from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scripts.prepare_tabular_data import inspect_splits


def fixture():
    return {s:SimpleNamespace(split=s,x=torch.zeros(2,2),y=torch.tensor([0,1]),s=torch.tensor([0,1]),
                              row_indices=np.arange(2)+2*i,feature_names=['numeric__a','numeric__b'],raw_feature_names=['a','b'])
            for i,s in enumerate(['train','val','test'])}


def test_complete_partition_reports_missing_group_conditions_explicitly():
    report=inspect_splits(fixture(),6)
    assert report['disjoint_complete_row_partition'] and report['feature_count']==2
    assert not report['splits']['val']['all_conditional_denominators_positive']
    assert report['splits']['val']['label_group_support']['y1_g0']==0


def test_overlapping_splits_are_rejected():
    splits=fixture();splits['test'].row_indices=np.array([0,5])
    with pytest.raises(ValueError,match='overlap'):inspect_splits(splits,6)


def test_reordered_feature_definitions_are_rejected_even_if_dimensions_match():
    splits=fixture();splits['val'].feature_names.reverse()
    with pytest.raises(ValueError,match='definitions'):inspect_splits(splits,6)


def test_id_in_baseline_rejected():
    splits=fixture();splits['train'].raw_feature_names.append('ID')
    with pytest.raises(ValueError,match='includes ID'):inspect_splits(splits,6,exclude_id=True)
