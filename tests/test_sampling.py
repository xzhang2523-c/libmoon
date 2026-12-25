import numpy as np
import pytest

from libmoon.solver.mobo.utils.lhs import lhs


@pytest.mark.parametrize("criterion", [None, "center", "maximin", "centermaximin", "correlation"])
def test_latin_hypercube_stratifies_every_dimension(criterion):
    sample = lhs(3, samples=8, criterion=criterion)
    assert sample.shape == (8, 3)
    assert ((sample >= 0) & (sample <= 1)).all()
    for column in sample.T:
        np.testing.assert_array_equal(np.sort((column * 8).astype(int)), np.arange(8))


def test_latin_hypercube_rejects_unknown_criterion():
    with pytest.raises(ValueError, match="criterion"):
        lhs(2, criterion="invalid")
