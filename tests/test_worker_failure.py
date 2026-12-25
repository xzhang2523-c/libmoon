import pytest
from libmoon.util.worker_failure import failure_scope,blocks_admission,reconcile_epoch_receipts


@pytest.mark.parametrize('message',[
    'RuntimeError: CUDA error: unspecified launch failure',
    'CUDA error: an illegal memory access was encountered',
    'CUDA error: device-side assert triggered',
    'CUDA error: initialization error',
    'CUDA out of memory',
    'No space left on device',
    'Paired stream mismatch: batch_order_sha256',
    'unknown worker crash',
])
def test_shared_or_unknown_failure_stops_new_admission(message):
    assert blocks_admission(message,1)


@pytest.mark.parametrize('message',[
    'EPO LP failed with status infeasible; no fallback algorithm was used',
    'MGDA QP failed: unknown',
    'Nonfinite grouped model',
])
def test_independent_method_failure_leaves_other_rows_eligible(message):
    assert failure_scope(message,1)=='method'
    assert not blocks_admission(message,1)


def test_cuda_failure_takes_precedence_over_trace_source_text():
    assert blocks_admission("raise FloatingPointError('Nonfinite grouped model')\nCUDA error: unspecified launch failure",1)


@pytest.mark.parametrize('code',[0xc0000005,-1073741819,0xc0000142])
def test_native_process_crash_cannot_admit_more_workers(code):
    assert blocks_admission('',code)


def test_initial_checkpoint_and_interrupted_tail():
    assert reconcile_epoch_receipts([],0)==[]
    entries=[dict(epoch=1),dict(epoch=2),dict(epoch=3)]
    assert reconcile_epoch_receipts(entries,2)==entries[:2]
    assert len(entries)==3


def test_checkpoint_committed_before_log_append():
    assert reconcile_epoch_receipts([dict(epoch=1)],2,dict(epoch=2))==[dict(epoch=1),dict(epoch=2)]
    with pytest.raises(ValueError):reconcile_epoch_receipts([],3,dict(epoch=3))
    with pytest.raises(ValueError):reconcile_epoch_receipts([dict(epoch=1)],2,dict(epoch=3))
    with pytest.raises(ValueError):reconcile_epoch_receipts([dict(epoch=1),dict(epoch=1)],2)
