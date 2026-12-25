"""Classify worker failures before admitting another task on the same resource."""


_SHARED_CUDA = (
    'unspecified launch failure', 'illegal memory access', 'device-side assert',
    'driver shutting down', 'cuda initialization', 'initialization error',
    'cuda error: unknown error', 'cuda error: device is lost',
    'cuda error: the launch timed out', 'cuda-capable device(s) is/are busy or unavailable',
)


def failure_scope(message, exit_code=None):
    """Return an admission decision, not an unverified diagnosis of root cause.

    CUDA execution failures poison the worker context and can reflect a shared
    device fault. Stop admission and diagnose before a new independent task.
    This does not claim hardware damage or distinguish driver from kernel bugs.
    """
    text=str(message or '').lower()
    if any(token in text for token in _SHARED_CUDA):
        return 'shared_runtime'
    if ('out of memory' in text and ('cuda' in text or 'cudnn' in text)):
        return 'shared_resource'
    if exit_code is not None and (int(exit_code) & 0xffffffff) in (0xc0000005,0xc0000142,0xc0000409):
        return 'shared_runtime'
    if any(token in text for token in ('no space left','disk full','not enough space','paired stream mismatch',
                                       'dataset identity','live owner exists','checkpoint schema/config mismatch')):
        return 'shared_input_or_storage'
    if any(token in text for token in ('epo lp failed','epo lp solver failed','nonfinite grouped',
                                       'mgda qp','no finite same-batch')):
        return 'method'
    return 'unknown'


def blocks_admission(message,exit_code=None):
    return failure_scope(message,exit_code)!='method'


def reconcile_epoch_receipts(entries, completed_epochs, checkpoint_receipt=None):
    """Reconcile one committed checkpoint ahead of its append-only epoch log.

    Entries after the committed boundary must be retained externally as an
    interrupted tail. Missing older epochs cannot be invented from counters.
    Initial checkpoints need no epoch receipt.
    """
    if isinstance(completed_epochs,bool) or not isinstance(completed_epochs,int) or completed_epochs<0:
        raise ValueError('Invalid completed epoch count')
    kept=[row for row in entries if row['epoch']<=completed_epochs]
    if len(kept)==completed_epochs-1 and checkpoint_receipt is not None:
        if checkpoint_receipt['epoch']!=completed_epochs:raise ValueError('Checkpoint receipt mismatch')
        kept.append(checkpoint_receipt)
    if [row['epoch'] for row in kept]!=list(range(1,completed_epochs+1)):
        raise ValueError('Cannot reconcile checkpoint/log prefix')
    return kept
