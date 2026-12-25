import pytest
from scripts.run_scaled_lp_evaluation import completed_attempt
from scripts.many_objective_worker import write, sha

JOB = dict(task='dtlz2-m3', method='epo', seed=310, learning_rate=.003, phase='development')


@pytest.mark.parametrize('status', ['completed', 'algorithm_error', 'timeout'])
def test_terminal_results_are_reused_including_failure(tmp_path, status):
    folder = tmp_path/'attempt-000'
    folder.mkdir()
    (folder/'evidence.txt').write_text('evidence')
    write(folder/'result.json', dict(JOB, status=status, lp_scaling=True,
        protocol_sha256='identity', artifacts={'evidence.txt':sha(folder/'evidence.txt')}))
    assert completed_attempt(tmp_path, 'identity', JOB)['status'] == status
    (folder/'evidence.txt').write_text('changed')
    with pytest.raises(ValueError, match='artifact'):
        completed_attempt(tmp_path, 'identity', JOB)


def test_incomplete_attempt_preserved(tmp_path):
    (tmp_path/'attempt-000').mkdir()
    assert completed_attempt(tmp_path, 'identity', JOB) is None
    assert (tmp_path/'attempt-000').exists()


@pytest.mark.parametrize('field,value', [('seed', 999), ('lp_scaling', False), ('protocol_sha256', 'other')])
def test_mixed_identity_rejected(tmp_path, field, value):
    folder = tmp_path/'attempt-000'
    folder.mkdir()
    row = dict(JOB, status='completed', lp_scaling=True, protocol_sha256='identity', artifacts={})
    row[field] = value
    write(folder/'result.json', row)
    with pytest.raises(ValueError):
        completed_attempt(tmp_path, 'identity', JOB)


def test_infrastructure_failure_requires_diagnosis(tmp_path):
    folder = tmp_path/'attempt-000'
    folder.mkdir()
    write(folder/'result.json', dict(JOB, status='invalid_output', lp_scaling=True,
        protocol_sha256='identity', artifacts={}))
    with pytest.raises(RuntimeError, match='diagnosis'):
        completed_attempt(tmp_path, 'identity', JOB)

def test_preparation_binds_new_implementation_hashes(tmp_path, monkeypatch):
    from scripts import run_scaled_lp_evaluation as runner
    workspace = tmp_path/'workspace'
    original = tmp_path/'original'
    original.mkdir()
    methods = []
    for name in ('epo','pmgda'):
        relative = f'libmoon/{name}.py'
        path = workspace/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# current implementation')
        methods.append(dict(id=name, implementation=relative, implementation_sha256='stale'))
    from tests.test_many_objective_summary import P
    import copy
    protocol=copy.deepcopy(P)
    protocol.update(methods=methods,reference_fronts={})
    write(original/'protocol.json',protocol)
    monkeypatch.setattr(runner, 'ROOT', workspace)
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *a, **k:'source-commit')
    output = tmp_path/'prepared'
    runner.prepare(output, original)
    protocol = runner.read(output/'protocol.json')
    for m in protocol['methods']:
        assert m['implementation_sha256'] == sha(output/'source'/m['implementation'])
    runner.verify(output)
