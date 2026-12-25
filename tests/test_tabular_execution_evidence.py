import json

import pytest

from scripts.prepare_formal_evaluation import digest
from scripts.prepare_tabular_evaluation import execution_evidence
from scripts.run_tabular_development import sha


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def fixture(root):
    protocol = {'jobs': [{'job_id': 'job'}]}
    result = root/'runs/job/result.json'
    write(result, {'status': 'completed'})
    folder = root/'execution-amendments/one'
    folder.mkdir(parents=True)
    source = folder/'run_tabular_development_shared_gpu.py'
    source.write_text('archived extension', encoding='utf-8')
    write(folder/'amendment.json', dict(base_protocol_digest=digest(protocol),
          extension_sha256=sha(source), existing_terminal_sha256={'job': sha(result)}))
    write(root/'EXECUTION_POLICY.json', dict(policy='shared_gpu_quality_only',
          isolated_speed_evidence=False, amendment='execution-amendments/one', extension_sha256=sha(source)))
    (root/'gpu-observations.jsonl').write_text('{"execution_policy":"shared_gpu_quality_only"}\n', encoding='utf-8')
    return protocol


def test_execution_amendment_and_observations_bound_to_evidence(tmp_path):
    protocol = fixture(tmp_path)
    policy, evidence = execution_evidence(tmp_path, protocol)
    assert policy['amendments'] == 1 and not policy['isolated_speed_evidence']
    assert len(evidence) == 4 and 'gpu-observations.jsonl' in evidence


@pytest.mark.parametrize('damage', ['missing_policy', 'source', 'result', 'foreign_protocol', 'escape', 'speed'])
def test_execution_identity_damage_rejected(tmp_path, damage):
    protocol = fixture(tmp_path)
    policy_path = tmp_path/'EXECUTION_POLICY.json'
    if damage == 'missing_policy':
        policy_path.unlink()
    elif damage == 'source':
        (tmp_path/'execution-amendments/one/run_tabular_development_shared_gpu.py').write_text('changed')
    elif damage == 'result':
        write(tmp_path/'runs/job/result.json', {'status': 'changed'})
    elif damage == 'foreign_protocol':
        protocol['changed'] = True
    else:
        policy = json.loads(policy_path.read_text())
        policy.update({'amendment': '../escape'} if damage == 'escape' else {'isolated_speed_evidence': True})
        write(policy_path, policy)
    with pytest.raises(ValueError):
        execution_evidence(tmp_path, protocol)
