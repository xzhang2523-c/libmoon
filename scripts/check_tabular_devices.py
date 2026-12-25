"""Short real-CUDA correctness checks; synthetic fixtures, no performance claim."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from libmoon.metrics.prediction import compare_logits
from scripts.audit_tabular_trial import audit_trial
from scripts.audit_tabular_trajectory import exact_state
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint
from scripts.tabular_training import parameter_digest, train_epoch
from scripts.tabular_trial import run_trial
from scripts.tabular_validation import evaluate_validation
from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss, DEOHyperbolicTangentRelaxation


ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def check(output):
    if not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA hardware and runtime required; no skip/fallback')
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = json.loads((ROOT/'docs/evaluation_protocol.json').read_text())['tabular']
    reports = []
    for dimension in (87, 88):
        rng = torch.Generator().manual_seed(dimension)
        train = SimpleNamespace(split='train', x=torch.randn(16, dimension, generator=rng),
                                y=torch.tensor([0, 1]*8), s=torch.tensor([0, 0, 1, 1]*4),
                                row_indices=np.arange(16), feature_names=[f'f{i}' for i in range(dimension)])
        val = copy.copy(train); val.split='val'; val.row_indices=np.arange(16)+100
        val.x = torch.randn(16, dimension, generator=rng)
        for scheme in ('preference_conditioned', 'independent_fixed_preference_bank'):
            for origin, target in [('cpu', 'cuda'), ('cuda', 'cpu')]:
                name=f'dim{dimension}-{scheme}-{origin}'
                config=dict(base, device=origin, batch_size=7, max_development_epochs=2)
                identity=dict(dataset='synthetic_tabular_fixture', scheme=scheme, seed=73,
                              learning_rate=.001, phase='calibration', protocol_digest='tabular-device-correctness-v1')
                folder=output/name
                result=run_trial(train, val, dataset_name=identity['dataset'], scheme=scheme, seed=73,
                                 learning_rate=.001, config=config, folder=folder, phase='calibration',
                                 protocol_digest=identity['protocol_digest'])
                if result['status'] != 'completed':
                    raise RuntimeError(f'Trial failed: {name}')
                audited=audit_trial(folder, train=train, validation=val, expected_identity=identity,
                                    expected_config=config, device=origin, replay_completed_training=True)
                prefs=[[p,1-p] for p in config['preference_first_coordinates']]
                expected=dict(seed=73, epoch_completed=2, batch_size=7, scheme=scheme,
                              preferences=prefs, learning_rate=.001)
                kwargs=dict(expected_protocol_digest=identity['protocol_digest'],
                            expected_data_identity={'train':dataset_identity(train),'val':dataset_identity(val)},
                            expected_training=expected)
                checkpoint=folder/'epoch-002/checkpoint'
                original, original_opts, _=restore_checkpoint(checkpoint, device=origin, **kwargs)
                moved, moved_opts, _=restore_checkpoint(checkpoint, device=target, **kwargs)
                for a,b,oa,ob in zip(original,moved,original_opts,moved_opts):
                    if parameter_digest(a)!=parameter_digest(b):
                        raise ValueError('Cross-device weight transfer changed values')
                    exact_state(oa.state_dict(),ob.state_dict(),'cross_device_Adam')
                source=evaluate_validation(original,val,prefs,batch_size=7)['logits']
                destination=evaluate_validation(moved,val,prefs,batch_size=7)['logits']
                error=float(np.max(np.abs(source.astype(float)-destination.astype(float))))
                numeric=compare_logits(destination,source)
                close=numeric['passed']
                class_changes=int(np.count_nonzero((source>=0)!=(destination>=0)))
                comparison=dict(source_device=origin,target_device=target,max_absolute_logit_error=error,
                                logits_within_tolerance=close,tolerance=dict(rtol=numeric['rtol'],atol=numeric['atol'],policy=numeric['policy']),
                                threshold_class_changes=class_changes,parameter_and_Adam_transfer='exact')
                write(output/f'{name}-comparison.json',comparison)
                if not close:raise ValueError(f'Cross-device logits exceed predeclared tolerance: {name}')
                continuation_updates=0
                for i,(model,opt) in enumerate(zip(moved,moved_opts)):
                    trace=train_epoch(model,opt,train,[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()],
                                      seed=73,epoch=2,batch_size=7,
                                      fixed_preference=prefs[i] if scheme=='independent_fixed_preference_bank' else None)
                    continuation_updates+=trace['optimizer_updates']
                    if not all(torch.isfinite(p).all() for p in model.parameters()):
                        raise ValueError('Nonfinite cross-device continuation')
                report=dict(name=name,input_dimension=dimension,fixture=True,source_audit=audited,
                            cross_device=comparison,target_continuation_updates=continuation_updates,
                            cross_device_continuation_equivalence_claimed=False)
                write(output/f'{name}-audit.json',report); reports.append(report)
                print(f'{len(reports)}/8 {name}: exact source replay; transfer max error={error:.3g}, class changes={class_changes}',flush=True)
    summary=dict(status='passed',cases=len(reports),torch_version=torch.__version__,cuda_version=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(),dtype='float32',deterministic=True,tf32=False,
                 timing_measured=False,real_data_training=False,case_reports=[r['name']+'-audit.json' for r in reports],
                 max_cross_device_logit_error=max(r['cross_device']['max_absolute_logit_error'] for r in reports),
                 total_threshold_class_changes=sum(r['cross_device']['threshold_class_changes'] for r in reports))
    write(output/'summary.json',summary)
    manifest={p.relative_to(output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in output.rglob('*') if p.is_file()}
    write(output/'manifest-sha256.json',manifest)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    print(json.dumps(check(parser.parse_args().output),indent=2))
