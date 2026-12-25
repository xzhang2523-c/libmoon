"""Explicit formal queue and fixed-final official-test evaluation commands.

Candidate plans remain disabled. Training never reads official test; test is a
separate command after all final model identities have been fixed.
"""
import argparse
import json
from pathlib import Path

from libmoon.model.cifar100_runner import execute_cifar100_queue, evaluate_final_roster, _read
from libmoon.problem.mtl.loaders.cifar100_test import prepare_cifar100_test


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    train=sub.add_parser('train');train.add_argument('--plan',type=Path,required=True)
    train.add_argument('--output',type=Path,required=True);train.add_argument('--resume',action='store_true')
    test=sub.add_parser('test');test.add_argument('--roster',type=Path,required=True)
    test.add_argument('--training-root',type=Path,required=True);test.add_argument('--archive',type=Path,required=True)
    test.add_argument('--test-root',type=Path,required=True);test.add_argument('--output',type=Path,required=True)
    test.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.action=='train':
        print(execute_cifar100_queue(args.plan,args.output,resume=args.resume));return
    # Validate the full roster before opening even the archived test payload.
    models=_read(args.roster)['models']
    expected={(m,s) for m in ('ls','mgda','pcgrad','famo') for s in (10,11,12)}
    if len(models)!=12 or {(r['method'],r['seed']) for r in models}!=expected or any(r['epochs']!=100 or not r['formal_training'] for r in models):
        parser.error('test requires all twelve fixed final models')
    from libmoon.problem.mtl.loaders.cifar100_loader import file_digest
    for row in models:
        if file_digest(Path(row['bundle'])/'weights.pt')!=row['weights_sha256'] or file_digest(Path(row['bundle'])/'metadata.json')!=row['metadata_sha256']:
            raise ValueError('Fixed final model changed')
    training_sha=file_digest(args.training_root/'tasks.json')
    if any(r['training_metadata_sha256']!=training_sha for r in models):raise ValueError('Final roster training data mismatch')
    if not args.test_root.exists():prepare_cifar100_test(args.training_root,args.test_root,archive=args.archive)
    result=evaluate_final_roster(args.roster,args.test_root,args.output,
        training_metadata_sha256=training_sha,resume=args.resume)
    print(json.dumps(result['method_statistics'],indent=2))


if __name__=='__main__': main()
