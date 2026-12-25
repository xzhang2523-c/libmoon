"""Train grouped CIFAR objectives with explicit data and epoch-boundary recovery."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--method',choices=['ls','tche','pmgda','mgda','epo'],required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--preference',type=float,nargs=2)
    parser.add_argument('--epochs',type=int,required=True,help='Total completed epochs, including restored epochs')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    if args.epochs<1 or args.threads<1:parser.error('epochs and threads must be positive')
    if (args.method=='mgda')!=(args.preference is None):
        parser.error('MGDA takes no preference; every other method requires --preference')
    import torch
    from libmoon.model.cifar100_grouped_moo import CIFAR100GroupedMOO
    from libmoon.model.cifar100_predictor import evaluate_cifar100,save_cifar100_bundle
    from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks
    torch.set_num_threads(args.threads)
    train=CIFAR100Tasks(args.data,'train');val=CIFAR100Tasks(args.data,'val')
    context=dict(train=train.identity,validation=val.identity,workflow='grouped-cifar-public.v1')
    trainer=CIFAR100GroupedMOO(args.method,args.seed,args.preference,device=args.device)
    if args.resume:trainer.load_checkpoint(args.resume,expected_context=context)
    if trainer.completed_epochs>=args.epochs:parser.error('Target epoch already completed')
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'epochs.jsonl').open('x') as log:
        while trainer.completed_epochs<args.epochs:
            row=trainer.train_epoch(train)
            trainer.save_checkpoint(args.output/f'epoch-{trainer.completed_epochs}.pt',context=context)
            log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
            print(json.dumps(row,allow_nan=False),flush=True)
    metrics=evaluate_cifar100(trainer.model,val)
    (args.output/'validation.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    save_cifar100_bundle(trainer.model,args.output/'bundle',data_metadata=train.metadata,
                         metadata=dict(method=args.method,seed=args.seed,preference=args.preference))


if __name__=='__main__':main()
