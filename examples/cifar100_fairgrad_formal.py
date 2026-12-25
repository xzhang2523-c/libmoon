"""Independent FairGrad training, CPU validation replay, and final model roster."""
import argparse
import json
from pathlib import Path

import torch

from libmoon.model.cifar100_fairgrad_runner import (
    fixed_fairgrad_roster,
    run_fairgrad,
    verify_final_cpu_reload,
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    train=sub.add_parser('train')
    train.add_argument('--config',type=Path,required=True)
    train.add_argument('--pairing',type=Path)
    train.add_argument('--data-root',type=Path,required=True)
    train.add_argument('--output',type=Path,required=True)
    train.add_argument('--device',default='cuda:0')
    train.add_argument('--resume',action='store_true')
    reload=sub.add_parser('verify-cpu')
    reload.add_argument('--run',type=Path,required=True)
    reload.add_argument('--data-root',type=Path,required=True)
    roster=sub.add_parser('final-roster')
    roster.add_argument('--runs',nargs=3,type=Path,required=True)
    roster.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.action=='train':
        config=json.loads(args.config.read_text(encoding='utf-8'))
        result=run_fairgrad(config,args.data_root,args.output,pairing_manifest=args.pairing,
                            device=args.device,resume=args.resume)
    elif args.action=='verify-cpu':
        result=verify_final_cpu_reload(args.run,args.data_root)
    else:
        result=fixed_fairgrad_roster(args.runs,args.output)
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':main()
