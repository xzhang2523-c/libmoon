"""CIFAR coarse20: prepare, train, resume, and predict by task ID.

No official test payload is read. Explicit epochs bound work; there is no wall
time limit, automatic retry, checkpoint selection or external publication.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.mtl.loaders.cifar100_loader import prepare_cifar100,CIFAR100Tasks
from libmoon.model.cifar100_training import CIFAR100Trainer,tensor_digest
from libmoon.model.cifar100_predictor import evaluate_cifar100,save_cifar100_bundle,CIFAR100Predictor


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path)
    ap.add_argument('--prepare',action='store_true');ap.add_argument('--download',action='store_true')
    ap.add_argument('--archive',type=Path);ap.add_argument('--output',type=Path)
    ap.add_argument('--method',choices=['ls','mgda','pcgrad','famo','fairgrad'],default='ls')
    ap.add_argument('--seed',type=int,default=20);ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--device',default='cpu');ap.add_argument('--resume',type=Path)
    ap.add_argument('--predict-bundle',type=Path);ap.add_argument('--predict-input',type=Path)
    args=ap.parse_args();torch.set_num_threads(1)
    if args.prepare:
        if args.data_root is None:ap.error('preparation needs data-root')
        print(json.dumps(prepare_cifar100(args.data_root,archive=args.archive,download=args.download),indent=2));return
    if args.predict_bundle:
        if args.predict_input is None or args.output is None:ap.error('prediction needs input NPZ and output NPZ')
        with np.load(args.predict_input,allow_pickle=False) as z:
            result=CIFAR100Predictor.load(args.predict_bundle,device=args.device).predict(z['images'],z['task_ids'])
        if args.output.exists():raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.output,**result);return
    if args.data_root is None or args.output is None or args.epochs<1:
        ap.error('training needs data-root, output and positive additional epochs')
    args.output.mkdir(parents=True,exist_ok=False)
    data=CIFAR100Tasks(args.data_root,'train');val=CIFAR100Tasks(args.data_root,'val')
    trainer=CIFAR100Trainer(args.method,args.seed,device=args.device)
    context=dict(data_identity=data.identity)
    initial=tensor_digest(trainer.model.state_dict())
    if args.resume:trainer.load_checkpoint(args.resume,expected_context=context)
    facts=[]
    for _ in range(args.epochs):
        record=trainer.train_epoch(data);facts.append(record)
        checkpoint=args.output/f'epoch-{trainer.completed_epochs:03}.pt'
        trainer.save_checkpoint(checkpoint,context=context)
        with (args.output/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
    metrics=evaluate_cifar100(trainer.model,val)
    save_cifar100_bundle(trainer.model,args.output/'model_bundle',data_metadata=data.metadata,
        metadata=dict(method_identity=trainer.method,seed=args.seed,context=context))
    result=dict(status='development_workflow_completed',method=trainer.method,initial_model_digest=initial,
        completed_epochs=trainer.completed_epochs,global_updates=trainer.global_updates,epochs=facts,
        validation=metrics,official_test_used=False,formal_training=False)
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
