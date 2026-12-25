"""Finite MultiMNIST preference training/recovery and training-side evaluation.

LS takes --weights; EPO/PMGDA take --ray. Original train/test data stays local.
Only the trainX/trainLabel NPZ entries are read for this development example.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

from libmoon.model.multimnist_preference import MultiMNISTPreferenceTrainer
from libmoon.model.multimnist_predictor import save_multimnist_bundle,MultiMNISTPredictor
from libmoon.problem.mtl.loaders.multimnist_preference_data import load_preference_development


def model_hash(model):
    return hashlib.sha256(b''.join(value.detach().cpu().numpy().tobytes() for value in model.state_dict().values())).hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=['ls','epo','pmgda'])
    parser.add_argument('--weights',nargs=2,type=float)
    parser.add_argument('--ray',nargs=2,type=float)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--epochs',type=int,help='Fixed total epoch budget')
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--learning-rate',type=float)
    parser.add_argument('--pmgda-step-policy',choices=['legacy_adam','directional_backtracking'])
    parser.add_argument('--cudnn',action=argparse.BooleanOptionalAction,default=None,
                        help='Explicit backend selection; default retains native CUDA convolution')
    parser.add_argument('--stop-after',type=int,help='Cumulative epoch boundary, retaining total budget')
    parser.add_argument('--checkpoint-at',nargs='*',type=int,default=[])
    parser.add_argument('--checkpoint-every',type=int,default=8)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--data-root',type=Path,required=True,help='Existing MultiMNIST NPZ; training keys only')
    parser.add_argument('--train-indices',type=Path)
    parser.add_argument('--validation-indices',type=Path)
    parser.add_argument('--train-rows',type=int,default=1024)
    parser.add_argument('--validation-rows',type=int,default=256)
    parser.add_argument('--split-seed',type=int,default=17)
    parser.add_argument('--initial-weights',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--evaluate',type=Path,help='Inference bundle; no optimizer is constructed')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.resume and (args.evaluate or args.initial_weights or any(value is not None for value in [
            args.method,args.weights,args.ray,args.seed,args.epochs,args.batch_size,args.learning_rate,args.pmgda_step_policy])):
        parser.error('Resume retains method, preference, initialization, optimizer and total budget')
    if not args.resume and not args.evaluate and args.method is None:
        parser.error('New training requires --method and its weights/ray')
    if args.checkpoint_every<1:
        parser.error('checkpoint-every must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']='0'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cudnn = bool(args.cudnn)
    if args.resume:
        saved_runtime=torch.load(args.resume,map_location='cpu',weights_only=True)['runtime']
        cudnn=saved_runtime['cudnn_enabled']
        if args.cudnn is not None and args.cudnn!=cudnn:
            parser.error('Resume retains the saved cuDNN backend')
    torch.backends.cudnn.enabled=cudnn;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        train_indices=np.load(args.train_indices,allow_pickle=False) if args.train_indices else None
        validation_indices=np.load(args.validation_indices,allow_pickle=False) if args.validation_indices else None
        train,validation,data=load_preference_development(args.data_root,train_indices=train_indices,
            validation_indices=validation_indices,train_rows=args.train_rows,
            validation_rows=args.validation_rows,split_seed=args.split_seed)
        write(args.output/'DATA.json',data)
        if args.evaluate:
            predictor=MultiMNISTPredictor.load(args.evaluate,device=args.device)
            logits=predictor.predict(validation.images,batch_size=256)
            metrics=predictor.evaluate(DataLoader(validation,batch_size=256,shuffle=False))
            np.savez_compressed(args.output/'logits.npz',**logits)
            write(args.output/'RESULT.json',dict(status='complete_independent_evaluation',metrics=metrics,
                training_updates=0,device=args.device,data=data,metadata=predictor.metadata))
            return
        if args.resume:
            saved=torch.load(args.resume,map_location='cpu',weights_only=True)
            config=saved['config'];context=saved['context']
            if context['data']!=data:
                raise ValueError('Resumed training data identity changed')
            total=context['total_epochs']
            options={'weights':config['preference']} if config['preference_method']=='ls' else {'ray':config['preference']}
            options['step_policy']=('directional_backtracking' if
                config.get('step_policy')=='pmgda_same_batch_directional_backtracking.v1' else 'legacy_adam')
            trainer=MultiMNISTPreferenceTrainer(config['preference_method'],config['seed'],device=args.device,
                batch_size=config['batch_size'],learning_rate=config['learning_rate'],**options)
            trainer.load_checkpoint(args.resume,expected_context=context)
        else:
            total=1 if args.epochs is None else args.epochs
            if type(total) is not int or total<1:
                raise ValueError('Positive total epoch budget required')
            trainer=MultiMNISTPreferenceTrainer(args.method,317 if args.seed is None else args.seed,
                device=args.device,batch_size=256 if args.batch_size is None else args.batch_size,
                learning_rate=.001 if args.learning_rate is None else args.learning_rate,
                weights=args.weights,ray=args.ray,
                step_policy=args.pmgda_step_policy or 'legacy_adam')
            if args.initial_weights:
                trainer.model.load_state_dict(torch.load(args.initial_weights,map_location='cpu',weights_only=True),strict=True)
            context=dict(data=data,total_epochs=total,purpose='bounded_training_side_development',
                         initial_model_sha256=model_hash(trainer.model))
        target=total if args.stop_after is None else args.stop_after
        if not trainer.completed_epochs<=target<=total:
            raise ValueError('stop-after must retain the saved total budget')
        if any(not trainer.completed_epochs<count<=target for count in args.checkpoint_at):
            raise ValueError('checkpoint-at must be a future epoch in this segment')
        initial=model_hash(trainer.model)
        start=dict(pid=os.getpid(),config=trainer._config(),runtime=trainer.runtime,context=context,
            initial_epoch=trainer.completed_epochs,target_epoch=target,initial_model_sha256=initial,
            parent_checkpoint=str(args.resume) if args.resume else None,
            wall_time_limit=None,formal_training=False)
        write(args.output/'START.json',start)
        if args.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        with (args.output/'updates.jsonl').open('x',encoding='utf-8') as stream:
            def on_update(event):
                stream.write(json.dumps(event,allow_nan=False)+'\n');stream.flush()
                if not (args.output/'FIRST_UPDATE.json').exists():
                    proof=dict(**event,pid=os.getpid(),model_changed=model_hash(trainer.model)!=initial,
                        parameter_devices=sorted({str(parameter.device) for parameter in trainer.model.parameters()}),
                        gradient_devices=sorted({str(parameter.grad.device) for parameter in trainer.model.parameters()}))
                    write(args.output/'FIRST_UPDATE.json',proof)
                    if not proof['model_changed']:
                        raise AssertionError('First update did not change parameters')
            epochs=[]
            while trainer.completed_epochs<target:
                row=trainer.train_epoch(train,on_update=on_update);epochs.append(row)
                if trainer.completed_epochs in args.checkpoint_at or trainer.completed_epochs%args.checkpoint_every==0 or trainer.completed_epochs==target:
                    trainer.save_checkpoint(args.output/f'epoch-{trainer.completed_epochs:03d}.pt',context=context)
                print(json.dumps(row,allow_nan=False),flush=True)
            stream.flush();os.fsync(stream.fileno())
        bundle=save_multimnist_bundle(trainer.model,args.output/'bundle',metadata=dict(
            method_identity=trainer.method,preference_kind=trainer.preference_kind,preference=trainer.preference,
            gradient_semantics=trainer._config()['gradient_semantics'],data_provenance=data,
            training_epochs=trainer.completed_epochs,training_updates=trainer.global_updates))
        # Save a small same-device probe without consuming training RNG or reading held-out test data.
        previous=trainer.model.training;trainer.model.eval()
        with torch.inference_mode():
            output=trainer.model(validation.images.to(trainer.device))
        trainer.model.train(previous)
        np.savez_compressed(args.output/'inference-probes.npz',**{key:value.cpu().numpy() for key,value in output.items()})
        result=dict(status='complete' if target==total else 'paused_at_epoch_boundary',
            completed_epochs=trainer.completed_epochs,global_updates=trainer.global_updates,
            segment_updates=trainer.global_updates-start['initial_epoch']*int(np.ceil(len(train)/trainer.batch_size)),
            epochs=epochs,bundle=str(bundle),wall_time_limit=None,formal_training=False)
        if args.device=='cuda':
            result['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        write(args.output/'RESULT.json',result)
    except Exception:
        write(args.output/'FAILURE.json',dict(error=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
