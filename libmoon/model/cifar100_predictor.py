"""Portable CIFAR coarse20 inference with explicit task IDs and raw uint8 inputs."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from libmoon.model.cifar100 import CIFAR100MultiHead
from libmoon.problem.mtl.loaders.cifar100_loader import image_transform


@contextmanager
def evaluation_mode(model):
    modes=[(m,m.training) for m in model.modules()];model.eval()
    try:
        with torch.inference_mode():yield
    finally:
        for m,mode in modes:m.training=mode


def evaluate_cifar100(model,dataset,*,batch_size=200,return_outputs=False):
    """Per-task CE/correct counts with explicit denominators; no task imputation."""
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1:raise ValueError('Invalid batch size')
    device=next(model.parameters()).device
    counts=np.zeros(model.n_tasks,dtype=np.int64);correct=counts.copy();totals=np.zeros(model.n_tasks)
    all_logits=[]
    with evaluation_mode(model):
        for start in range(0,len(dataset),batch_size):
            x,t,y=dataset.batch(np.arange(start,min(start+batch_size,len(dataset))))
            x,t,y=x.to(device),t.to(device),y.to(device)
            output=model(x,t)
            if not torch.isfinite(output).all():raise FloatingPointError('Nonfinite prediction')
            losses=F.cross_entropy(output.double(),y,reduction='none')
            predicted=output.argmax(1)
            for task in range(model.n_tasks):
                mask=t==task;counts[task]+=int(mask.sum());correct[task]+=int((predicted[mask]==y[mask]).sum())
                totals[task]+=float(losses[mask].sum())
            if return_outputs:all_logits.append(output.cpu().numpy())
    if (counts==0).any():raise ValueError('Evaluation requires a nonzero denominator for every task')
    accuracy=correct/counts
    metrics=dict(count=int(counts.sum()),per_task_count=counts.tolist(),per_task_correct=correct.tolist(),
        per_task_CE=(totals/counts).tolist(),per_task_accuracy=accuracy.tolist(),
        macro_accuracy=float(accuracy.mean()),min_task_accuracy=float(accuracy.min()),
        accuracy_quantiles=np.quantile(accuracy,[0,.1,.25,.5,.75,.9,1]).tolist(),
        task_semantics='known_coarse_task_id_then_five_class_prediction')
    return (metrics,np.concatenate(all_logits)) if return_outputs else metrics


def save_cifar100_bundle(model,path,*,data_metadata,metadata=None):
    if not isinstance(model,CIFAR100MultiHead) or model.n_tasks!=20 or model.n_classes!=5:
        raise ValueError('Expected CIFAR100MultiHead with twenty five-class heads')
    classes=data_metadata['task_classes']
    if np.asarray(classes).shape!=(20,5) or sorted(np.asarray(classes).reshape(-1).tolist())!=list(range(100)):
        raise ValueError('Invalid coarse/local/fine class mapping')
    details=dict(schema='libmoon.cifar100.bundle.v1',architecture=model.architecture,
        n_tasks=20,n_classes=5,task_classes=classes,mean=data_metadata['mean'],std=data_metadata['std'],
        input_layout='NCHW',input_dtype='uint8',input_shape=[3,32,32],
        preprocessing='uint8_div255_train_channel_normalization',
        task_semantics='known_coarse_task_id_then_five_class_prediction')
    extra={} if metadata is None else dict(metadata)
    if (set(details)|{'weights_sha256'}).intersection(extra):raise ValueError('Reserved bundle metadata key')
    details.update(extra);details=json.loads(json.dumps(details,allow_nan=False))
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},path/'weights.pt')
    details['weights_sha256']=hashlib.sha256((path/'weights.pt').read_bytes()).hexdigest()
    (path/'metadata.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return path


class CIFAR100Predictor:
    @classmethod
    def load(cls,path,*,device='cpu'):
        path=Path(path);m=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        if m.get('schema')!='libmoon.cifar100.bundle.v1' or m.get('architecture') not in CIFAR100MultiHead.architectures:
            raise ValueError('Unsupported inference bundle')
        if hashlib.sha256((path/'weights.pt').read_bytes()).hexdigest()!=m['weights_sha256']:
            raise ValueError('Weights do not match metadata')
        obj=cls();obj.metadata=m;obj.network=CIFAR100MultiHead(n_tasks=m['n_tasks'],n_classes=m['n_classes'],architecture=m['architecture']).to(device)
        obj.network.load_state_dict(torch.load(path/'weights.pt',map_location='cpu',weights_only=True),strict=True)
        obj.network.eval();return obj

    def predict(self,images,task_ids,*,batch_size=200):
        """Return local logits/predictions and original fine IDs in row order."""
        if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1:raise ValueError('Invalid batch size')
        images=torch.as_tensor(images);tasks=torch.as_tensor(task_ids)
        if tasks.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8):
            raise ValueError('task IDs must be integers')
        tasks=tasks.long()
        if tasks.ndim==0:tasks=tasks.expand(len(images))
        if tasks.shape!=(len(images),) or not len(images) or (tasks<0).any() or (tasks>=20).any():
            raise ValueError('One valid known task ID per image is required')
        device=next(self.network.parameters()).device;values=[]
        with evaluation_mode(self.network):
            for start in range(0,len(images),batch_size):
                x=image_transform(images[start:start+batch_size],self.metadata['mean'],self.metadata['std'])
                values.append(self.network(x.to(device),tasks[start:start+batch_size].to(device)).cpu().numpy())
        logits=np.concatenate(values);local=logits.argmax(1);task_array=tasks.cpu().numpy()
        fine=np.asarray(self.metadata['task_classes'])[task_array,local]
        return dict(logits=logits,local_predictions=local,fine_predictions=fine,task_ids=task_array)
