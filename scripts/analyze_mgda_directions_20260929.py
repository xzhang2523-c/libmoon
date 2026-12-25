"""Read-only MGDA direction analysis at frozen observed states; does not resume training."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'benchmarks/mgda-convergence-diagnostic-20260929';OLD=ROOT/'benchmarks/many-objective-dtlz-repair-20260929'
sys.path.insert(0,str(RUN/'source'))
import torch
from libmoon.problem.synthetic.dtlz import DTLZ1,DTLZ3
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda

def analyze(problem,x):
 tx=torch.tensor(x,device='cuda',requires_grad=True);m=3;model={'dtlz1':DTLZ1,'dtlz3':DTLZ3}[problem](n_var=12,n_obj=m);y=model.evaluate(tx)
 jac=torch.stack([torch.autograd.grad(y[:,i].sum(),tx,retain_graph=True)[0] for i in range(m)],dim=1)
 weights=torch.stack([solve_mgda(j) for j in jac]);direction=torch.einsum('nm,nmd->nd',weights,jac)
 gtail=x.astype(float)[:,2:]-.5;dg=200*gtail+2000*np.pi*np.sin(20*np.pi*gtail);g=100*(gtail**2+2*np.sin(10*np.pi*gtail)**2).sum(1)
 # alpha times the objective head is the exact tail-gradient multiplier.
 coeff=(weights*y/(1+torch.as_tensor(g,device='cuda',dtype=y.dtype)[:,None])).sum(1)
 d=direction.detach().cpu().double().numpy();j=jac.detach().cpu().double().numpy();w=weights.detach().cpu().double().numpy();c=coeff.detach().cpu().double().numpy()
 result=[]
 for i in range(len(x)):
  scale=max(np.max(abs(j[i])),np.finfo(float).tiny);jj=j[i]/scale;dd=w[i]@jj;gap=float(dd@dd-np.min(jj@dd))
  result.append(dict(particle=i,g=float(g[i]),g_derivative_max=float(abs(dg[i]).max()),combined_direction_norm=float(np.linalg.norm(d[i])),combined_tail_direction_norm=float(np.linalg.norm(d[i,2:])),tail_multiplier=float(c[i]),min_objective=float(y[i].min().detach().cpu()),normalized_simplex_gap=gap))
 return result

def main():
 assert torch.cuda.is_available();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
 rows=[];bindings=[]
 for p in sorted((OLD/'runs').glob('*/result.json')):
  r=json.loads(p.read_text());job=r['job']
  if r['status']!='completed' or job['method']!='mgda_candidate' or job['objectives']!=3 or job['seed']!=200 or job['learning_rate']!=.003:continue
  f=p.parent/'arrays.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==r['arrays_sha256']
  with np.load(f) as a:x=a['x'].copy()
  rows.extend(dict(problem=job['problem'],origin='archived_500',**v) for v in analyze(job['problem'],x));bindings.append(dict(path=str(f),sha256=r['arrays_sha256']))
 out=ROOT/'reports/mgda-convergence-diagnostic-20260929';out.mkdir(exist_ok=True)
 with (out/'archived-500-directions.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'direction-input-bindings.json').write_text(json.dumps(bindings,indent=2))
 for problem in ('dtlz1','dtlz3'):
  rs=[r for r in rows if r['problem']==problem];print(problem,{k:float(np.median([r[k] for r in rs])) for k in ['g','g_derivative_max','combined_tail_direction_norm','tail_multiplier','normalized_simplex_gap']})
if __name__=='__main__':main()
