"""Predeclared DTLZ diagnostic: existing endpoint audit plus bounded CUDA controls."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,hashlib,shutil,itertools,time,csv,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SMOKE = '--smoke' in sys.argv
STEPS = 5 if SMOKE else 2000
CHECKPOINTS = (0, 2, 5) if SMOKE else (0, 500, 1000, 2000)
OUT=ROOT/('benchmarks/mgda-convergence-smoke-20260929' if SMOKE else 'benchmarks/mgda-convergence-diagnostic-20260929')
OLD=ROOT/'benchmarks/many-objective-dtlz-repair-20260929'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
def csvwrite(p,rows):
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def gstats(x,m):
 tail=x.astype(float)[:,m-1:]-.5;g=100*(tail**2+2*np.sin(10*np.pi*tail)**2).sum(1);grad=200*tail+2000*np.pi*np.sin(20*np.pi*tail)
 return dict(g_min=float(g.min()),g_median=float(np.median(g)),g_max=float(g.max()),g_derivative_abs_max=float(abs(grad).max()),central_tail_fraction=float(np.mean(abs(tail)<.05)))
def main():
 OUT.mkdir(exist_ok=False);snap=OUT/'source'
 for p in (ROOT/'libmoon').rglob('*'):
  if p.is_file() and p.suffix in ('.py','.json'):
   dest=snap/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 shutil.copy2(__file__,OUT/'runner.py')
 for p in OLD.glob('reference-dtlz[13]-3.npy'):shutil.copy2(p,OUT/p.name)
 jobs=[dict(problem=p,method=m,initialization=i,seed=200,objectives=3,learning_rate=.003,steps=STEPS) for i,p,m in itertools.product(('original','central_basin'),('dtlz1','dtlz3'),('mgda_candidate',))]
 write(OUT/'protocol.json',dict(scope='MGDA diagnostic only, one seed and learning rate; original and informed initialization kept separate; not formal ranking',jobs=jobs,particles=32,dtype='float32',device='cuda',optimizer='Adam',snapshots=list(CHECKPOINTS),smoke=SMOKE,central_initialization='Keep original head; tail = 0.5 + (original_tail-0.5)*(.02/.45)',budget_control='One continuous 2000-update trajectory, Adam state retained; compare its 500-step state to archived 500-step endpoint',interpretation='If original g plateaus while central g approaches zero, supports basin trapping in these controls; residual motion and MGDA require separate interpretation',source_sha256={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}))
 sys.path.insert(0,str(snap))
 import torch
 from libmoon.problem.synthetic.dtlz import DTLZ1,DTLZ3
 from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
 from pymoo.problems import get_problem
 from pymoo.indicators.hv import HV
 from pymoo.indicators.igd_plus import IGDPlus
 assert torch.cuda.is_available();torch.set_num_threads(1);torch.set_default_dtype(torch.float32);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 write(OUT/'environment.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),pid=os.getpid()))
 def metrics(x,y,problem,m):
  ref=np.load(OLD/f'reference-{problem}-{m}.npy')
  return dict(hv=float(HV(ref_point=np.full(m,1.1))(y.astype(float))),igd_plus=float(IGDPlus(ref)(y.astype(float))),**gstats(x,m))
 offline=[];bindings=[];lookup={}
 for p in sorted((OLD/'runs').glob('*/result.json')):
  record=json.loads(p.read_text());job=record['job'];bindings.append(dict(path=str(p),sha256=sha(p)))
  if record['status']!='completed':continue
  assert sha(p.parent/'arrays.npz')==record['arrays_sha256'];bindings.append(dict(path=str(p.parent/'arrays.npz'),sha256=record['arrays_sha256']))
  with np.load(p.parent/'arrays.npz') as a:x=a['x'].copy();y=a['y'].copy()
  m=job['objectives'];counter=x.astype(float).copy();counter[:,m-1:]=.5
  cy=get_problem(job['problem'],n_var=m+9,n_obj=m).evaluate(counter)
  gs=gstats(x,m);g=100*((x.astype(float)[:,m-1:]-.5)**2+2*np.sin(10*np.pi*(x.astype(float)[:,m-1:]-.5))**2).sum(1)
  np.testing.assert_allclose(y.astype(float)/(1+g[:,None]),cy,rtol=2e-5,atol=2e-6)
  offline.append(dict(job,**gs,hv=record['final']['hv'],igd_plus=record['final']['igd_plus'],counterfactual_hv=float(HV(ref_point=np.full(m,1.1))(cy)),counterfactual_igd_plus=float(IGDPlus(np.load(OLD/f"reference-{job['problem']}-{m}.npy"))(cy))))
  lookup[(job['problem'],m,job['method'],job['seed'],job['learning_rate'])]=p.parent
 csvwrite(OUT/'existing-endpoint-diagnostics.csv',offline);write(OUT/'input-bindings.json',bindings)
 allrows=[]
 for idx,job in enumerate(jobs):
  folder=OUT/'runs'/f'{idx+1:02d}';folder.mkdir(parents=True);write(OUT/'ACTIVE_RUN.json',dict(status='running',pid=os.getpid(),completed=idx,total=len(jobs),current=job))
  try:
   m=3;initial=np.random.default_rng(200).uniform(.05,.95,(32,12)).astype(np.float32)
   if job['initialization']=='central_basin':initial[:,m-1:]=.5+(initial[:,m-1:]-.5)*(.02/.45)
   prefs=np.maximum(np.random.default_rng(20260929+m).dirichlet(np.ones(m),size=32),.001);prefs=(prefs/prefs.sum(1,keepdims=True)).astype(np.float32)
   problem={'dtlz1':DTLZ1,'dtlz3':DTLZ3}[job['problem']](n_var=12,n_obj=3);evaluate=problem.evaluate;captured={};counter=[0]
   def observed(x):
    y=evaluate(x)
    if isinstance(x,torch.Tensor) and x.requires_grad and torch.is_grad_enabled():
     step=counter[0]
     if step in CHECKPOINTS:
      captured[step]=(x.detach().cpu().numpy().copy(),y.detach().cpu().numpy().copy())
      np.savez_compressed(folder/f'checkpoint-{step}.npz',x=captured[step][0],y=captured[step][1])
      write(OUT/'ACTIVE_RUN.json',dict(status='running',pid=os.getpid(),completed=idx,total=len(jobs),current=job,current_updates=step))
     counter[0]+=1
    return y
   problem.evaluate=observed
   solver=MGDAUBSolver(problem=problem,prefs=torch.tensor(prefs,device='cuda'),step_size=.003,n_epoch=STEPS,tol=None,record_history=False,hv_ref=np.full(3,1.1))
   torch.cuda.synchronize();start=time.perf_counter();result=solver.solve(torch.tensor(initial,device='cuda'));torch.cuda.synchronize();seconds=time.perf_counter()-start
   captured[STEPS]=(result['x'],result['y']);payload=dict(initial_x=initial,preferences=prefs)
   for step,(x,y) in captured.items():payload[f'x_{step}']=x;payload[f'y_{step}']=y
   np.savez_compressed(folder/'trajectory.npz',**payload)
   assert result['n_iter']==STEPS and result['stop_reason']=='max_epochs' and counter[0]==STEPS
   oracle=get_problem(job['problem'],n_var=12,n_obj=3)
   for step,(x,y) in captured.items():
    assert np.isfinite(x).all() and np.isfinite(y).all() and ((x>=0)&(x<=1)).all()
    np.testing.assert_allclose(y,oracle.evaluate(x.astype(float)),rtol=2e-5,atol=2e-6)
    allrows.append(dict(job,update=step,**metrics(x,y,job['problem'],3)))
   if job['initialization']=='original' and not SMOKE:
    with np.load(lookup[(job['problem'],3,job['method'],200,.003)]/'arrays.npz') as old:
     np.testing.assert_array_equal(captured[500][0],old['x']);np.testing.assert_array_equal(captured[500][1],old['y'])
   write(folder/'result.json',dict(job=job,status='completed',seconds=seconds,completed_updates=STEPS,arrays_sha256=sha(folder/'trajectory.npz'),original_500_exact_match=(job['initialization']=='original' and not SMOKE)))
   csvwrite(OUT/'trajectory-metrics.csv',allrows)
  except Exception:
   write(folder/'result.json',dict(job=job,status='failed',traceback=traceback.format_exc()));raise
 write(OUT/'ACTIVE_RUN.json',dict(status='completed',completed=len(jobs),total=len(jobs),pid=os.getpid()))
 print(json.dumps(dict(status='completed',runs=len(jobs),offline_endpoints=len(offline))))
if __name__=='__main__':
 try:main()
 except Exception:
  if OUT.exists():
   write(OUT/'ERROR.json',dict(traceback=traceback.format_exc()))
   write(OUT/'ACTIVE_RUN.json',dict(status='failed',pid=os.getpid(),error_file='ERROR.json'))
  raise
