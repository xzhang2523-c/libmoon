"""Read-only audit of the DTLZ2/4 development evidence used for planning."""
from pathlib import Path
import json,csv,hashlib,collections
import numpy as np
from pymoo.problems import get_problem
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/many-objective-planning'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=[];bindings=[];source_files=0
 for name in ['many-objective-development-20260929','many-objective-extension-20260929']:
  b=ROOT/'benchmarks'/name;protocol=json.loads((b/'protocol.json').read_text())
  for path,h in protocol['source_sha256'].items():assert sha(b/path)==h,(name,path)
  source_files+=len(protocol['source_sha256'])
  bindings.append(dict(path=(b/'protocol.json').relative_to(ROOT).as_posix(),sha256=sha(b/'protocol.json')))
  for job in protocol['jobs']:
   if name.startswith('many-objective-extension') and not (job['problem']=='dtlz2' and job['method']=='epo'):continue
   folder=b/'runs'/job['job_id'];record=json.loads((folder/'result.json').read_text());assert record['job']==job
   row=dict(archive=name,**job,status=record['status'],hv='',igd_plus='',nondominated_unique='',seconds=record.get('seconds',''),error=record.get('error',''))
   bindings.append(dict(path=(folder/'result.json').relative_to(ROOT).as_posix(),sha256=sha(folder/'result.json')))
   if record['status']=='completed':
    assert record['completed_updates']==500 and sha(folder/'arrays.npz')==record['arrays_sha256'];m=job['objectives']
    with np.load(folder/'arrays.npz') as a:x=a['x'];y=a['y'];initial=a['initial_x']
    np.testing.assert_array_equal(initial,np.random.default_rng(job['seed']).uniform(.05,.95,(32,m+9)).astype(np.float32))
    assert np.isfinite(x).all() and np.isfinite(y).all() and ((x>=0)&(x<=1)).all()
    np.testing.assert_allclose(y,get_problem(job['problem'],n_var=m+9,n_obj=m).evaluate(x.astype(float)),rtol=2e-5,atol=2e-6)
    refpath=b/(f'reference-{m}.npy' if name.startswith('many-objective-development') else f"reference-{job['problem']}-{m}.npy")
    hv=float(HV(ref_point=np.full(m,1.1))(y.astype(float)));igd=float(IGDPlus(np.load(refpath))(y.astype(float)))
    np.testing.assert_allclose([hv,igd],[record['final']['hv'],record['final']['igd_plus']],rtol=1e-10,atol=1e-12)
    row.update(hv=hv,igd_plus=igd,nondominated_unique=record['final']['nondominated_unique'])
    bindings.append(dict(path=(folder/'arrays.npz').relative_to(ROOT).as_posix(),sha256=record['arrays_sha256']))
   rows.append(row)
 with (OUT/'dtlz24-development.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary=dict(records=len(rows),completed=sum(r['status']=='completed' for r in rows),failed=sum(r['status']=='failed' for r in rows),source_files_verified=source_files,groups=[])
 groups=collections.defaultdict(list)
 for r in rows:groups[(r['problem'],r['objectives'],r['method'],r['learning_rate'])].append(r)
 for key,rs in sorted(groups.items()):
  ok=[r for r in rs if r['status']=='completed'];item=dict(zip(['problem','objectives','method','learning_rate'],key));item.update(completed=len(ok),planned=len(rs))
  if len(ok)==3:item.update(hv_mean=float(np.mean([r['hv'] for r in ok])),igd_plus_mean=float(np.mean([r['igd_plus'] for r in ok])),nondominated_unique_mean=float(np.mean([r['nondominated_unique'] for r in ok])))
  summary['groups'].append(item)
 (OUT/'dtlz24-audit.json').write_text(json.dumps(summary,indent=2)+'\n');(OUT/'input-bindings.json').write_text(json.dumps(bindings,indent=2)+'\n')
 print(json.dumps({k:v for k,v in summary.items() if k!='groups'}))
 for problem in ['dtlz2','dtlz4']:
  for method in ['ls','tche','mgda_candidate','epo']:
   rs=[r for r in rows if r['problem']==problem and r['method']==method and r['status']=='completed']
   if rs:print(problem,method,'n=',len(rs),'hv_zero=',sum(r['hv']==0 for r in rs),'ND1=',sum(r['nondominated_unique']==1 for r in rs),'median_seconds=',float(np.median([r['seconds'] for r in rs])))
if __name__=='__main__':main()
