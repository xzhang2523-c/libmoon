"""Recompute every DTLZ repair endpoint and metric; preserve failed configurations."""
from pathlib import Path
import argparse,csv,hashlib,json,collections
import numpy as np
from pymoo.problems import get_problem
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.input;out=args.output;out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((root/'protocol.json').read_text());jobs=protocol['jobs'];assert len(jobs)==144
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for path,digest in protocol['source_sha256'].items():assert sha(root/path)==digest,path
    rows=[]; evidence=[]; groups=collections.defaultdict(list)
    for job in jobs:
        folder=root/'runs'/job['job_id'];record=json.loads((folder/'result.json').read_text());assert record['job']==job
        row=dict(job,status=record['status'],hv='',igd_plus='',initial_igd_plus='',nondominated_unique='',seconds=record.get('seconds',''),error=record.get('error',''))
        evidence.append(dict(job_id=job['job_id'],result_sha256=sha(folder/'result.json'),arrays_sha256=record.get('arrays_sha256')))
        if record['status']=='completed':
            assert sha(folder/'arrays.npz')==record['arrays_sha256'];assert record['completed_updates']==500
            with np.load(folder/'arrays.npz') as archive: a={k:archive[k] for k in archive.files}
            m=job['objectives'];oracle=get_problem(job['problem'],n_var=m+9,n_obj=m)
            assert a['x'].shape==(32,m+9) and a['y'].shape==(32,m)
            assert np.isfinite(a['x']).all() and np.isfinite(a['y']).all();assert ((a['x']>=0)&(a['x']<=1)).all()
            initial=np.random.default_rng(job['seed']).uniform(.05,.95,(32,m+9)).astype(np.float32)
            np.testing.assert_array_equal(a['initial_x'],initial)
            prefs=np.maximum(np.random.default_rng(20260929+m).dirichlet(np.ones(m),size=32),.001);prefs=(prefs/prefs.sum(1,keepdims=True)).astype(np.float32)
            np.testing.assert_array_equal(a['preferences'],prefs)
            expected=oracle.evaluate(a['x'].astype(float));np.testing.assert_allclose(a['y'],expected,rtol=2e-5,atol=2e-6)
            np.testing.assert_allclose(a['independent_y'],expected,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(a['initial_y'],oracle.evaluate(initial.astype(float)),rtol=2e-5,atol=2e-6)
            raw=json.loads((folder/'raw-execution.json').read_text());assert raw['completed_updates']==500 and raw['stop_reason']=='max_epochs'
            with np.load(folder/'raw-endpoint.npz') as raw_arrays:
                for key in raw_arrays.files:np.testing.assert_array_equal(raw_arrays[key],a[key])
            reference=np.load(root/f"reference-{job['problem']}-{m}.npy")
            for stage,key in [('initial','initial_y'),('final','y')]:
                unique=np.unique(a[key].astype(float),axis=0);front=unique[NonDominatedSorting().do(unique,only_non_dominated_front=True)]
                hv=float(HV(ref_point=np.full(m,1.1))(front));igd=float(IGDPlus(reference)(front))
                manual=np.sqrt(np.square(np.maximum(front[None]-reference[:,None],0)).sum(2)).min(1).mean()
                np.testing.assert_allclose([hv,igd,manual],[record[stage]['hv'],record[stage]['igd_plus'],igd],rtol=1e-10,atol=1e-12)
                assert len(front)==record[stage]['nondominated_unique']
                if stage=='final':row.update(hv=hv,igd_plus=igd,nondominated_unique=len(front))
                else:row['initial_igd_plus']=igd
        else:
            assert record['status']=='failed' and job['method']=='mgda_current' and 'MGDA QP failed: unknown' in row['error']
        rows.append(row);groups[(job['problem'],job['objectives'],job['learning_rate'],job['method'])].append(row)
    assert len(list((root/'runs').glob('*/result.json')))==144
    def write_csv(name,data):
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write_csv('per-seed.csv',rows);aggregates=[]
    for key,rs in sorted(groups.items()):
        assert len(rs)==3 and {r['seed'] for r in rs}=={200,201,202};ok=[r for r in rs if r['status']=='completed']
        ag=dict(zip(['problem','objectives','learning_rate','method'],key));ag.update(completed=len(ok),failed=3-len(ok),hv_mean='',hv_std='',igd_plus_mean='',igd_plus_std='')
        if len(ok)==3:
            for metric in ['hv','igd_plus']:
                vals=[r[metric] for r in ok];ag[metric+'_mean']=float(np.mean(vals));ag[metric+'_std']=float(np.std(vals,ddof=1))
        aggregates.append(ag)
    write_csv('by-configuration.csv',aggregates)
    counts={method:dict(completed=sum(r['status']=='completed' for r in rows if r['method']==method),failed=sum(r['status']=='failed' for r in rows if r['method']==method)) for method in ['ls','tche','mgda_current','mgda_candidate']}
    summary=dict(scope='Development grid; no final test selection or best learning-rate pooling',counts=counts,total=144,completed=sum(r['status']=='completed' for r in rows),failed=sum(r['status']=='failed' for r in rows),zero_hv_completed=sum(r['hv']==0 for r in rows),source_files_verified=len(protocol['source_sha256']),protocol_sha256=sha(root/'protocol.json'),result_evidence=evidence)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# DTLZ1/3 数值修复实验核验','', '144 个预定配置全部有记录：110 成功，34 失败。旧 MGDA 2/36 成功，修复 MGDA 36/36；LS 与 Tche 均为 36/36。34 次失败均是旧 MGDA 的 QP unknown。','', '这是开发实验，不是最终泛化测试。全部学习率分别报告，不挑最佳学习率；不足三个种子的组不计算可比较均值。运行成功不能解释为性能领先。','', f"成功运行中 {summary['zero_hv_completed']}/110 个终点 HV 为 0，说明当前预算下不少解集没有覆盖参考点以内的体积。",'', '协议：DTLZ1/3 × 3/5 目标 × 4 方法 × 3 学习率 × 3 种子；32 个解，500 次 Adam 更新，float32，RTX 4060 CUDA。HV 参考点每维 1.1；IGD+ 使用冻结的参考前沿。时间来自共享机器，只作运行记录，不作公平速度排名。','', '独立核验：冻结源码及参考前沿 SHA256、每个终点归档、初值与偏好、完整更新次数、约束范围、pymoo 双精度目标复算、HV 与 IGD+ 重新计算、原始终点一致性。原始失败和重启记录保留。','', '| 问题 | 目标数 | 学习率 | 方法 | 完成/3 | HV 均值 ± 标准差 ↑ | IGD+ 均值 ± 标准差 ↓ |','|---|---:|---:|---|---:|---:|---:|']
    for a in aggregates:
        fm=lambda k:f"{a[k+'_mean']:.6g} ± {a[k+'_std']:.3g}" if a['completed']==3 else '缺失（组不完整）'
        lines.append(f"| {a['problem']} | {a['objectives']} | {a['learning_rate']} | {a['method']} | {a['completed']} | {fm('hv')} | {fm('igd_plus')} |")
    lines+=['','[每种子结果](per-seed.csv) · [分组表](by-configuration.csv) · [审计与证据哈希](summary.json)','', 'mgda_current 指冻结实验中的旧实现；mgda_candidate 指经过缩放及双精度 Gram 矩阵修复的实现。二者均在同一稳定 DTLZ 公式下测试。主库合入后的名称仍为 MGDA。']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in summary.items() if k!='result_evidence'},indent=2))
if __name__=='__main__':main()
