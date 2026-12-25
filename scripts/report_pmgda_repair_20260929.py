"""Audited comparison of frozen PMGDA implementations; no optimization."""
from pathlib import Path
import sys,json,hashlib,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
NEW=ROOT/'benchmarks/pmgda-repair-20260929'
OLD=ROOT/'benchmarks/formal-synthetic-evaluation'
OUT=ROOT/'reports/pmgda-repair-results-20260929'
sys.path.insert(0,str(NEW/'source'))
from scripts.audit_formal_run import audit_run
from scripts.formal_statistics import interval
from scripts.formal_metrics import reference_front
from scripts.benchmark_vlmop1 import config_digest


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fmt(s):return f"{s['mean']:.7g} ± {s['sample_std']:.3g}"


def main():
    OUT.mkdir(exist_ok=False)
    newp=read(NEW/'evaluation/protocol.json');oldp=read(OLD/'protocol.json')
    config=newp['synthetic'];tasks=config['evaluation_tasks'];seeds=config['evaluation_seeds']
    manifest=read(NEW/'execution-manifest.json')
    for name,h in manifest.items():assert sha(NEW/name)==h,name
    assert all(config[k]==oldp['plan']['synthetic'][k] for k in config if k!='methods')
    sources=read(ROOT/'docs/validation/pmgda-prediction-20260929/rerun-plan.json')['source_sha256']
    changed=[k for k,h in oldp['source_sha256'].items() if k.startswith('libmoon/') and sources.get(k)!=h]
    assert changed==['libmoon/solver/gradient/methods/pmgda_solver.py']
    groups={};evidence={};raw=[];arrays={}
    for label,folder,protocol in [('old',OLD,oldp),('repaired',NEW/'evaluation',newp)]:
        records=[(p,read(p)) for p in (folder/'runs').glob('*/result.json')]
        records=[(p,d) for p,d in records if d['method']=='pmgda']
        assert len(records)==40
        seen=set()
        for p,d in records:
            key=(d['task'],d['seed']);assert key not in seen;seen.add(key)
            task=next(t for t in tasks if t['id']==d['task'])
            ident={k:d[k] for k in ['phase','task','method','seed','learning_rate','protocol_digest']}
            assert ident['protocol_digest']==config_digest(protocol)
            audited=audit_run(p.parent,task,config,ident)
            assert audited['completed'],audited
            evidence[str(p.relative_to(ROOT))]=sha(p)
            for name,h in d['artifacts'].items():evidence[str((p.parent/name).relative_to(ROOT))]=h
            with np.load(p.parent/'arrays.npz') as data:
                y=data['y'].copy();pref=data['preferences'];x=data['initial'].copy()
            unit=pref/np.linalg.norm(pref,axis=1)[:,None]
            distance=np.linalg.norm(y-(y*unit).sum(1)[:,None]*unit,axis=1)
            angle=np.degrees(np.arctan2(distance,(y*unit).sum(1)))
            row=dict(version=label,task=d['task'],seed=d['seed'],learning_rate=d['learning_rate'],
                hv=d['metrics']['hv'],igd_plus=d['metrics']['igd_plus'],
                mean_angle_degrees=float(angle.mean()),mean_ray_distance=float(distance.mean()),
                within_h_tol_fraction=float((distance<=.01).mean()))
            raw.append(row);groups.setdefault((label,d['task']),[]).append(row)
            arrays[(label,*key)]={'y':y,'initial':x}
        assert seen=={(t['id'],s) for t in tasks for s in seeds}
    comparisons=[]
    metrics=['hv','igd_plus','mean_angle_degrees','mean_ray_distance','within_h_tol_fraction']
    for t in tasks:
        tid=t['id'];a=sorted(groups['old',tid],key=lambda r:r['seed']);b=sorted(groups['repaired',tid],key=lambda r:r['seed'])
        for seed in seeds:np.testing.assert_array_equal(arrays['old',tid,seed]['initial'],arrays['repaired',tid,seed]['initial'])
        comparisons.append({'task':tid,'old_lr':a[0]['learning_rate'],'repaired_lr':b[0]['learning_rate'],
            'metrics':{metric:{'old':interval([v[metric] for v in a]),'repaired':interval([v[metric] for v in b]),
                'paired_repaired_minus_old':interval([y[metric]-x[metric] for x,y in zip(a,b)])} for metric in metrics}})
    with (OUT/'per-seed.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    # Preserve original other-method groups; assembled table labels mixed provenance.
    original=read(ROOT/'reports/formal-synthetic-summary/summary.json')
    methods=['ls','tche','mgda','epo','pmgda','nsga2'];lookup={(g['task'],g['method']):g for g in original['groups']}
    table=['| 方法 | '+' | '.join(t['name'] for t in tasks)+' |','|---|'+'---:|'*4]
    igd_table=[table[0],table[1]]
    merged_rows=[]
    for method in methods:
        cells=[];igd_cells=[]
        for t in tasks:
            stat=next(c for c in comparisons if c['task']==t['id'])['metrics']['hv']['repaired'] if method=='pmgda' else lookup[t['id'],method]['quality']['hv']
            cells.append(fmt(stat))
            igd=next(c for c in comparisons if c['task']==t['id'])['metrics']['igd_plus']['repaired'] if method=='pmgda' else lookup[t['id'],method]['quality']['igd_plus']
            igd_cells.append(fmt(igd))
            merged_rows.append(dict(method=method,version='repaired-20260929' if method=='pmgda' else 'original-frozen-evaluation',task=t['id'],n=10,hv_mean=stat['mean'],hv_sd=stat['sample_std'],igd_plus_mean=igd['mean'],igd_plus_sd=igd['sample_std']))
        table.append('| '+('PMGDA（修复版）' if method=='pmgda' else method.upper())+' | '+' | '.join(cells)+' |')
        igd_table.append('| '+('PMGDA（修复版）' if method=='pmgda' else method.upper())+' | '+' | '.join(igd_cells)+' |')
    with (OUT/'six-methods-updated.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(merged_rows[0]));writer.writeheader();writer.writerows(merged_rows)
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained')
    for col,t in enumerate(tasks):
        points=[]
        for row,label in enumerate(['old','repaired']):
            y=np.concatenate([arrays[label,t['id'],seed]['y'] for seed in seeds]);points.append(y)
            ax=axes[row,col];front=reference_front(t['name'],1001)
            ax.plot(front[:,0],front[:,1],'k--',lw=1)
            ax.scatter(y[:,0],y[:,1],s=9,alpha=.5,color='tab:blue' if row==0 else 'tab:orange')
            ax.set(title=f"{t['name']} | {'old' if row==0 else 'repaired'}",xlabel='f1',ylabel='f2')
        both=np.concatenate(points+[reference_front(t['name'],1001)]);low=both.min(0);high=both.max(0);pad=np.maximum(high-low,.01)*.05
        for row in range(2):axes[row,col].set(xlim=(low[0]-pad[0],high[0]+pad[0]),ylim=(low[1]-pad[1],high[1]+pad[1]))
    fig.suptitle('PMGDA: all 10 final seeds (160 points per panel); shared axes within each problem')
    fig.savefig(OUT/'fronts.png',dpi=160);fig.savefig(OUT/'fronts.pdf');plt.close(fig)
    vl=[]
    for method in ['grad_pmgda','psl_pmgda']:
        versions={}
        for label,folder in [('old',ROOT/'benchmarks/vlmop1-integrated-full-20260924'),('repaired',NEW/'vlmop1')]:
            records=[]
            for seed in range(5):
                p=folder/f'runs/{method}/seed-{seed}/result.json';d=read(p);assert d['status']=='ok'
                from scripts.audit_vlmop1 import audit_run as audit_vlmop
                vp=read(folder/'config.json');audit_vlmop(p,vp,config_digest(vp))
                records.append(d);evidence[str(p.relative_to(ROOT))]=sha(p)
                evidence[str((p.parent/'solutions.npz').relative_to(ROOT))]=sha(p.parent/'solutions.npz')
            versions[label]={m:interval([d['metrics'][m] for d in records]) for m in ['hv','igd']}
        vl.append({'method':method,**versions})
    result={'comparison':'Implementation repair plus development-selected learning rate; not an isolated LR-controlled ablation',
        'old_lr':.003,'repaired_lr':.01,'library_files_changed':changed,'independent_full_run_audits':80,
        'vlmop1_independent_run_audits':20,'bootstrap':'10000 seed-level resamples; no multiplicity-adjusted significance claim',
        'comparisons':comparisons,'vlmop1':vl,'evidence_sha256':evidence}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    lines=['# PMGDA 修复版结果（2026-09-29）','',
        '**40/40 正式评价与 10/10 VLMOP1 补跑完成。下表由保存的运行记录生成，并重新独立核验新旧结果。**','',
        '## 四个测试题：旧实现与修复版','',
        '每格是十个种子的均值 ± 样本标准差，16 解、1000 次更新、16,016 个目标评价点。原版学习率 0.003，修复版按相同开发规则选得 0.01。因此这是“修复实现 + 开发选择”的比较，不能把全部差异归因于单独修改了预测公式。库源码差异仅 PMGDA 模块；初始化、评价种子和其他协议一致。','',
        '| 测试题 | 原 HV ↑ | 修复 HV ↑ | 原 IGD+ ↓ | 修复 IGD+ ↓ |','|---|---:|---:|---:|---:|']
    for c in comparisons:
        m=c['metrics'];lines.append('| '+c['task']+' | '+' | '.join(fmt(m[k][v]) for k,v in [('hv','old'),('hv','repaired'),('igd_plus','old'),('igd_plus','repaired')])+' |')
    lines+=['','## 偏好误差','',
        '每个运行先统计 16 个解，再对十个种子取均值。h≤0.01 是原生分支阈值内的比例，不是严格收敛证明。','',
        '| 测试题 | 原平均角度 ° | 修复平均角度 ° | 原 h≤0.01 比例 | 修复比例 |','|---|---:|---:|---:|---:|']
    for c in comparisons:
        m=c['metrics'];lines.append(f"| {c['task']} | {m['mean_angle_degrees']['old']['mean']:.4f} | {m['mean_angle_degrees']['repaired']['mean']:.4f} | {m['within_h_tol_fraction']['old']['mean']:.1%} | {m['within_h_tol_fraction']['repaired']['mean']:.1%} |")
    lines+=['','![全部种子最终解集](fronts.png)','','## 更新后的六方法 HV 表','','PMGDA 使用本次修复版；其余五种方法保留原来 200 次结果。这是明确版本来源的合并展示，并非本轮重新执行全部 240 次。','']+table
    lines+=['','## 更新后的六方法 IGD+ 表','','数值越小越好；版本来源与 HV 表相同。','']+igd_table+['','[更新后的六方法数据 CSV](six-methods-updated.csv)']
    lines+=['','## VLMOP1 两行','', '每格五个种子的均值 ± 样本标准差，保持原固定学习率和预算；IGD 与上表 IGD+ 不同。','',
        '| 方法 | 原 HV ↑ | 修复 HV ↑ | 原 IGD ↓ | 修复 IGD ↓ |','|---|---:|---:|---:|---:|']
    for c in vl:lines.append('| '+c['method']+' | '+' | '.join(fmt(c[v][m]) for m,v in [('hv','old'),('hv','repaired'),('igd','old'),('igd','repaired')])+' |')
    lines+=['','## 证据和解释范围','',
        '[逐种子数据](per-seed.csv) · [完整均值、标准差、配对差异及95%区间](summary.json) · [矢量前沿图](fronts.pdf)','',
        '保留不占优的结果，不把修复等同于所有指标提高。最终种子结果此前已被看到，本轮属于修复复测，不是新的盲测。共享GPU/CPU条件不同，不据此比较运行速度。关机中断现场保留，按原配置补跑，没有按成绩择优。原始运行数组仍在 benchmarks/ 下，summary.json 提供证据哈希。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'comparisons':comparisons,'vlmop1':vl},indent=2))


if __name__=='__main__':main()
