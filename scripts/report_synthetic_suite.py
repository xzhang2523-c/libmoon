"""Independent evidence audit and per-problem tables for the first synthetic suite."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.synthetic_suite import excluded, objectives, reference_front, independent_metrics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_record(path,config,fingerprint,name,method,seed):
    record=read(path)
    assert [record[k] for k in ('problem','method','seed','config_sha256')]==[name,method,seed,fingerprint]
    reason=excluded(name,method)
    if reason:
        assert record['status']=='not_applicable' and record['reason']==reason
        return record
    if record['status']=='failed':
        assert record.get('error')
        return record
    assert record['status']=='ok' and record['completed_steps']==config['steps'] and record['device']=='cpu'
    assert np.isfinite(record['train_seconds']) and record['train_seconds']>0
    spec=config['problems'][name]
    reference=reference_front(name,config['reference_points'])
    with np.load(path.with_name('arrays.npz'),allow_pickle=False) as raw:
        x,y,history=raw['x'],raw['y'],raw['objective_history']
        assert x.shape==(config['solutions'],spec['n_var']) and y.shape==(config['solutions'],2)
        assert np.isfinite(x).all() and (x>=spec['lower']).all() and (x<=spec['upper']).all()
        assert history.shape==(config['steps'],config['solutions'],2) and np.isfinite(history).all()
        np.testing.assert_allclose(y,objectives(name,x),rtol=1e-5,atol=1e-6)
        np.testing.assert_array_equal(history[-1],y)
        initial=np.random.default_rng(seed).uniform(spec['lower'],spec['upper'],x.shape).astype(np.float32)
        np.testing.assert_array_equal(raw['initial'],initial)
        np.testing.assert_allclose(raw['initial_y'],objectives(name,initial),rtol=1e-5,atol=1e-6)
        weight=np.linspace(config['preference_epsilon'],1-config['preference_epsilon'],config['solutions'])
        np.testing.assert_array_equal(raw['preferences'],np.column_stack((weight,1-weight)).astype(np.float32))
        expected=independent_metrics(y,reference,config['hv_reference'])
        for key,value in expected.items():
            np.testing.assert_allclose(record['metrics'][key],value,rtol=1e-8,atol=1e-10)
        steps=[0]+sorted(set(range(config['checkpoint_interval'],config['steps']+1,config['checkpoint_interval']))|{config['steps']})
        assert [p['step'] for p in record['history']]==steps
        for point in record['history']:
            values=raw['initial_y'] if point['step']==0 else history[point['step']-1]
            calculated=independent_metrics(values,reference,config['hv_reference'])
            for key,value in calculated.items():
                np.testing.assert_allclose(point[key],value,rtol=1e-8,atol=1e-10)
    return record


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'benchmarks/synthetic-suite')
    args=parser.parse_args();output=args.input.resolve()
    config=read(output/'config.json')
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    with zipfile.ZipFile(output/'source.zip') as archive:
        for name,expected in config['source_sha256'].items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==expected
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
    records,summary,rows=[],[],[]
    for name in config['problems']:
        np.testing.assert_allclose(np.loadtxt(output/f'{name}-reference.csv',delimiter=',',skiprows=1),
                                   reference_front(name,config['reference_points']),rtol=0,atol=1e-15)
        for method in config['methods']:
            group=[]
            for seed in config['seeds']:
                path=output/'runs'/name/method/f'seed-{seed}'/'result.json'
                record=audit_record(path,config,fingerprint,name,method,seed)
                group.append(record);records.append(record)
                row={key:record[key] for key in ('problem','method','seed','status')}
                row.update({key:record.get('metrics',{}).get(key) for key in ('hv','igd','gd','nondominated_unique')})
                row.update(train_seconds=record.get('train_seconds'),reason=record.get('reason',record.get('error','')))
                rows.append(row)
            good=[r for r in group if r['status']=='ok']
            row=dict(problem=name,method=method,successful=len(good),failed=sum(r['status']=='failed' for r in group),
                     not_applicable=sum(r['status']=='not_applicable' for r in group),expected=len(group))
            for metric in ('hv','igd','gd','nondominated_unique','train_seconds'):
                values=[r['train_seconds'] if metric=='train_seconds' else r['metrics'][metric] for r in good]
                complete=len(good)==len(group)
                row[metric+'_mean']=float(np.mean(values)) if complete else None
                row[metric+'_std']=float(np.std(values,ddof=1)) if complete and len(values)>1 else None
            summary.append(row)
    write_csv(output/'results.csv',rows);write_csv(output/'summary.csv',summary)
    audit=dict(config_sha256=fingerprint,planned=len(records),recorded=len(records),
               successful=sum(r['status']=='ok' for r in records),failed=sum(r['status']=='failed' for r in records),
               not_applicable=sum(r['status']=='not_applicable' for r in records),missing=0,
               evidence_checks_passed=True,source_archive_and_current_match=True)
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    lines=['# 首轮跨问题测评结果','',
           f"{audit['recorded']}/{audit['planned']} 个配置单元已有记录：{audit['successful']} 成功、{audit['failed']} 失败、{audit['not_applicable']} 不适用、0 缺失。独立审计通过。",'',
           f"每次 {config['steps']} 步，{config['solutions']} 个解，seeds={config['seeds']}；Adam lr={config['gradient_lr']}，无提前停止。",
           'CPU / Torch '+config['runtime']['versions']['torch']+'；每进程一个 Torch 线程、三个方法进程并发。',
           '数值为五个种子的均值 ± 样本标准差。不同问题之间不混排 HV；只有全部种子成功的配置提供完整均值。',
           'N/A 是运行前声明的方法定义域限制，不能算作成功或算法运行失败。配置和源码均已冻结。','']
    def fmt(row,key):
        mean,std=row[key+'_mean'],row[key+'_std']
        return '—' if mean is None else f'{mean:.6f} ± {std:.6f}' if std is not None else f'{mean:.6f}'
    for name,spec in config['problems'].items():
        lines += [f'## {name}（{spec["n_var"]} 维）','',
                  '| 方法 | 成功 | 失败 | N/A | HV ↑ | IGD ↓ | GD ↓ |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for row in summary:
            if row['problem']==name:
                lines.append(f"| {row['method']} | {row['successful']} | {row['failed']} | {row['not_applicable']} | {fmt(row,'hv')} | {fmt(row,'igd')} | {fmt(row,'gd')} |")
        lines.append('')
    lines += ['## 失败与适用范围','']
    for record in records:
        if record['status']=='failed':
            lines.append(f"- {record['problem']} / {record['method']} / seed={record['seed']}: {record['error']}")
    if not audit['failed']:
        lines.append('本轮没有运行失败。')
    lines += ['', 'EPO–ZDT3：ZDT3 存在负目标，当前 EPO 要求正目标，本轮不做目标平移，五个种子均预先列为不适用。',
              '原始目标不做归一化或平移；Tche 使用库默认 z=0。参考点 [1.1,1.1] 对所有方法固定。',
              'VLMOP2 使用 2000 个均匀 Pareto 参数点；ZDT1/2 使用 2000 个均匀 f1 点；ZDT3 五段各 400 点。采样并非弧长均匀。',
              '这是统一实现的首轮双目标覆盖，不是对全部原论文的复现，也未覆盖三目标、约束问题、PSL 或其他库的算法比较。',
              '共同的默认学习率和更新预算未按测试结果调优；相同步数不保证不同方法有相同函数/梯度调用成本。',
              '同机并发 wall time 仅用于执行记录，不作为独占设备速度排名。', '',
              '独立审计检查保存的 x/y、边界、初值、偏好、每步目标历史、500 步预算与所有记录的指标。失败保留 solver.log。',
              '复核：`python scripts/report_synthetic_suite.py --input benchmarks/synthetic-suite`。', '',
              '文件：[协议与来源](PROTOCOL.md)、[逐种子结果](results.csv)、[汇总](summary.csv)、[审计](audit.json)、[源码归档](source.zip)。']
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
