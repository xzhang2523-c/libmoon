"""Audit paired optimization evidence and report observed trajectory differences."""
from pathlib import Path
import sys
import json
import csv
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.synthetic_suite import objectives, reference_front, independent_metrics, PROBLEMS


def main():
    out=ROOT/'benchmarks/torchjd-optimization'
    protocol=json.loads((out/'protocol.json').read_text())
    digest=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    for name,h in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    assert hashlib.sha256((ROOT/'scripts/compare_torchjd_optimization.py').read_bytes()).hexdigest()==protocol['script_sha256']
    pairs=[];failures=[];records=[]
    for name in protocol['problems']:
        for seed in protocol['seeds']:
            values={}
            baseline=ROOT/'benchmarks/synthetic-suite/runs'/name/'grad_mgdaub'/f'seed-{seed}'/'arrays.npz'
            with np.load(baseline) as archive:
                old={k:archive[k] for k in archive.files}
            for method in ['libmoon','torchjd']:
                folder=out/'runs'/name/f'seed-{seed}'/method
                record=json.loads((folder/'result.json').read_text())
                assert record['protocol_digest']==digest
                assert (record['problem'],record['seed'],record['implementation'])==(name,seed,method)
                records.append(record)
                if record['status']=='failed':
                    assert record['error'] and (folder/'error.log').is_file()
                    failures.append(record);continue
                assert record['status']=='ok' and record['steps']==500
                with np.load(folder/'arrays.npz') as archive:
                    raw={k:archive[k] for k in archive.files}
                x,y,history=raw['x'],raw['y'],raw['objective_history']
                assert x.shape==(32,PROBLEMS[name]['n_var']) and y.shape==(32,2) and history.shape==(500,32,2)
                assert np.isfinite(x).all() and np.isfinite(history).all()
                assert (x>=PROBLEMS[name]['lower']).all() and (x<=PROBLEMS[name]['upper']).all()
                np.testing.assert_allclose(y,objectives(name,x),rtol=1e-5,atol=1e-6)
                np.testing.assert_array_equal(history[-1],y)
                for key in ['initial','preferences']:np.testing.assert_array_equal(raw[key],old[key])
                if method=='libmoon':
                    np.testing.assert_array_equal(x,old['x'])
                    np.testing.assert_array_equal(history,old['objective_history'])
                metrics=independent_metrics(y,reference_front(name))
                for key,v in metrics.items():np.testing.assert_allclose(v,record['metrics'][key],rtol=1e-12,atol=1e-12)
                assert [p['step'] for p in record['checkpoints']]==list(range(50,501,50))
                for checkpoint in record['checkpoints']:
                    expected=independent_metrics(history[checkpoint['step']-1],reference_front(name))
                    for key,v in expected.items():np.testing.assert_allclose(v,checkpoint[key],rtol=1e-12,atol=1e-12)
                values[method]=(raw,metrics)
            if len(values)==2:
                native,a=values['libmoon'];external,b=values['torchjd']
                row=dict(problem=name,seed=seed,max_x_difference=float(np.abs(native['x']-external['x']).max()),
                    max_y_difference=float(np.abs(native['y']-external['y']).max()),
                    max_history_difference=float(np.abs(native['objective_history']-external['objective_history']).max()))
                for metric in ['hv','igd','gd']:
                    row['libmoon_'+metric]=a[metric];row['torchjd_'+metric]=b[metric]
                    row['delta_'+metric]=b[metric]-a[metric]
                pairs.append(row)
    if pairs:
        with (out/'pairs.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    audit=dict(planned=40,recorded=len(records),successful=sum(r['status']=='ok' for r in records),
        failed=len(failures),complete_pairs=len(pairs),evidence_checks_passed=True,
        native_baselines_bitwise_reproduced=sum(r['status']=='ok' and r['implementation']=='libmoon' for r in records))
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    lines=['# TorchJD 与 LibMOON：相同优化循环的 MGDA 对照','',
        f"40 个预定运行中 {audit['recorded']} 个有记录、{audit['successful']} 成功、{audit['failed']} 失败；{len(pairs)} 个完整配对。",
        f"{audit['native_baselines_bitwise_reproduced']} 次原生运行逐位复现原基准的最终参数及全部 500 步目标历史。独立证据审计通过。",'',
        '固定四个问题、seeds 0–4、500 步、32 个解、CPU float32、单线程 Torch 2.6.0+cu124、Adam lr=0.01。',
        '使用完全相同的 GradBaseSolver、加权目标反向传播、初值、偏好与边界投影，仅将权重求解替换为 TorchJD 0.17.0 官方 MGDA.weighting(J)。epsilon=0.001、max_iters=100。',
        '适配器使用官方组合接口，并在训练前验证 weighting(J) @ J 与官方 MGDA(J) 完全一致；没有自行重写其 Gramian 构造或 Frank–Wolfe 算法。','',
        '| 问题 | 配对数 | 最大最终 x 差 | 最大最终 y 差 | 最大历史 y 差 | 最大绝对 HV 差 | 最大绝对 IGD 差 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in protocol['problems']:
        group=[r for r in pairs if r['problem']==name]
        if group:
            vals=[max(abs(r[key]) for r in group) for key in ['max_x_difference','max_y_difference','max_history_difference','delta_hv','delta_igd']]
            lines.append('| '+name+' | '+str(len(group))+' | '+' | '.join(f'{v:.6e}' for v in vals)+' |')
    lines += ['', '差值是五个配对种子中的最大值；不进行显著性检验，也不将非零差异自动判为实现错误。逐种子的原始指标与有符号差值见 pairs.csv。',
        '## 证据边界','',
        '相同初值与循环控制了主要实现因素；两种聚合计算仍有浮点误差，可能在非线性优化轨迹中放大。聚合误差很小不保证最终参数逐位一致。',
        '本轮仅对相同 MGDA 数学目标的两种实现做二目标数值/质量比较，不是多算法优劣排名。没有计时或速度结论，未覆盖 GPU 端到端循环、三目标、网络任务。',
        '保持原基准不变；TorchJD 结果不替换原表格。失败记录保留，完整配对之外不估算差异。', '',
        '复现：`python scripts/compare_torchjd_optimization.py`；审计：`python scripts/report_torchjd_optimization.py`。',
        '归档：protocol.json、runs/、pairs.csv、audit.json、source.zip、manifest-sha256.json。固定 wheel 位于相邻 torchjd-mgda/artifacts/，其 SHA256 写入协议。']
    for r in failures:lines.append(f"- {r['problem']} seed {r['seed']} {r['implementation']}: {r['error']}")
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
