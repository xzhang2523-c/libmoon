"""Independently validate saved device-pilot arrays and produce paired summaries."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vlmop1 import independent_metrics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_record(folder, config, fingerprint, identity):
    record = read(folder / 'result.json')
    assert [record[k] for k in ('method', 'scale', 'seed', 'device')] == identity
    assert record['config_sha256'] == fingerprint
    if record['status'] == 'failed':
        assert record.get('error')
        return record, None
    assert record['status'] == 'ok' and record['completed_steps'] == config['steps']
    assert record['observed_devices'] == [identity[-1]]
    assert np.isfinite(record['solve_seconds']) and record['solve_seconds'] > 0
    with np.load(folder / 'arrays.npz', allow_pickle=False) as source:
        raw = {key:source[key] for key in source.files}
    x, y = raw['x'], raw['y']
    count = config['psl_evaluation_points'] if identity[0] == 'psl_ls' else config['scales'][identity[1]][0]
    assert x.shape == (count, config['n_var']) and y.shape == (count, 2)
    assert np.isfinite(x).all() and np.max(np.abs(x)) <= 1.00001
    assert np.isfinite(y).all()
    shift = 1 / np.sqrt(config['n_var'])
    expected_y = np.column_stack((((x.astype(float) - shift)**2).sum(1),
                                  ((x.astype(float) + shift)**2).sum(1))) / 4
    np.testing.assert_allclose(y, expected_y, rtol=1e-5, atol=1e-6)
    metrics = independent_metrics(y, config['reference_points'], [1.1, 1.1])
    for key in metrics:
        np.testing.assert_allclose(record['metrics'][key], metrics[key], rtol=1e-10, atol=1e-12)
    assert hashlib.sha256(np.ascontiguousarray(raw['initial']).tobytes()).hexdigest() == record['initial_sha256']
    if identity[0] == 'psl_ls':
        assert raw['losses'].shape == (config['steps'],) and np.isfinite(raw['losses']).all()
    else:
        initial = np.random.default_rng(identity[2]).uniform(-1, 1, x.shape).astype(np.float32)
        np.testing.assert_array_equal(raw['initial'], initial)
    return record, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    output = args.input.resolve()
    config = read(output / 'config.json')
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with zipfile.ZipFile(output / 'source.zip') as archive:
        for name, expected in config['source_sha256'].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    pairs, summaries, outcomes = [], [], []
    for method in config['methods']:
        for scale in config['scales']:
            group = []
            for seed in config['seeds']:
                base = output / 'runs' / method / scale / f'seed-{seed}'
                cpu, ca = audit_record(base / 'cpu', config, fingerprint, [method, scale, seed, 'cpu'])
                gpu, ga = audit_record(base / 'cuda', config, fingerprint, [method, scale, seed, 'cuda'])
                outcomes.extend([cpu, gpu])
                pair = dict(method=method, scale=scale, seed=seed, cpu_status=cpu['status'], cuda_status=gpu['status'],
                            cpu_seconds=None, cuda_seconds=None, cpu_over_cuda=None,
                            cpu_workflow_seconds=None, cuda_workflow_seconds=None, workflow_cpu_over_cuda=None,
                            objective_max_abs_diff=None, hv_delta_cuda_minus_cpu=None, igd_delta_cuda_minus_cpu=None,
                            cpu_process_peak_rss_mib=None, cuda_process_peak_rss_mib=None,
                            cuda_peak_allocated_mib=None, cuda_peak_reserved_mib=None)
                if ca is not None and ga is not None:
                    np.testing.assert_array_equal(ca['initial'], ga['initial'])
                    np.testing.assert_array_equal(ca['preferences'], ga['preferences'])
                    pair.update(cpu_seconds=cpu['solve_seconds'], cuda_seconds=gpu['solve_seconds'],
                                cpu_over_cuda=cpu['solve_seconds']/gpu['solve_seconds'],
                                cpu_workflow_seconds=cpu['workflow_seconds'], cuda_workflow_seconds=gpu['workflow_seconds'],
                                workflow_cpu_over_cuda=cpu['workflow_seconds']/gpu['workflow_seconds'],
                                objective_max_abs_diff=float(np.max(np.abs(ca['y']-ga['y']))),
                                hv_delta_cuda_minus_cpu=gpu['metrics']['hv']-cpu['metrics']['hv'],
                                igd_delta_cuda_minus_cpu=gpu['metrics']['igd']-cpu['metrics']['igd'])
                    for label, record in (('cpu', cpu), ('cuda', gpu)):
                        value = record['memory']['process_lifetime_peak_rss_bytes']
                        pair[label+'_process_peak_rss_mib'] = value / 2**20 if value is not None else None
                    for kind in ('allocated', 'reserved'):
                        pair[f'cuda_peak_{kind}_mib'] = gpu['memory'][f'cuda_peak_{kind}_bytes']/2**20
                    group.append(pair)
                pairs.append(pair)
            row = dict(method=method, scale=scale, gradient_solutions=config['scales'][scale][0] if method != 'psl_ls' else None,
                       psl_batch=config['scales'][scale][1] if method == 'psl_ls' else None,
                       completed_pairs=len(group), expected_pairs=len(config['seeds']))
            for key in ('cpu_seconds', 'cuda_seconds', 'cpu_over_cuda', 'cpu_workflow_seconds',
                        'cuda_workflow_seconds', 'workflow_cpu_over_cuda', 'cuda_peak_allocated_mib',
                        'cpu_process_peak_rss_mib', 'cuda_process_peak_rss_mib'):
                row[key+'_median'] = float(np.median([p[key] for p in group])) if len(group) == len(config['seeds']) and all(p[key] is not None for p in group) else None
            row['objective_max_abs_diff'] = max((p['objective_max_abs_diff'] for p in group), default=None)
            row['max_abs_hv_delta'] = max((abs(p['hv_delta_cuda_minus_cpu']) for p in group), default=None)
            row['max_abs_igd_delta'] = max((abs(p['igd_delta_cuda_minus_cpu']) for p in group), default=None)
            ratios = [p['cpu_over_cuda'] for p in group]
            if len(group) != len(config['seeds']):
                row['timing_choice'] = 'incomplete'
            elif min(ratios) > 1.05 and np.median(ratios) > 1.2:
                row['timing_choice'] = 'cuda'
            elif max(ratios) < 0.95 and np.median(ratios) < 1/1.2:
                row['timing_choice'] = 'cpu'
            else:
                row['timing_choice'] = 'inconclusive'
            summaries.append(row)
    write_csv(output / 'pairs.csv', pairs)
    write_csv(output / 'summary.csv', summaries)
    audit = dict(config_sha256=fingerprint, planned=len(config['methods'])*len(config['scales'])*len(config['seeds'])*2,
                 recorded=len(outcomes), successful=sum(r['status']=='ok' for r in outcomes),
                 failed=sum(r['status']=='failed' for r in outcomes), missing=0, audit_passed=True,
                 source_archive_and_current_match=True, paired_initializations_match=True)
    (output / 'audit.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    lines = ['# CPU / GPU 同环境设备试验', '',
             f"结果：{audit['recorded']}/{audit['planned']} 次记录，{audit['successful']} 成功、{audit['failed']} 失败；独立审计通过。", '',
             f"每次 {config['steps']} 步，独立预热 {config['warmup_steps']} 步后重新初始化；seeds={config['seeds']}。",
             f"环境：Torch {config['runtime']['versions']['torch']}；{config['runtime']['gpu']}；CPU Torch 线程数 {config['threads']}。", '',
             '本轮是短预算设备选择试验，不是完整收敛或算法排名。每个运行在独立进程串行执行，CPU/GPU 顺序交替。',
             '训练精度 float32；确定性算法开启，TF32 关闭；CPU/GPU 初值和偏好逐项相同。PSL 初始化模型参数也逐项相同。',
             '梯度方法关闭可选历史记录；PSL 保留公共接口的 loss 记录。CPU 求解器、内部同步及数据传递均包含在 solve 时间中。',
             '构造和外部指标计算不计入 solve 时间；GPU 计时边界同步。内存列含义见下方。', '',
             'pairs.csv 另含 workflow 时间：从输入/模型构造到最终决策和目标输出，包含初始化、传输与最终预测，不含模块导入、独立指标或文件写入。', '',
             '| 方法 | 规模 | CPU 秒（中位数） | GPU 秒（中位数） | CPU/GPU 耗时比 | 最大目标差 | 耗时建议 |',
             '| --- | --- | ---: | ---: | ---: | ---: | --- |']
    for row in summaries:
        if row['cpu_over_cuda_median'] is None:
            lines.append(f"| {row['method']} | {row['scale']} | — | — | — | — | incomplete |")
        else:
            lines.append(f"| {row['method']} | {row['scale']} | {row['cpu_seconds_median']:.4f} | {row['cuda_seconds_median']:.4f} | {row['cpu_over_cuda_median']:.3f} | {row['objective_max_abs_diff']:.3g} | {row['timing_choice']} |")
    lines += ['', 'CPU/GPU 耗时比大于 1 表示 GPU 更快。建议要求中位数至少相差 20%，且全部种子的方向一致、至少相差 5%；这是工程选择阈值，不是显著性检验。',
              '梯度方法 small/medium/large 对应 32/128/512 个解；PSL 对应 batch 32/256/2048，固定评估 32 个偏好。',
              'VLMOP1 固定为 10 维。不同方法或不同 batch 的指标不能用于此处的公平算法排名。', '',
              '内存：CPU/CUDA process peak RSS 是操作系统报告的整个进程生命周期峰值，包含导入和预热；不等于求解器额外内存。',
              'CUDA allocated/reserved 是清理预热缓存、重置峰值后的 PyTorch 分配器峰值，包含正式构造、求解和最终预测；不包含全部驱动内存。',
              'CPU 使用一个 Torch 线程，因此结果不代表经过多线程调优的 CPU 上限；笔记本热状态和共享桌面负载仍可能影响计时。',
              '指标和目标差异用于定位数值行为，不预设 CPU/GPU 逐位相同。只有配对初值一致、独立目标重算通过的结果才进入汇总。', '',
              '文件：[配对原始数值](pairs.csv)、[汇总及内存](summary.csv)、[独立审计](audit.json)、[冻结配置](config.json)、[源码归档](source.zip)。',
              '每次 result.json 保存耗时、设备见证、内存、指标及错误；arrays.npz 保存初值、偏好、最终决策/目标和 PSL loss。', '',
              '复核：`python scripts/report_devices.py --input benchmarks/device-pilot`。']
    (output / 'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
