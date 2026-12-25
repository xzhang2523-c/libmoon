"""Recompute comparison CSV errors from archived input/output arrays."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'benchmarks/torchjd-mgda'
    protocol=json.loads((out/'protocol.json').read_text())
    audit=json.loads((out/'audit.json').read_text())
    with (out/'results.csv').open(encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==audit['case_count']*8
    with np.load(out/'arrays.npz',allow_pickle=False) as arrays:
        indices={name:i for i,name in enumerate(arrays['labels'])}
        assert len(indices)==audit['case_count']
        for row in rows:
            i=indices[row['case']];dtype=row['dtype']
            j=arrays['jacobians'][i].astype(dtype).astype(np.float64)
            # Project the origin onto the segment with endpoint clipping.
            a,b=j;v=b-a;denom=v@v
            t=0 if denom==0 else np.clip(-(a@v)/denom,0,1)
            ref=a+t*v
            value=arrays[f"{row['device']}_{dtype}_{row['method']}"][i]
            scale=max(float(np.linalg.norm(j)),1e-30)
            error=np.linalg.norm(value-ref)/scale
            gap=(value@value-ref@ref)/scale**2
            np.testing.assert_allclose(error,float(row['normalized_direction_error']),rtol=1e-6,atol=1e-14)
            np.testing.assert_allclose(gap,float(row['normalized_objective_gap']),rtol=1e-6,atol=1e-14)
        paired={}
        for dtype in ['float32','float64']:
            j=arrays['jacobians'].astype(dtype).astype(np.float64)
            scale=np.maximum(np.linalg.norm(j,axis=(1,2)),1e-30)
            for method in ['libmoon','torchjd']:
                error=np.linalg.norm(arrays[f'cpu_{dtype}_{method}']-arrays[f'cuda_{dtype}_{method}'],axis=1)/scale
                paired[f'{method}_{dtype}']=float(error.max())
    lines=['# TorchJD 0.17.0 与 LibMOON 的二目标 MGDA 聚合对照','',
        '完成 1598 个相同 Jacobian × CPU/CUDA × float32/float64 × 两个实现，共 12784 个聚合输出。',
        '输入为四个问题、五个种子的初始/最终 Jacobian（1280 个），以及随机和退化/尺度测试（318 个）。',
        'TorchJD 固定 epsilon=0.001、max_iters=100；直接从已验证 SHA256 的 wheel 加载，未改变主环境依赖。', '',
        '| 设备 | 精度 | 实现 | 最大归一化方向误差 | 最大归一化平方范数差绝对值 | 超阈值数 |',
        '| --- | --- | --- | ---: | ---: | ---: |']
    for row in audit['summary']:
        lines.append(f"| {row['device']} | {row['dtype']} | {row['method']} | {row['max_direction_error']:.3e} | {row['max_abs_objective_gap']:.3e} | {row['above_threshold']} |")
    lines += ['', '误差按输入 Jacobian 的 Frobenius 范数归一化；平方范数差按其平方归一化。阈值在运行前固定：float32 为 1e-5，float64 为 1e-10。',
        '独立 float64 参考基于实际输入精度舍入后的矩阵，以线段上最小范数点计算。报告脚本从保存数组重新计算 CSV 中全部误差。', '',
        '## 可支持的结论','',
        '本轮所测二目标输入上，两套实现均在指定误差阈值内。非唯一权重无需相同；核对的是聚合方向与最小范数目标。',
        '本轮没有计时排名、端到端优化质量比较或三目标及以上测试。不能将二目标近似一致推广为所有维度/精度上的等价，也不能把末位差异作为某实现更优的证据。',
        '浮点边界、相反/相同/零梯度及统一尺度变化已包含，但没有穷尽任意病态输入。实际外部调用为逐矩阵接口。', '',
        'CPU/CUDA 最大配对归一化方向差：`'+json.dumps(paired)+'`。', '',
        '## 复现与来源','',
        '`python scripts/compare_torchjd_mgda.py` 后运行 `python scripts/report_torchjd_mgda.py`。需要 CUDA 主环境与已归档 wheel；不自动降级为 CPU。',
        '正式 wheel SHA256：`'+protocol['wheel_sha256']+'`。依赖要求来自 wheel METADATA：Python>=3.10、Torch>=2.3.0；本轮 Torch '+protocol['torch']+'。',
        '[官方 MGDA 接口](https://torchjd.org/stable/docs/aggregation/mgda/)；[固定版本发布元数据](https://pypi.org/pypi/torchjd/0.17.0/json)。网页核对日期 2026-09-26，实际算法以归档 wheel 内源码为准。',
        '文件：protocol.json、results.csv、arrays.npz、audit.json、report-audit.json、artifacts/torchjd-0.17.0-py3-none-any.whl、source.zip。']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'report-audit.json').write_text(json.dumps(dict(recomputed_outputs=len(rows),passed=True,cpu_cuda_max_normalized_difference=paired),indent=2)+'\n')
    print(json.dumps(paired,indent=2))


if __name__=='__main__':
    main()
