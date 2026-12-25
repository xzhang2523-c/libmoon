"""Summarize the completed six-run optimizer trace diagnostic."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    output=ROOT/'benchmarks/zdt-adam-trace'
    audit=json.loads((output/'audit.json').read_text())
    assert len(audit['results'])==6
    lines=['# ZDT 上 MGDA-UB 的 Adam 轨迹诊断','',
        '固定 ZDT1/2/3、seeds 0/1，原配置连续执行 2000 步。每次前 500 步的目标历史及第 500 步参数与原基准逐位一致。',
        '保存每步参数、梯度、MGDA 权重、Adam 一阶/二阶矩和未投影更新；独立核对矩递推、更新公式、投影与目标值。',
        '原来的 500 步基准不变。本轮仅诊断预算延长与轨迹，不替代五种子的算法性能比较。','',
        '| 问题 | 种子 | 500 步可被尾部见证支配的解 | 2000 步 | 全部尾部首次到下界的步数 | IGD 500 → 2000 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in audit['results']:
        with np.load(output/f"{row['problem']}-seed-{row['seed']}.npz") as data:
            post=data['post_x']
            reached=np.flatnonzero(np.all(post[:,:,1:]==np.float32(1e-5),axis=(1,2)))
            first=int(reached[0]+1) if len(reached) else '未达到'
        a,b=row['checkpoints']['500'],row['checkpoints']['2000']
        lines.append(f"| {row['problem']} | {row['seed']} | {a['dominated_by_tail_witness']} | {b['dominated_by_tail_witness']} | {first} | {a['igd']:.6f} → {b['igd']:.6f} |")
    error=max(r['max_independent_adam_update_error'] for r in audit['results'])
    lines += ['',f'六次运行的独立 Adam 更新复算最大绝对误差为 {error:.3e}。', '',
        '## 解释与边界','',
        '若表中预算延长后尾部支配见证消失，说明所测轨迹的 500 步尾部残差可随继续迭代消除。它不能单独证明 Adam 是造成慢收敛的唯一原因；没有开展重置矩或替换优化器的因果对照。',
        '若 IGD 不变且解仍集中于端点，则增加预算未修复覆盖问题。指标在本轮基于独立 float64 目标公式计算，可能与原 float32 目标上的报告有末位差异。',
        'MGDA 的第二目标组合权重、尾部梯度、历史二阶矩、实际尾部位移见 audit.json 的 100/500/1000/2000 步检查点。已到边界的坐标也包含在均值内，不能将该均值直接当作未收敛坐标的有效学习率。',
        '目标历史逐步一致和优化器更新复算支持轨迹记录的忠实性，不构成新的全局收敛定理或跨问题优势结论。', '',
        '## 对软件扩充的决定','',
        '保留 MGDA 原公式与原基准。用户文档分别说明驻点、支配残差和覆盖指标；不建议以不断增加步数来解决缺少覆盖机制的问题。后续扩大任务时保留这些诊断，并转向外部对照和应用流程证据。', '',
        '复算：`python scripts/trace_zdt_adam.py`；汇总：`python scripts/report_zdt_adam.py`。',
        '文件：protocol.json、audit.json、六个逐步数组 NPZ、source.zip、manifest-sha256.json。']
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:15]))


if __name__=='__main__':
    main()
