"""Readable Chinese overview of complete, already audited final report files."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
TASKS=['zdt1-n30','zdt2-n30','vlmop2-n2','dtlz2-n10-m2']
METHODS=['ls','tche','mgda','epo','pmgda','nsga2']


def render(quality_path,cost_path,output):
    quality_path=Path(quality_path);cost_path=Path(cost_path);output=Path(output)
    if not quality_path.exists() or not cost_path.exists():
        raise ValueError('完整结果表尚未生成；不制作部分结果概览')
    quality=json.loads(quality_path.read_text());cost=json.loads(cost_path.read_text())
    if quality['recorded']!=quality['planned'] or quality['planned']!=240:
        raise ValueError('240 项完整终态记录必需')
    if quality['protocol_digest']!=cost['protocol_digest'] or quality['source_result_sha256']!=cost['source_results']:
        raise ValueError('质量表与调用量表来源不一致')
    groups={(g['task'],g['method']):g for g in quality['groups']}
    if len(groups)!=len(quality['groups']) or set(groups)!={(t,m) for t in TASKS for m in METHODS}:
        raise ValueError('结果组缺失或重复')
    lines=['# LibMOON 第一轮完整合成性能对比','',
           '比较范围：4 个双目标测试问题 × 6 种方法 × 10 个独立评价种子，共 240 项。',
           '表格是同一统一版本中不同算法的比较，不是原版与新版的直接对比，也不是全部真实任务的结果。','',
           '每项预算为 16,016 个目标评价点。相同目标评价预算不代表相同梯度工作量、运行时间或总计算成本。',
           '下面列出均值 ± 样本标准差；完整 95% 区间及预先指定的配对差异见正式质量报告。',
           '缺少成功种子的组不显示主质量统计；不以其余成功种子的平均值代替。','']
    for metric,title in [('hv','HV：越大越好'),('igd_plus','IGD+：越小越好')]:
        lines += [f'## {title}','','| 方法 | ZDT1 | ZDT2 | VLMOP2 | DTLZ2 |','| --- | ---: | ---: | ---: | ---: |']
        for method in METHODS:
            values=[]
            for task in TASKS:
                group=groups[task,method];stats=group['quality']
                values.append(f"{stats[metric]['mean']:.6g} ± {stats[metric]['sample_std']:.3g}" if stats else f"不可用（成功 {group['completed']}/{group['planned']}）")
            lines.append('| '+method.upper()+' | '+' | '.join(values)+' |')
        lines += ['']
    completed=sum(g['completed'] for g in groups.values())
    lines += ['## 如何理解这张表','',f'实际成功运行：{completed}/240。',
              '- HV 同时反映前沿接近程度和覆盖情况；IGD+ 衡量相对参考前沿的差距。两项一起看。',
              '- 均值的细小差距不能直接称为显著优势，需要看种子波动与配对差异。',
              '- 梯度/辅助求解调用量另列，不能把这里的质量结果当作速度排名。',
              '- 本轮不能直接证明新版比 NeurIPS 发表版更强；新旧版本比较需要单独、可核对的版本身份。','',
              '## 完整结果入口','',f'- [质量及配对比较]({quality_path.with_name("README.md").resolve().as_posix()})',
              f'- [目标、梯度与辅助求解调用量]({cost_path.with_name("README.md").resolve().as_posix()})','']
    if quality.get('external_interruptions'):
        lines+=['存在用户确认的桌面更新中断：保留原始记录后同配置补跑，未按结果择优。中断丢失的计算量未知；调用量表仅覆盖有记录的尝试。','']
    lines += ['来源文件 SHA-256：',f'- quality: `{hashlib.sha256(quality_path.read_bytes()).hexdigest()}`',
              f'- cost: `{hashlib.sha256(cost_path.read_bytes()).hexdigest()}`','']
    if output.exists():raise FileExistsError('保留既有概览；使用新输出路径')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text('\n'.join(lines),encoding='utf-8')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quality',type=Path,default=ROOT/'reports/formal-synthetic-summary/summary.json')
    parser.add_argument('--cost',type=Path,default=ROOT/'reports/formal-synthetic-costs/costs.json')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/FORMAL_SYNTHETIC_OVERVIEW.md')
    args=parser.parse_args();print(render(args.quality,args.cost,args.output))
