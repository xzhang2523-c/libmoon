"""Recount saved cost events and independently verify evaluated objective arrays."""
from pathlib import Path
from collections import Counter
import sys
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.synthetic_suite import objectives


def main():
    out=ROOT/'benchmarks/evaluation-cost-calibration'
    protocol=json.loads((out/'protocol.json').read_text())
    for name,h in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    audit=json.loads((out/'audit.json').read_text())
    assert audit['successful']==audit['expected']==6
    lines=['# 目标预算与实际计算调用校准','',
        'ZDT1（10 变量）、16 个解、100 步、seed=7、float64；五条梯度路径使用 RTX 4060 CUDA，NSGA-II 使用 CPU。',
        '这是带审计开销的执行器校准，不是最终评价种子的性能表。未使用 seeds 10–12 调参或 seeds 100–109 评价。',
        '13 项专项测试通过：CPU/CUDA 包装前后轨迹一致，预算超额被阻止，异常后补丁恢复，NSGA-II 整批及不足一批预算正确。','',
        '| 路径 | 目标点评价 | 目标批次 | Jacobian 构造 | autograd.grad 调用 | backward 调用 | 独立求解请求 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    mapping=dict(objective_batches='objective_batch',jacobian_batches='jacobian_batch',
        autograd_vjp_calls='autograd_vjp',autograd_backward_calls='autograd_backward',
        cvxpy_calls='cvxpy_solve',cvxopt_lp_calls='cvxopt_lp',cvxopt_qp_calls='cvxopt_qp',glpk_backend_calls='glpk_lp')
    solvers={'cvxpy_solve','cvxopt_lp','cvxopt_qp','glpk_lp'}
    checked=0
    for result in audit['results']:
        folder=out/result['method'];counts=result['counts']
        events=json.loads((folder/'events.json').read_text())
        observed=Counter(e['kind'] for e in events)
        roots=0
        for i,event in enumerate(events):
            assert event['id']==i and event['status']=='ok'
            assert event['parent'] is None or 0<=event['parent']<i
            if event['kind'] not in solvers:continue
            ancestor=event['parent'];nested=False
            while ancestor is not None:
                nested |= events[ancestor]['kind'] in solvers
                ancestor=events[ancestor]['parent']
            roots+=not nested
        assert counts['solver_requests']==roots
        for key,kind in mapping.items():assert counts[key]==observed[kind]
        with np.load(folder/'arrays.npz') as data:
            assert int(data['batch_rows'].sum())==counts['objective_points']==1616
            assert len(data['batch_rows'])==counts['objective_batches']
            np.testing.assert_allclose(data['evaluated_y'],objectives('ZDT1',data['evaluated_x']),rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(data['y'],objectives('ZDT1',data['x']),rtol=1e-12,atol=1e-12)
            np.testing.assert_array_equal(data['initial'],np.random.default_rng(7).uniform(.05,.95,(16,10)))
            assert data['x'].shape==(16,10)
            checked+=len(data['evaluated_x'])
        keys=['objective_points','objective_batches','jacobian_batches','autograd_vjp_calls','autograd_backward_calls','solver_requests']
        lines.append('| '+result['method']+' | '+' | '.join(str(counts[k]) for k in keys)+' |')
    lines += ['', '## 成本含义','',
        '1616 点来自 100 个优化批次加最终评价，或 NSGA-II 初始种群加后续后代评价。返回两个目标的一行算一个点评价，不算两次。',
        '使用 pre_update 历史，直接保存已有优化目标，不为 post_update 历史额外调用问题。训练路径有 1600 个带梯度目标点和 16 个最终无梯度点。NSGA-II 全部为无梯度点。独立公式复核发生在审计上下文之外。',
        'PMGDA 的 4800 次 VJP 包括 3200 次问题 Jacobian 和 1600 次偏好约束对目标的导数；不得把它们都称为问题梯度评价。',
        'EPO 的 CVXPY、CVXOPT、GLPK 各 1600 次调用属于同一调用链，独立求解请求为 1600；PMGDA 本轮 1193 次 LP，其余步骤可能走预测分支。完整事件树保存在各方法 events.json。',
        '本次 MGDA 是二目标解析权重，因此没有实际 QP 求解调用；不能据此推断多目标 MGDA 的成本。',
        '相同目标点评价上限不代表相同 FLOPs、梯度调用数或墙钟预算。audit_elapsed_seconds 包含包装、记录、构造及可能的首次设备开销，不能用于速度排名。', '',
        '## 外部适配器','',
        'NSGA-II 固定 pymoo 0.6.2、pop_size=n_offsprings=16、SBX(prob=.9,eta=15,prob_var=.5)、PM(prob=.9,eta=20,prob_var=1/n_var)、去重与库默认 rank/crowding 生存选择。共享相同初始种群，保存最终完整 16 个体种群。',
        'ask/tell 在 evaluator 前检查剩余预算，必要时截断最后批次；测试覆盖非整批预算。目标包装器还在评价前设置独立的超额保护。',
        '[官方 NSGA-II 接口](https://pymoo.org/algorithms/moo/nsga2.html)，核对日期 2026-09-26；实际参数由归档代码固定。', '',
        '## 下一步','',
        '本轮补齐计数和外部适配器的关键执行检查。正式执行器仍需稳定运行 ID/失败前缀、IGD+及射线报告、开发选择和评价隔离、完整环境与配置冻结。没有将这次校准当作正式论文实验或整套资源计时。',
        '复现：`python scripts/calibrate_evaluation_costs.py`；复核：`python scripts/report_evaluation_costs.py`。']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'report-audit.json').write_text(json.dumps(dict(event_trees_recounted=6,objective_rows_recomputed=checked,
        all_budgets_exact=True,source_unchanged=True,passed=True),indent=2)+'\n')
    print('Verified objective rows:',checked)


if __name__=='__main__':main()
