"""Audit and summarize the bounded DTLZ convergence diagnostic."""
from pathlib import Path
import json,hashlib,csv,collections
import numpy as np
from pymoo.problems import get_problem
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'benchmarks/dtlz-convergence-diagnostic-20260929-r1'
OUT=ROOT/'reports/dtlz-convergence-diagnostic-20260929'
OLD=ROOT/'benchmarks/many-objective-dtlz-repair-20260929'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert read(RUN/'ACTIVE_RUN.json')['status']=='completed'
 protocol=read(RUN/'protocol.json')
 for name,digest in protocol['source_sha256'].items():assert sha(RUN/name)==digest
 for entry in read(RUN/'input-bindings.json'):assert sha(Path(entry['path']))==entry['sha256']
 with (RUN/'trajectory-metrics.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
 assert len(rows)==32
 evidence=[]
 for index,job in enumerate(protocol['jobs']):
  folder=RUN/'runs'/f'{index+1:02d}';record=read(folder/'result.json');assert record['status']=='completed' and record['job']==job and record['completed_updates']==2000
  assert sha(folder/'trajectory.npz')==record['arrays_sha256']
  with np.load(folder/'trajectory.npz') as data:
   ref=np.load(RUN/f"reference-{job['problem']}-3.npy");oracle=get_problem(job['problem'],n_var=12,n_obj=3)
   for step in [0,500,1000,2000]:
    x=data[f'x_{step}'];y=data[f'y_{step}'];np.testing.assert_allclose(y,oracle.evaluate(x.astype(float)),rtol=2e-5,atol=2e-6)
    tail=x.astype(float)[:,2:]-.5;g=100*(tail**2+2*np.sin(10*np.pi*tail)**2).sum(1)
    match=[r for r in rows if all(str(job[k])==r[k] for k in ['problem','method','initialization']) and int(r['update'])==step];assert len(match)==1
    row=match[0];np.testing.assert_allclose([HV(ref_point=np.full(3,1.1))(y.astype(float)),IGDPlus(ref)(y.astype(float)),np.median(g)],[float(row['hv']),float(row['igd_plus']),float(row['g_median'])],rtol=1e-10,atol=1e-12)
  evidence.append(dict(job=job,result_sha256=sha(folder/'result.json'),arrays_sha256=record['arrays_sha256']))
 # The failed first attempt was an observer-counting error, not a changed training run.
 with np.load(ROOT/'benchmarks/dtlz-convergence-diagnostic-20260929/runs/01/trajectory.npz') as old,np.load(RUN/'runs/01/trajectory.npz') as new:
  assert set(old.files)==set(new.files)
  for name in old.files:np.testing.assert_array_equal(old[name],new[name])
 with (RUN/'existing-endpoint-diagnostics.csv').open(encoding='utf-8') as f:offline=list(csv.DictReader(f))
 aggregates=[]
 for method in ('ls','tche','mgda_candidate','mgda_current'):
  rs=[r for r in offline if r['method']==method];a=dict(method=method,successful_runs=len(rs))
  for field,func in [('g_min',np.min),('g_median',np.median),('g_derivative_abs_max',np.median),('counterfactual_hv',np.median)]:a[field]=float(func([float(r[field]) for r in rs]))
  aggregates.append(a)
 OUT.mkdir(exist_ok=False)
 for name in ['trajectory-metrics.csv','existing-endpoint-diagnostics.csv','protocol.json']:(OUT/name).write_bytes((RUN/name).read_bytes())
 summary=dict(scope='8 single-seed diagnostic runs, not final method ranking',gpu_runs=8,passed=8,existing_endpoints=110,source_files_verified=len(protocol['source_sha256']),original_500_exact_match_runs=4,instrumentation_retry_exact_trajectory_match=True,endpoint_summary=aggregates,evidence=evidence)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
 lines=['# DTLZ1/3 收敛诊断（2026-09-29）','', '本轮检查110份已有终点，并完成8次CUDA诊断。结论范围是LS、Tche的三目标单种子对照；不据此替MGDA下结论，也不作为正式性能排名。','', '## 诊断设置','', 'DTLZ1/3 × LS/Tche × 原始/中心区域初始化；每组32个解、seed=200、学习率0.003、Adam、float32，连续2000次更新。记录0、500、1000、2000步，中途不重置Adam。四条原始初始化轨迹在500步时与此前实验逐元素相同。中心对照仅把尾部变量放到0.5±0.02范围，前部变量和偏好不变；它利用了已知问题结构，仅用于诊断。','', 'DTLZ的g项表示偏离最优前沿的距离惩罚，g=0对应尾部变量均为0.5。DTLZ1/3的周期项带来多个局部极小值。下面同时看g、HV和IGD+，不把运行成功当作收敛。','', '| 问题 | 方法 | 初始化 | g中位数 500→2000 | HV 500→2000 ↑ | IGD+ 500→2000 ↓ |','|---|---|---|---:|---:|---:|']
 for job in protocol['jobs']:
  rs=[r for r in rows if all(r[k]==job[k] for k in ['problem','method','initialization'])];at={int(r['update']):r for r in rs}
  def pair(key):return f"{float(at[500][key]):.6g} → {float(at[2000][key]):.6g}"
  lines.append(f"| {job['problem']} | {job['method']} | {job['initialization']} | {pair('g_median')} | {pair('hv')} | {pair('igd_plus')} |")
 lines+=['','## 已有结果中的线索','', '| 方法 | 成功记录数 | 所有记录最小g | 各记录g中位数的中位数 | 各记录最大尾部梯度绝对值的中位数 |','|---|---:|---:|---:|---:|']
 for a in aggregates:lines.append(f"| {a['method']} | {a['successful_runs']} | {a['g_min']:.6g} | {a['g_median']:.6g} | {a['g_derivative_abs_max']:.6g} |")
 lines+=['','反事实表还把每份已有解的尾部直接设为0.5、保持前部不变，重新计算HV和IGD+；这是定位距离项影响的分析，不是优化器取得的成绩。详见CSV中的counterfactual字段。','', '## 证据与边界','', '逐份检查快照哈希、8份轨迹归档、pymoo双精度目标复算以及HV/IGD+/g复算；4条原始轨迹匹配旧500步结果。首轮观察器误计最后一次无梯度复算，导致计数断言失败，原始文件保留；修正观察器后，同一配置的全部保存数组逐元素一致。没有改变算法或按结果择优。','', '当前只覆盖一个种子、一个学习率和三目标LS/Tche。MGDA原终点梯度残差较大，其停滞原因需要单独检查；不能把LS/Tche的诊断推广到所有算法。下一步应据此决定测试题用途与正式预算，不通过改变初始化或放大HV参考点美化原表。','', '[逐检查点结果](trajectory-metrics.csv) · [110份已有终点与反事实](existing-endpoint-diagnostics.csv) · [冻结协议](protocol.json) · [审计记录](summary.json)']
 (OUT/'README.md').write_text(('\n'.join(lines)+'\n').replace('## 已有结果中的线索', '## 本轮结论与下一步\n\n四条原始初始化轨迹的g中位数从500到2000步都维持在约63.4678，HV始终为0；四条中心区域初始化轨迹在500步已达到g=0且HV为正。结合已有LS/Tche终点的小梯度，这支持这些配置停在非全局的局部极小值附近，而不是简单缺少500到2000步的训练预算。结论限于本轮条件，不排除其他优化设置产生不同结果。\n\n达到g=0也不等于解集分布理想：中心初始化的LS在DTLZ1/3上从500到2000步的IGD+均变差，说明距离前沿和覆盖质量要分别评估。不能直接把预算翻四倍视为性能修复。\n\n下一步先针对MGDA进行单独的轨迹诊断，再固定正式多目标实验协议。DTLZ1/3当前保留为多峰困难测试及真实负面结果；不能删除、换初始化后冒充原协议，或只放大HV参考点掩盖收敛问题。DTLZ2/4等其他问题需要按同一证据标准审计后，才用于跨算法正式排名。\n\n'+'## 已有结果中的线索'),encoding='utf-8')
 print(json.dumps({k:v for k,v in summary.items() if k!='evidence'},indent=2))
if __name__=='__main__':main()
