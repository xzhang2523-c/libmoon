"""Offline final-table generation after raw-file checks and CPU prediction/metric replay."""
import argparse
from pathlib import Path

from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.run_formal_evaluation import execution_lock, verify_hashes
from scripts.run_tabular_development import ROOT, load_data, read, sha
from scripts.run_tabular_evaluation import DEFAULT, test_loader
from scripts.tabular_final_pipeline import execute_selected_trial
from scripts.tabular_final_statistics import summarize
from scripts.tabular_test_evaluation import audit_test
from scripts.tabular_cost_accounting import summarize_costs


def report(evaluation,output):
    evaluation=Path(evaluation);output=Path(output)
    if output.exists():raise FileExistsError('Preserve existing statistical report')
    with execution_lock(evaluation):
        frozen=read(evaluation/'freeze.json')
        if sha(evaluation/'protocol.json')!=frozen['protocol_sha256'] or sha(evaluation/'source.zip')!=frozen['source_zip_sha256']:
            raise ValueError('Final frozen identity changed')
        protocol=read(evaluation/'protocol.json');plan=protocol['plan'];config=plan['config'];pd=digest(protocol)
        verify_hashes(ROOT,protocol['source_sha256'])
        if digest({k:v for k,v in plan.items() if k!='preparation_digest'})!=plan['preparation_digest']:
            raise ValueError('Preparation identity mismatch')
        completion=read(evaluation/'completion.json');active=read(evaluation/'ACTIVE_RUN.json')
        if active['status']!='completed' or active['protocol_digest']!=pd or completion['protocol_digest']!=pd:
            raise ValueError('Final grid has not completed')
        ids={j['job_id'] for j in plan['jobs']}
        if len(ids)!=len(plan['jobs']) or set(completion['result_sha256'])!=ids or {p.name for p in (evaluation/'runs').iterdir()}!=ids:
            raise ValueError('Final grid coverage differs')
        records=[];audits=[];data={};cost_records=[]
        for job in plan['jobs']:
            folder=evaluation/'runs'/job['job_id'];path=folder/'result.json'
            if sha(path)!=completion['result_sha256'][job['job_id']]:raise ValueError('Completed result changed')
            if job['status']=='development_failed':
                result=read(path)
                expected=dict(job_id=job['job_id'],protocol_digest=pd,status='development_failed',test_metrics=None,test_predictions_executed=False)
                if result!=expected or {p.name for p in folder.iterdir()}!={'result.json'}:raise ValueError('Blocked job differs')
            else:
                name=job['dataset']
                if name not in data:data[name]=load_data(protocol,name)
                train,val=data[name]
                # A terminal result was required above; this call can only validate cached evidence.
                def forbidden():raise AssertionError('Report must not initiate test scoring')
                result=execute_selected_trial(plan,job['job_id'],folder,train=train,validation=val,load_test=forbidden,
                       expected_test_identity=protocol['data_preflight']['datasets'][name]['splits']['test']['identity'],
                       protocol_digest=pd,device=config['device'])
                if result['status']=='completed':
                    test=test_loader(protocol,name)
                    prefs=[[p,1-p] for p in config['preference_first_coordinates']]
                    audit=audit_test(folder/'test',folder/'training'/f'epoch-{job["epochs"]:03d}'/'checkpoint',test=test,
                        expected_test_identity=protocol['data_preflight']['datasets'][name]['splits']['test']['identity'],
                        expected_protocol_digest=pd,expected_data_identity=result['data_identity'],
                        expected_training=dict(seed=job['seed'],epoch_completed=job['epochs'],batch_size=config['batch_size'],
                                               scheme=job['scheme'],preferences=prefs,learning_rate=job['learning_rate']),
                        evaluation_seeds=config['evaluation_seeds'],device='cpu',portable=True)
                    audits.append(dict(job_id=job['job_id'],audit=audit))
            records.append(dict(dataset=job['dataset'],scheme=job['scheme'],seed=job['seed'],
                                status=result['status'],test_metrics=result['test_metrics']))
            trained_cost = read(folder/'training/result.json') if job['status']!='development_failed' else {}
            cost_records.append(dict(trained_cost, phase='evaluation',dataset=job['dataset'],
                                     scheme=job['scheme'],status=result['status']))
        interruptions=[]
        for ledger in sorted((evaluation/'interruptions').rglob('external-interruption.json')):
            entry=read(ledger);verify_hashes(ledger.parent,entry['available_files_sha256'])
            if entry['protocol_digest']!=pd or entry['job_id'] not in ids:raise ValueError('Interruption identity differs')
            interruptions.append(dict(path=ledger.relative_to(evaluation).as_posix(),sha256=sha(ledger),
                                      unrecorded_interrupted_work='unknown'))
        result=summarize(records,config)
        result.update(protocol_digest=pd,result_sha256=completion['result_sha256'],external_interruptions=interruptions,
                      final_gpu_execution_policy=protocol.get('gpu_execution_policy','exclusive_process_check'),
                      development_execution=plan.get('development_execution', {'policy':'not_recorded'}),
                      report_source_sha256=sha(Path(__file__)),cpu_replays=audits,
                      scope='All saved final files checked; test metrics independently recomputed and final checkpoints replayed on CPU. Full training gradients were not re-executed by this report.')
        output.mkdir(parents=True,exist_ok=False)
        write_json(output/'summary.json',result)
        costs = dict(development=plan.get('development_training_costs'), final=summarize_costs(cost_records),
                     final_gpu_execution_policy=result['final_gpu_execution_policy'],
                     protocol_digest=pd, result_sha256=completion['result_sha256'],
                     external_interruptions=interruptions, development_execution=result['development_execution'])
        write_json(output/'costs.json',costs)
        lines=['# 真实任务最终评价','',
               '统计单位为独立最终种子；每种子内部的偏好点不作为独立重复。表中为均值 ± 样本标准差。',
               'HV 反映整组 BCE–EO 权衡解，越高越好；平均 BCE 为固定偏好点的描述性平均，越低越好。','',
               '| 数据 | 方案 | 成功/计划 | Test HV | 平均 BCE |','|---|---|---:|---:|---:|']
        def fmt(value):return 'N/A' if value is None else f'{value["mean"]:.6g} ± {value["sample_std"]:.3g}'
        for group in result['groups']:
            quality=group['quality'] or {}
            lines.append(f'| {group["dataset"]} | {group["scheme"]} | {group["completed"]}/{group["planned"]} | {fmt(quality.get("test_hv"))} | {fmt(quality.get("mean_bce"))} |')
        lines+=['','配对差异、各偏好的准确率/公平性指标、95% bootstrap 区间及失败/缺失种子均见 summary.json。',
                '没有多重比较校正的显著性声明。未定义指标保留 null；不使用成功子集替代完整组。',
                'CPU 重载的误差和阈值分类变化逐项保留；原始 GPU 评分未被 CPU 评分替换。',
                '训练更新数、样本处理数和已记录训练耗时见 costs.json；包含失败项，不代表同等训练成本或速度排名。重放、测试和中断工作未计入训练总数，总项目计算量仍未知。',
                f'开发阶段执行政策：{plan.get("development_execution", {}).get("policy", "not_recorded")}；详见 summary.json。',
                f'最终评价 GPU 政策：{result["final_gpu_execution_policy"]}；不作独占速度排名。',
                '若发生外部中断，未知计算量不能记为零；中断账本身份列于 summary.json。','']
        (output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/tabular-final-summary')
    args=parser.parse_args();result=report(args.evaluation,args.output)
    print(f'Reported {result["recorded"]}/{result["planned"]} terminal final trials.')
