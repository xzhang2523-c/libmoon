import copy
import pytest
from scripts.formal_cost_summary import FIELDS,aggregate
from scripts.report_formal_costs import generate
from scripts.benchmark_vlmop1 import write_json


def fixture():
    jobs=[dict(task='task',method='epo',seed=s,learning_rate=.01) for s in [100,101]]
    counts={f:0 for f in FIELDS}
    counts.update(objective_points=16,objective_batches=4,gradient_enabled_points=12,no_grad_points=4,
                  solver_requests=12,cvxpy_calls=12,cvxopt_lp_calls=12,glpk_backend_calls=12)
    records=[dict(j,phase='evaluation',status='completed',counts=copy.deepcopy(counts)) for j in jobs]
    return records,jobs


def test_call_layers_remain_separate_and_no_time_ranking():
    records,jobs=fixture();result=aggregate(records,jobs,phase='evaluation')
    assert result['recorded_total']['solver_requests']==24
    assert result['recorded_total']['glpk_backend_calls']==24
    assert result['groups'][0]['full_group_per_run_cost']['objective_points']==dict(mean=16.,sample_std=0.,minimum=16,maximum=16)
    assert not result['wall_clock_comparison']


def test_failed_cost_retained_without_complete_group_average():
    records,jobs=fixture();records[1]['status']='algorithm_error'
    records[1]['counts'].update(objective_points=4,gradient_enabled_points=4,no_grad_points=0,failed_events=1)
    result=aggregate(records,jobs,phase='evaluation')['groups'][0]
    assert result['full_group_per_run_cost'] is None
    assert result['recorded_total']['objective_points']==20
    assert result['completed_record_total']['objective_points']==16
    assert result['failed_record_total']['objective_points']==4


def test_missing_counter_and_missing_run_are_not_zero():
    records,jobs=fixture();records[0].pop('counts');records.pop()
    result=aggregate(records,jobs,phase='evaluation')['groups'][0]
    assert result['recorded_total'] is None and result['cost_records']==0
    assert len(result['missing_cost_records'])==1 and result['missing_runs']==1
    assert result['failed']==0


@pytest.mark.parametrize('damage',['mixed_phase','duplicate','fraction','boolean','negative','missing_field','accounting'])
def test_invalid_cost_records_rejected(damage):
    records,jobs=fixture()
    if damage=='mixed_phase':records[0]['phase']='development'
    elif damage=='duplicate':records.append(records[0])
    elif damage=='missing_field':records[0]['counts'].pop('jacobian_batches')
    elif damage=='accounting':records[0]['counts']['gradient_enabled_points']=99
    else:records[0]['counts']['solver_requests']={'fraction':1.5,'boolean':True,'negative':-1}[damage]
    with pytest.raises(ValueError):aggregate(records,jobs,phase='evaluation')


def test_development_rates_count_as_distinct_search_trials():
    records,jobs=fixture()
    for r in records:r['phase']='development'
    extra=dict(records[0],learning_rate=.003)
    result=aggregate(records+[extra],jobs+[dict(jobs[0],learning_rate=.003)],phase='development')
    assert result['unit']=='configuration_seed_trial'
    assert result['recorded']==3 and result['recorded_total']['objective_points']==48


def test_incomplete_cost_report_creates_no_output(tmp_path):
    source=tmp_path/'input';output=tmp_path/'output'
    write_json(source/'protocol.json',dict(plan=dict(jobs=[dict(job_id='missing',status='planned_not_executed')])))
    with pytest.raises(ValueError,match='no cost table'):
        generate(source,output)
    assert not output.exists()
