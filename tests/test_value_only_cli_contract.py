"""Real user CLI budget/recovery and error handling on an analytic fixture."""
import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip('pymoo',minversion='0.6.2')
from libmoon.solver import value_only_cli


@pytest.fixture
def supplied_problem(tmp_path):
    source=tmp_path/'user_problem.py'
    ledger=tmp_path/'calls.txt'
    source.write_text('''import numpy as np
from pathlib import Path
class RE21:
    n_variables=2
    n_objectives=2
    n_constraints=n_original_constraints=0
    lbound=np.zeros(2)
    ubound=np.ones(2)
    def evaluate(self,x):
        with Path(__file__).with_name("calls.txt").open("a") as f:f.write("1\\n")
        return np.array([np.sum(x*x),np.sum((x-.7)**2)])
''',encoding='utf8')
    ideal=tmp_path/'ideal.txt';nadir=tmp_path/'nadir.txt'
    np.savetxt(ideal,[0.,0.]);np.savetxt(nadir,[3.,3.])
    return source,ideal,nadir,ledger


def invoke(monkeypatch,capsys,arguments):
    monkeypatch.setattr(sys,'argv',['value-only',*map(str,arguments)])
    value_only_cli.main()
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize('method',['sobol','nsga2','moead','smsemoa'])
def test_real_cli_resumes_only_remaining_queries_and_exports_front(tmp_path,supplied_problem,monkeypatch,capsys,method):
    source,ideal,nadir,ledger=supplied_problem
    common=['--re-source',source,'--problem','RE21']
    prefix=tmp_path/'prefix';suffix=tmp_path/'suffix'
    result=invoke(monkeypatch,capsys,[*common,'--ideal-file',ideal,'--nadir-file',nadir,
        '--method',method,'--seed',2,'--query-budget',17,'--stop-after',16,'--output',prefix])
    assert result['completed']==16 and not result['complete'] and len(ledger.read_text().splitlines())==16
    assert not (prefix/'front.json').exists()
    checkpoint=prefix/'checkpoint.json';original=checkpoint.read_bytes()
    result=invoke(monkeypatch,capsys,[*common,'--resume',checkpoint,'--output',suffix])
    assert result['completed']==17 and result['complete'] and len(ledger.read_text().splitlines())==17
    assert checkpoint.read_bytes()==original
    saved=json.loads((suffix/'checkpoint.json').read_text())['state']
    x=np.asarray(saved['x']);expected=np.column_stack(((x*x).sum(1),((x-.7)**2).sum(1)))
    np.testing.assert_allclose(saved['y'],expected,rtol=0,atol=0)
    front=json.loads((suffix/'front.json').read_text())
    assert front['hypervolume']==result['hypervolume'] and front['hypervolume']>0
    assert saved['completed']==result['attempted']==17 and result['failed']==0
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch,capsys,[*common,'--resume',checkpoint,'--seed',0,'--output',tmp_path/'invalid'])
    assert error.value.code==2 and len(ledger.read_text().splitlines())==17


@pytest.mark.parametrize('kind',['missing','shape','nonfinite','reversed'])
def test_bad_objective_scales_fail_before_any_oracle(tmp_path,supplied_problem,monkeypatch,capsys,kind):
    source,ideal,nadir,ledger=supplied_problem
    arguments=['--re-source',source,'--problem','RE21','--output',tmp_path/'new']
    if kind!='missing':
        np.savetxt(nadir,[1.] if kind=='shape' else [np.nan,1.] if kind=='nonfinite' else [-1.,1.])
        arguments+=['--ideal-file',ideal,'--nadir-file',nadir]
    with pytest.raises(SystemExit) as error:invoke(monkeypatch,capsys,arguments)
    assert error.value.code==2 and not ledger.exists()


def test_isolated_child_cli_help_preserves_an_empty_user_directory(tmp_path):
    result=subprocess.run([sys.executable,'-I','-m','libmoon.solver.value_only_cli','--help'],
        cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode==0 and '--query-budget' in result.stdout and '--resume' in result.stdout
    # Coverage tooling may legitimately write its own data file here.
    assert not (tmp_path/'checkpoint.json').exists() and not (tmp_path/'front.json').exists()
