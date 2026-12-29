"""Installed user entry for separately supplied RE21/RE37 implementations."""
import argparse
import json
from pathlib import Path

import numpy as np

from libmoon.problem.engineering import REValueProblem
from libmoon.solver.moea.backend import MOEA_BACKENDS, MOEA_METHODS, canonical_method
from libmoon.solver.value_only_ea import run_value_only, resume_value_only, observed_front


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--re-source',type=Path,required=True)
    p.add_argument('--problem',choices=['RE21','RE37'],required=True)
    p.add_argument('--backend', choices=MOEA_BACKENDS)
    p.add_argument('--method', type=canonical_method, choices=(*MOEA_METHODS, 'sobol'))
    p.add_argument('--seed',type=int)
    p.add_argument('--query-budget',type=int)
    p.add_argument('--ideal-file',type=Path)
    p.add_argument('--nadir-file',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--stop-after',type=int)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();problem=REValueProblem(a.re_source,a.problem)
    if a.resume:
        if any(v is not None for v in (a.backend,a.method,a.seed,a.query_budget,a.ideal_file,a.nadir_file)):
            p.error('Resume uses the saved backend, method, seed, budget and objective scales')
        result=resume_value_only(problem.evaluate,a.resume,identity=problem.identity,
            output=a.output,stop_after=a.stop_after)
    else:
        if a.ideal_file is None or a.nadir_file is None:
            p.error('New runs require explicit --ideal-file and --nadir-file')
        ideal=np.loadtxt(a.ideal_file,dtype=np.float64).reshape(-1)
        nadir=np.loadtxt(a.nadir_file,dtype=np.float64).reshape(-1)
        if ideal.shape!=(problem.n_obj,) or nadir.shape!=ideal.shape or not np.isfinite([ideal,nadir]).all() or (nadir<=ideal).any():
            p.error('Ideal/nadir files must give finite positive objective scales')
        scale=nadir-ideal
        result=run_value_only(problem.evaluate,identity=problem.identity,bounds=problem.bounds,
            n_obj=problem.n_obj,reference=ideal+1.1*scale,objective_offset=ideal,
            objective_scale=scale,backend=a.backend or 'pymoo',method=a.method or 'nsga2',seed=0 if a.seed is None else a.seed,
            budget=300 if a.query_budget is None else a.query_budget,output=a.output,stop_after=a.stop_after)
    if result['complete']:
        front=observed_front(a.output/'checkpoint.json')
        (a.output/'front.json').write_text(json.dumps(front,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        result['hypervolume']=front['hypervolume']
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':main()
