"""Compatibility entry for the installed property preference workflow."""
from libmoon.problem.synthetic.property_workflow import (
    CASES, METHODS, main, pareto_ray_grid, preference_grid, run_workflow, verify_result,
)

__all__ = ['CASES', 'METHODS', 'pareto_ray_grid', 'preference_grid', 'run_workflow', 'verify_result']

if __name__ == '__main__':
    main()
