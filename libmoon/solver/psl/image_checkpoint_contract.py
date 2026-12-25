"""The recorded numerical/source profile for conditional-image PSL recovery.

This is a compatibility check for the named fields, not a promise of bitwise
equivalence across every driver, data source or numerical platform.
"""
import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import platform

import numpy as np
import torch


def effective_core_options(method):
    if method not in ('epo', 'pmgda'):
        return None
    from libmoon.solver.gradient.methods.core.lp_validation import DEFAULT_LP_SCALING
    if method == 'epo':
        from libmoon.solver.gradient.methods.epo_solver import EPO_LP
        eps = inspect.signature(EPO_LP).parameters['eps'].default
        return dict(eps=float(eps), lp_scaling=bool(DEFAULT_LP_SCALING), lp_time_limit_ms=None)
    root = Path(__file__).resolve().parents[2]
    options = json.loads((root/'config/pmgda.json').read_text(encoding='utf-8'))
    h_eps, sigma = options['h_eps'], options['sigma']
    if (not np.isfinite(h_eps) or h_eps < 0 or not np.isfinite(sigma)
            or not 0 < sigma <= 1):
        raise ValueError('Invalid effective PMGDA options')
    return dict(h_eps=float(h_eps), sigma=float(sigma), lp_scaling=bool(DEFAULT_LP_SCALING))


def _runtime(device, method):
    device = torch.device(device)
    flags = dict(deterministic=torch.are_deterministic_algorithms_enabled(),
                 deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                 float32_matmul_precision=torch.get_float32_matmul_precision(),
                 cudnn_enabled=torch.backends.cudnn.enabled,
                 cudnn_benchmark=torch.backends.cudnn.benchmark,
                 cudnn_deterministic=torch.backends.cudnn.deterministic,
                 cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                 matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    profile = dict(python=platform.python_version(),system=platform.system(),machine=platform.machine(),
                   torch=str(torch.__version__),numpy=str(np.__version__),device_type=device.type,
                   torch_build=torch.__config__.show(),num_threads=torch.get_num_threads(),
                   num_interop_threads=torch.get_num_interop_threads(),flags=flags)
    if device.type == 'cpu':
        profile['cpu_dispatch'] = torch.backends.cpu.get_cpu_capability()
    else:
        profile.update(cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                       gpu_name=torch.cuda.get_device_name(device),
                       gpu_capability=list(torch.cuda.get_device_capability(device)))
    if method in ('epo','pmgda'):
        from cvxopt import solvers
        import cvxpy
        profile['solver_versions'] = {name:version(name) for name in ('scipy','cvxpy','cvxopt','ecos')}
        profile['installed_solvers'] = sorted(cvxpy.installed_solvers())
        profile['cvxopt_options'] = {k:solvers.options.get(k) for k in
            ('abstol','reltol','feastol','maxiters','refinement','kktreg')}
    return profile


def execution_contract(method, device):
    root = Path(__file__).resolve().parents[2]
    names = ['solver/psl/image_checkpoint_contract.py','solver/psl/multimnist_workflow.py',
             'solver/psl/multimnist_preference_workflow.py','solver/psl/hv1_workflow.py',
             'model/hypernet.py','util/constant.py','util/scalarization.py']
    if method in ('epo','pmgda'):
        names.append('solver/gradient/methods/core/lp_validation.py')
        if method == 'epo':
            names.append('solver/gradient/methods/epo_solver.py')
        else:
            names.extend(['solver/gradient/methods/pmgda_solver.py','solver/gradient/methods/core/mgda_core.py'])
    return dict(version=2,runtime=_runtime(device,method),core=effective_core_options(method),
                source_text_LF={name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                                for name in names})


def require_training_contract(saved, method, device):
    if not isinstance(saved,dict) or saved.get('version') != 2:
        raise ValueError('Training requires a v2 image execution contract; use the frozen v1 reader for legacy continuation')
    current = execution_contract(method,device)
    differences = [name for name in ('runtime','core','source_text_LF') if saved.get(name) != current[name]]
    if differences:
        raise ValueError('Image PSL training execution contract changed: '+', '.join(differences)+'; use inference_only=True for prediction')
    return current
