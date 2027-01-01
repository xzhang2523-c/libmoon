"""Nash-MTL CCCP/ECOS rule with certified subproblems and weighted private heads.

Adapted from AvivNavon/nash-mtl cce18403ef5557a6b30f4ba43b896117107d6902,
methods/weight_methods.py (MIT, copyright 2022 Aviv Navon).
See third_party/NashMTL-LICENSE.txt. Shared gradients determine coefficients;
the weighted loss also scales private gradients. Only shared weights are clipped.
"""
import time

from libmoon._optional import cp
import numpy as np
import torch


class NashMTLCore:
    def __init__(self, n_tasks, *, max_norm=1., update_weights_every=1, optim_niter=20,
                 numerical_policy='soc_domain_safe'):
        if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 2:
            raise ValueError('Nash-MTL requires at least two tasks')
        for value in (update_weights_every, optim_niter):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('Nash-MTL iteration counts must be positive integers')
        if not np.isfinite(max_norm) or max_norm < 0:
            raise ValueError('Invalid shared clipping norm')
        if numerical_policy not in ('author', 'soc_domain_safe', 'log_cvxopt_domain_safe',
                                    'log_cvxopt_equilibrated'):
            raise ValueError('Unknown Nash-MTL numerical policy')
        if numerical_policy in ('log_cvxopt_domain_safe', 'log_cvxopt_equilibrated'):
            try:
                import cvxopt
            except ImportError as error:
                raise RuntimeError('This Nash-MTL numerical policy requires cvxopt') from error
        elif 'ECOS' not in cp.installed_solvers():
            raise RuntimeError('Nash-MTL requires the ECOS solver; install ecos')
        self.numerical_policy = numerical_policy
        self.n_tasks, self.max_norm = n_tasks, float(max_norm)
        self.update_weights_every, self.optim_niter = update_weights_every, optim_niter
        self.updates = 0
        self.prvs_alpha = np.ones(n_tasks, dtype=np.float32)
        self.normalization_factor = np.ones(1)
        self.solver_exception_count = 0
        self.domain_reinitializations = 0
        self.nonoptimal_solver_count = 0
        self.last_diagnostics = None
        self._init_problem()

    def config(self):
        result = dict(identity='nashmtl_weighted_private_shared_clip.v1', n_tasks=self.n_tasks,
                    max_norm=self.max_norm, update_weights_every=self.update_weights_every,
                    optim_niter=self.optim_niter, solver='ECOS', max_iters=100,
                    warm_start=True, residual_stop=1e-3, coefficient_change_stop=1e-6,
                    coefficient_reciprocal_epsilon=1e-10, Gram_scale='Frobenius_norm',
                    private_gradient='weighted_task_loss',
                    exception_policy='author_previous_iterate_with_explicit_diagnostics')
        if self.numerical_policy != 'author':
            result.update(identity='nashmtl_weighted_private_shared_clip.soc_domain_safe.v2',
                subproblem_formulation='equivalent_diagonally_equilibrated_rotated_SOC',
                linearization_domain='positive_alpha_and_current_Gram_product',
                domain_reinitialization='positive_feasible_LP_then_uniform_rescaling',
                return_policy='source_previous_if_certified_otherwise_latest_certified',
                exception_policy='raise_before_model_update',
                ECOS_abstol=1e-10, ECOS_reltol=1e-10, ECOS_feastol=1e-10,
                primal_certificate_tolerance=1e-7, dual_certificate_tolerance=1e-7)
        if self.numerical_policy in ('log_cvxopt_domain_safe', 'log_cvxopt_equilibrated'):
            for name in ('ECOS_abstol', 'ECOS_reltol', 'ECOS_feastol'):
                result.pop(name)
            result.update(identity='nashmtl_weighted_private_shared_clip.log_cvxopt_domain_safe.v7',
                solver='CVXOPT_CP', warm_start=False,
                subproblem_formulation='original_log_constraints_exact_derivatives',
                objective_equilibration='positive_common_max_absolute_cost',
                CVXOPT_abstol=1e-10,CVXOPT_reltol=1e-10,CVXOPT_feastol=1e-10,
                CVXOPT_refinement=3,CVXOPT_kktsolver='ldl',dual_certificate='original_log_KKT_and_complementarity')
        if self.numerical_policy == 'log_cvxopt_equilibrated':
            result.update(identity='nashmtl_weighted_private_shared_clip.log_cvxopt_equilibrated.v8',
                subproblem_formulation='equivalent_diagonal_coordinates_original_log_exact_derivatives',
                variable_equilibration='sqrt_diagonal_raw_Gram',
                interior_start='positive_correlation_LP_uniform_strict_feasibility',
                interior_margin=1.01)
        return result

    def _init_problem(self):
        self._certificates = []
        self.alpha_param = cp.Variable(self.n_tasks, nonneg=True)
        self.prvs_alpha_param = cp.Parameter(self.n_tasks, value=self.prvs_alpha)
        self.G_param = cp.Parameter((self.n_tasks, self.n_tasks), value=np.eye(self.n_tasks))
        self.normalization_factor_param = cp.Parameter(1, value=np.ones(1))
        previous_product = self.G_param @ self.prvs_alpha_param
        phi_tag = 1 / self.prvs_alpha_param + (1 / previous_product) @ self.G_param
        phi = phi_tag @ (self.alpha_param - self.prvs_alpha_param)
        product = self.G_param @ self.alpha_param
        constraints = [-cp.log(self.alpha_param[i] * self.normalization_factor_param)
                       - cp.log(product[i]) <= 0 for i in range(self.n_tasks)]
        self.prob = cp.Problem(cp.Minimize(cp.sum(product) + phi / self.normalization_factor_param),
                               constraints)
        if self.numerical_policy == 'soc_domain_safe':
            # z = sqrt(diag(raw Gram)) * alpha. Then the ORIGINAL constraint
            # scale*alpha_i*(G@alpha)_i >= 1 is z_i*(K@z)_i >= 1.
            # ||[2, u-v]|| <= u+v is exactly u*v >= 1, u,v>0.
            self._z = cp.Variable(self.n_tasks)
            self._K = cp.Parameter((self.n_tasks, self.n_tasks), value=np.eye(self.n_tasks))
            self._cost = cp.Parameter(self.n_tasks, value=np.ones(self.n_tasks))
            kz = self._K @ self._z
            self._cones = [cp.SOC(self._z[i] + kz[i], cp.hstack([2., self._z[i] - kz[i]]))
                           for i in range(self.n_tasks)]
            self.prob = cp.Problem(cp.Minimize(self._cost @ self._z), self._cones)

    def _positive_start(self, gram, diagonal, correlation, scale):
        alpha = np.asarray(self.prvs_alpha, dtype=np.float64).copy()
        if np.all(alpha > 0) and np.all(gram @ alpha > 0):
            return alpha
        from scipy.optimize import linprog
        feasible = linprog(np.ones(self.n_tasks), A_ub=-correlation,
                           b_ub=-np.ones(self.n_tasks), bounds=[(1., None)] * self.n_tasks,
                           method='highs')
        if not feasible.success or feasible.x is None:
            raise FloatingPointError('Nash-MTL has no certified positive current-Gram linearization point')
        alpha = feasible.x / diagonal
        products = scale * alpha * (gram @ alpha)
        if not np.isfinite(products).all() or np.min(products) <= 0:
            raise FloatingPointError('Invalid Nash-MTL positive-domain initialization')
        alpha /= np.sqrt(np.min(products))
        self.domain_reinitializations += 1
        return alpha

    def _solve_soc(self, gram):
        scale = float(self.normalization_factor[0])
        diagonal = np.sqrt(np.diag(gram).astype(np.float64) * scale)
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            raise FloatingPointError('Nash-MTL requires nonzero gradients for every bargaining task')
        gram = np.asarray(gram, dtype=np.float64)
        correlation = (gram * scale) / np.outer(diagonal, diagonal)
        alpha = self._positive_start(gram, diagonal, correlation, scale)
        self.G_param.value = gram
        self.normalization_factor_param.value = self.normalization_factor
        self._K.value = correlation
        self._statuses, self._exceptions, self._certificates = [], [], []
        for _ in range(self.optim_niter):
            product = gram @ alpha
            if np.any(product <= 0) or not np.isfinite(product).all():
                raise FloatingPointError('Nash-MTL linearization left the positive log domain')
            self.prvs_alpha_param.value = alpha
            # Same CCCP objective, expressed in z. Its constant is omitted.
            phi_tag = 1 / alpha + (1 / product) @ gram
            cost = (gram.sum(axis=0) + phi_tag / scale) / diagonal
            self._cost.value = cost
            self._z.value = diagonal * alpha
            try:
                self.prob.solve(solver=cp.ECOS, warm_start=True, max_iters=100,
                                abstol=1e-10, reltol=1e-10, feastol=1e-10)
            except cp.error.SolverError as error:
                self.solver_exception_count += 1
                self._exceptions.append(type(error).__name__)
                raise FloatingPointError('Nash-MTL ECOS failed before a model update') from error
            self._statuses.append(self.prob.status)
            if self.prob.status != cp.OPTIMAL or self._z.value is None:
                self.nonoptimal_solver_count += 1
                raise FloatingPointError(f'Nash-MTL nonoptimal subproblem: {self.prob.status}')
            z = np.asarray(self._z.value, dtype=np.float64)
            candidate = z / diagonal
            actual_product = scale * candidate * (gram @ candidate)
            if (not np.isfinite(candidate).all() or np.any(candidate <= 0)
                    or np.min(actual_product) < 1 - 1e-7):
                raise FloatingPointError('Nash-MTL original primal constraint certificate failed')
            duals = [c.dual_value for c in self._cones]
            tau = np.array([float(v[0][0]) for v in duals])
            vectors = np.array([v[1].reshape(-1) for v in duals])
            dual_feasibility = float(np.max(np.linalg.norm(vectors, axis=1) - tau))
            stationarity = cost - (tau + vectors[:, 1]) - correlation.T @ (tau - vectors[:, 1])
            stationarity_error = float(np.linalg.norm(stationarity) / (1 + np.linalg.norm(cost)))
            primal_objective = float(cost @ z)
            dual_objective = float(-2 * vectors[:, 0].sum())
            relative_gap = abs(primal_objective - dual_objective) / (1 + abs(primal_objective))
            if (not np.isfinite([dual_feasibility, stationarity_error, relative_gap]).all()
                    or max(dual_feasibility, stationarity_error, relative_gap) > 1e-7):
                raise FloatingPointError('Nash-MTL dual/KKT certificate failed')
            self._certificates.append(dict(min_original_constraint_product=float(np.min(actual_product)),
                stationarity_error=stationarity_error, dual_feasibility_error=dual_feasibility,
                relative_duality_gap=relative_gap))
            self.alpha_param.value = candidate
            # Preserve the source outer stopping order and both tolerances.
            if (np.linalg.norm(gram @ alpha - 1 / (alpha + 1e-10)) < 1e-3
                    or np.linalg.norm(candidate - alpha) < 1e-6):
                if np.min(scale * alpha * (gram @ alpha)) < 1 - 1e-7:
                    alpha = candidate
                break
            alpha = candidate
        self.prvs_alpha = alpha.copy()
        return self.prvs_alpha

    def _solve_log_cvxopt(self, gram):
        """Solve the same finite CCCP subproblems with exact log derivatives.

        This opt-in backend avoids exponential/rotated-cone canonicalization.
        Its native status and original-unit certificates must both pass. Solver
        options are per call, so the process-global CVXOPT options stay intact.
        """
        from cvxopt import matrix, solvers
        scale = float(self.normalization_factor[0])
        gram = np.asarray(gram, dtype=np.float64)
        diagonal = np.sqrt(np.diag(gram) * scale)
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            raise FloatingPointError('Nash-MTL requires nonzero gradients for every bargaining task')
        correlation = gram * scale / np.outer(diagonal, diagonal)
        alpha = self._positive_start(gram, diagonal, correlation, scale)
        equilibrated = self.numerical_policy == 'log_cvxopt_equilibrated'
        if equilibrated:
            # y = D alpha changes neither the log constraints nor the CCCP
            # linearization. Choose a feasible interior *solver start*, keeping
            # the method's previous alpha as the objective linearization point.
            from scipy.optimize import linprog
            feasible = linprog(np.ones(self.n_tasks), A_ub=-correlation,
                b_ub=-np.ones(self.n_tasks), bounds=[(1., None)] * self.n_tasks,
                method='highs')
            if not feasible.success or feasible.x is None:
                raise FloatingPointError('Nash-MTL has no positive equilibrated solver start')
            solver_start = feasible.x.copy()
            start_products = solver_start * (correlation @ solver_start)
            if not np.isfinite(start_products).all() or np.min(start_products) <= 0:
                raise FloatingPointError('Invalid Nash-MTL equilibrated solver start')
            solver_start *= 1.01 / np.sqrt(np.min(start_products))
        self._statuses, self._exceptions, self._certificates = [], [], []
        for _ in range(self.optim_niter):
            product = gram @ alpha
            if np.any(product <= 0) or not np.isfinite(product).all():
                raise FloatingPointError('Nash-MTL linearization left the positive log domain')
            cost = gram.sum(axis=0) + (1 / alpha + (1 / product) @ gram) / scale
            solver_cost = cost / diagonal if equilibrated else cost
            objective_scale = float(np.max(np.abs(solver_cost)))
            if not np.isfinite(objective_scale) or objective_scale <= 0:
                raise FloatingPointError('Invalid positive Nash objective scale')
            normalized_cost = solver_cost / objective_scale
            solver_gram = correlation if equilibrated else gram

            def objective_constraints(x=None, z=None):
                if x is None:
                    return self.n_tasks, matrix(solver_start if equilibrated else alpha)
                x = np.asarray(x).reshape(-1)
                gx = solver_gram @ x
                if np.any(x <= 0) or np.any(gx <= 0):
                    return None
                values = np.r_[normalized_cost @ x,
                    -np.log(x if equilibrated else scale * x) - np.log(gx)]
                derivatives = np.vstack([normalized_cost, -np.diag(1 / x) - solver_gram / gx[:, None]])
                if z is None:
                    return matrix(values), matrix(derivatives)
                multipliers = np.asarray(z).reshape(-1)[1:]
                hessian = np.diag(multipliers / x**2) + solver_gram.T @ (solver_gram * (multipliers / gx**2)[:, None])
                return matrix(values), matrix(derivatives), matrix(hessian)

            try:
                result = solvers.cp(objective_constraints, kktsolver='ldl', options=dict(show_progress=False,
                    maxiters=100, abstol=1e-10, reltol=1e-10, feastol=1e-10, refinement=3))
            except (ValueError, ArithmeticError) as error:
                self.solver_exception_count += 1
                self._exceptions.append(type(error).__name__)
                raise FloatingPointError('Nash-MTL CVXOPT failed before a model update') from error
            self._statuses.append(result['status'])
            if result['status'] != 'optimal' or result.get('x') is None:
                self.nonoptimal_solver_count += 1
                raise FloatingPointError(f"Nash-MTL nonoptimal subproblem: {result['status']}")
            candidate = np.asarray(result['x']).reshape(-1)
            if equilibrated:
                candidate = candidate / diagonal
            gp = gram @ candidate
            products = scale * candidate * gp
            if not np.isfinite(candidate).all() or np.any(candidate <= 0) or np.min(products) < 1 - 1e-7:
                raise FloatingPointError('Nash-MTL original primal constraint certificate failed')
            dual = objective_scale * np.asarray(result['znl']).reshape(-1)
            stationarity = cost - dual / candidate - gram.T @ (dual / gp)
            stationarity_error = float(np.linalg.norm(stationarity) / (1 + np.linalg.norm(cost)))
            dual_error = float(max(0., np.max(-dual)))
            complementarity = float(np.max(np.abs(dual * np.log(products))) / (1 + abs(cost @ candidate)))
            if (not np.isfinite([stationarity_error, dual_error, complementarity]).all()
                    or max(stationarity_error, dual_error, complementarity) > 1e-7):
                raise FloatingPointError('Nash-MTL dual/KKT certificate failed')
            self._certificates.append(dict(min_original_constraint_product=float(np.min(products)),
                stationarity_error=stationarity_error, dual_feasibility_error=dual_error,
                relative_complementarity=complementarity))
            if (np.linalg.norm(gram @ alpha - 1 / (alpha + 1e-10)) < 1e-3
                    or np.linalg.norm(candidate - alpha) < 1e-6):
                if np.min(scale * alpha * (gram @ alpha)) < 1 - 1e-7:
                    alpha = candidate
                break
            alpha = candidate
        self.prvs_alpha = alpha.copy()
        return self.prvs_alpha

    def _solve(self, gram):
        if self.numerical_policy in ('log_cvxopt_domain_safe', 'log_cvxopt_equilibrated'):
            return self._solve_log_cvxopt(gram)
        if self.numerical_policy == 'soc_domain_safe':
            return self._solve_soc(gram)
        self.G_param.value = gram
        self.normalization_factor_param.value = self.normalization_factor
        alpha = self.prvs_alpha
        statuses, exceptions = [], []
        for _ in range(self.optim_niter):
            self.alpha_param.value = alpha
            self.prvs_alpha_param.value = alpha
            try:
                self.prob.solve(solver=cp.ECOS, warm_start=True, max_iters=100)
                statuses.append(self.prob.status)
            except cp.error.SolverError as error:
                # Preserve the author's previous-iterate behavior and make it
                # observable. This is never replaced by fabricated simplex weights.
                self.alpha_param.value = self.prvs_alpha_param.value
                self.solver_exception_count += 1
                exceptions.append(type(error).__name__)
            # Preserve the author's stop ordering: the returned iterate is alpha,
            # not an unconditionally substituted newest CVXPY variable value.
            if (self.alpha_param.value is None
                    or np.linalg.norm(gram @ alpha - 1 / (alpha + 1e-10)) < 1e-3
                    or np.linalg.norm(self.alpha_param.value - self.prvs_alpha_param.value) < 1e-6):
                break
            alpha = self.alpha_param.value
        if alpha is not None:
            self.prvs_alpha = np.asarray(alpha).copy()
        self._statuses, self._exceptions = statuses, exceptions
        return self.prvs_alpha

    def get_weights(self, jacobian):
        if (not isinstance(jacobian, torch.Tensor) or jacobian.ndim != 2
                or jacobian.shape[0] != self.n_tasks or jacobian.shape[1] < 1
                or jacobian.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(jacobian).all()):
            raise ValueError('Expected finite shared task gradients (m, p)')
        start = time.perf_counter()
        updated = self.updates % self.update_weights_every == 0
        residual = None
        self._statuses, self._exceptions, self._certificates = [], [], []
        if updated:
            raw = jacobian.detach() @ jacobian.detach().T
            scale = torch.linalg.vector_norm(raw).cpu().numpy().reshape(1)
            if not np.isfinite(scale).all() or float(scale[0]) <= 0:
                raise FloatingPointError('Nash-MTL has no defined normalization for a zero Gram')
            self.normalization_factor = scale
            gram = (raw / float(scale[0])).cpu().numpy()
            self._solve(gram)
            residual = float(np.linalg.norm(gram @ self.prvs_alpha - 1 / (self.prvs_alpha + 1e-10)))
        if not np.isfinite(self.prvs_alpha).all() or (self.prvs_alpha <= 0).any():
            raise FloatingPointError('Invalid Nash-MTL coefficients')
        self.updates += 1
        self.last_diagnostics = dict(nash_weights=self.prvs_alpha.tolist(),
            weights_updated=updated, method_updates=self.updates,
            normalization_factor=float(self.normalization_factor[0]),
            normalized_Nash_residual=residual, solver_statuses=self._statuses,
            solver_exceptions=self._exceptions, solver_exception_count=self.solver_exception_count,
            solver_seconds=time.perf_counter() - start)
        if self.numerical_policy != 'author':
            self.last_diagnostics.update(domain_reinitializations=self.domain_reinitializations,
                nonoptimal_solver_count=self.nonoptimal_solver_count,
                original_subproblem_certificates=self._certificates,
                certified_subproblems=len(self._certificates),
                min_original_constraint_product=min((c['min_original_constraint_product'] for c in self._certificates),default=None),
                max_subproblem_certificate_error=max((max(c['stationarity_error'],c['dual_feasibility_error'],
                    c.get('relative_duality_gap', c.get('relative_complementarity', 0.))) for c in self._certificates),default=None))
        return torch.from_numpy(self.prvs_alpha.copy()).to(device=jacobian.device)

    def backward(self, losses, shared_parameters):
        shared = list(shared_parameters)
        if losses.shape != (self.n_tasks,) or not shared:
            raise ValueError('Expected task losses and nonempty shared parameters')
        rows = [torch.autograd.grad(loss, shared, retain_graph=True) for loss in losses]
        jacobian = torch.stack([torch.cat([value.detach().reshape(-1) for value in row]) for row in rows])
        weights = self.get_weights(jacobian)
        # Scalar multiplication follows the author, including dtype promotion.
        sum(losses[i] * weights[i] for i in range(self.n_tasks)).backward()
        if self.max_norm > 0:
            norm = torch.nn.utils.clip_grad_norm_(shared, self.max_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite Nash-MTL shared gradient')
            self.last_diagnostics['shared_preclip_grad_norm'] = float(norm)
        return weights

    def state_dict(self):
        result = dict(schema='libmoon.nashmtl.v1', config=self.config(), updates=self.updates,
                    previous_alpha=torch.from_numpy(self.prvs_alpha.copy()),
                    normalization_factor=torch.from_numpy(self.normalization_factor.copy()),
                    solver_exception_count=self.solver_exception_count)
        if self.numerical_policy != 'author':
            schema = {'log_cvxopt_domain_safe': 'libmoon.nashmtl.v7',
                      'log_cvxopt_equilibrated': 'libmoon.nashmtl.v8'}.get(self.numerical_policy, 'libmoon.nashmtl.v2')
            result.update(schema=schema,domain_reinitializations=self.domain_reinitializations,
                          nonoptimal_solver_count=self.nonoptimal_solver_count)
        return result

    def load_state_dict(self, state):
        schema = {'author':'libmoon.nashmtl.v1','soc_domain_safe':'libmoon.nashmtl.v2',
                  'log_cvxopt_domain_safe':'libmoon.nashmtl.v7',
                  'log_cvxopt_equilibrated':'libmoon.nashmtl.v8'}[self.numerical_policy]
        if (not isinstance(state, dict) or state.get('schema') != schema
                or state.get('config') != self.config()):
            raise ValueError('Nash-MTL checkpoint configuration mismatch')
        for name in ('updates', 'solver_exception_count'):
            if isinstance(state.get(name), bool) or not isinstance(state.get(name), int) or state[name] < 0:
                raise ValueError('Invalid Nash-MTL counter')
        alpha, scale = state['previous_alpha'], state['normalization_factor']
        if (not isinstance(alpha, torch.Tensor) or alpha.shape != (self.n_tasks,)
                or not torch.isfinite(alpha).all() or (alpha <= 0).any()
                or not isinstance(scale, torch.Tensor) or scale.shape != (1,)
                or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError('Invalid Nash-MTL saved iterate')
        self.prvs_alpha = alpha.detach().cpu().numpy().copy()
        self.normalization_factor = scale.detach().cpu().numpy().copy()
        self.updates, self.solver_exception_count = state['updates'], state['solver_exception_count']
        if self.numerical_policy != 'author':
            for key in ('domain_reinitializations','nonoptimal_solver_count'):
                if isinstance(state.get(key), bool) or not isinstance(state.get(key), int) or state[key] < 0:
                    raise ValueError('Invalid Nash-MTL recovery counter')
                setattr(self,key,state[key])
        self._init_problem()
        self.last_diagnostics = None
