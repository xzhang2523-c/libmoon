"""Validate raw LP variables against the constraints actually sent to a backend."""
import numpy as np

# Shared EPO/PMGDA numerical policy; explicit False reproduces the raw LP path.
DEFAULT_LP_SCALING = True


def _scale_rows_preserving_nonzero(matrix, rhs):
    """Normalize each row unless division would erase a nonzero entry."""
    scales = np.maximum(np.max(np.abs(matrix), axis=1), np.abs(rhs))
    scales = np.where(scales > 0, scales, 1.)
    with np.errstate(under='ignore'):
        scaled_matrix, scaled_rhs = matrix / scales[:, None], rhs / scales
    unsafe = (np.any((matrix != 0) & (scaled_matrix == 0), axis=1)
              | ((rhs != 0) & (scaled_rhs == 0)))
    # Scale one for the entire affected row: preserve every coefficient and its
    # RHS together, rather than dropping entries or changing a single variable.
    scaled_matrix[unsafe] = matrix[unsafe]
    scaled_rhs[unsafe] = rhs[unsafe]
    return scaled_matrix, scaled_rhs


def scale_lp(c, a, b, equality, target):
    """Positive row/objective scaling only; variables and feasible set unchanged.

    Reject nonfinite inputs. Keep an entire constraint row or objective at scale
    one if normalization would erase a nonzero value. Returned solutions must
    still pass the original-constraint certificate.
    """
    c, a, b, equality, target = [np.asarray(v, dtype=np.float64) for v in
                                (c, a, b, equality, target)]
    if c.ndim != 1 or not len(c):
        raise ValueError('LP objective must be a nonempty vector')
    if not all(np.isfinite(v).all() for v in (c,a,b,equality,target)):
        raise ValueError('LP scaling requires finite inputs')

    def rows(matrix, rhs):
        if rhs.ndim != 1 or matrix.ndim != 2 or matrix.shape != (len(rhs),len(c)):
            raise ValueError('LP constraint dimensions do not match')
        return _scale_rows_preserving_nonzero(matrix, rhs)

    aa, bb = rows(a,b)
    ee, tt = rows(equality,target)
    cs = float(np.max(np.abs(c))) or 1.
    with np.errstate(under='ignore'):
        cc = c / cs
    if np.any((c != 0) & (cc == 0)):
        cc = c.copy()
    return cc,aa,bb,ee,tt


def validate_lp_solution(solution, size, inequalities, bounds, equality, target, *, tolerance=1e-7):
    """Return a residual certificate or raise with a ``certificate`` attribute.

    Normalize each row by max(abs(coefficients), abs(rhs)), then compare its
    residual to tolerance * max(1, abs(row) @ abs(solution), abs(rhs)).
    Zero rows use scale one. Scaling a constraint by a positive constant thus
    leaves its validation unchanged, including constraints below unit scale.
    Rows that would lose nonzero values remain unscaled; including their row
    maximum in the residual magnitude preserves the same tolerance contract.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('LP feasibility tolerance must be finite and nonnegative')
    x = np.asarray(solution, dtype=np.float64)
    certificate = {'tolerance': tolerance, 'size': size}

    def reject(reason):
        certificate['reason'] = reason
        error = RuntimeError(f'LP returned an invalid solution: {reason}; certificate={certificate}')
        error.certificate = certificate.copy()
        raise error

    if x.shape != (size,) or not np.isfinite(x).all():
        reject('wrong variable shape or nonfinite values')
    for label, matrix, rhs in (('inequality', inequalities, bounds), ('equality', equality, target)):
        a, b = np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != size or b.shape != (len(a),):
            reject(f'invalid {label} constraint shape')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            reject(f'nonfinite {label} constraints')
        if not len(a):
            certificate[label + '_scaled_residual'] = 0.
            continue
        a, b = _scale_rows_preserving_nonzero(a, b)
        row_max = np.maximum(np.max(np.abs(a), axis=1), np.abs(b))
        with np.errstate(over='ignore', invalid='ignore'):
            residual = a @ x - b
            magnitude = np.maximum(1., np.maximum(row_max, np.abs(a) @ np.abs(x)))
        if not np.isfinite(residual).all() or not np.isfinite(magnitude).all():
            reject(f'nonfinite {label} residual')
        violation = np.abs(residual) if label == 'equality' else np.maximum(residual, 0.)
        worst = float(np.max(violation / magnitude))
        certificate[label + '_scaled_residual'] = worst
        if worst > tolerance:
            reject(f'{label} constraint violation')
    return certificate
