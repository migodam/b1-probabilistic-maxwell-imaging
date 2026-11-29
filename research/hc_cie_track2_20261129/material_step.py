"""Separable real-box readout for a single complex CIE beta."""

import numpy as np


_ROUND_OFF = 16 * np.finfo(float).eps


def _inputs(J, E, material, beta, weights):
    J, E = np.asarray(J), np.asarray(E)
    material, weights = np.asarray(material), np.asarray(weights)
    beta = complex(beta)
    if J.ndim != 2 or E.shape != J.shape or material.shape != (J.shape[0],):
        raise ValueError("Expected equal pixel-by-source arrays and one material per pixel")
    if np.iscomplexobj(material) or np.iscomplexobj(weights):
        raise ValueError("Material and source weights must be real")
    if not np.isfinite(beta) or not np.all(np.isfinite(material)):
        raise ValueError("Beta and material must be finite")
    weights = np.broadcast_to(weights, (J.shape[1],)).astype(float, copy=False)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Source weights must be finite and nonnegative")
    return J, E, material.astype(float, copy=False), beta, weights


def _denominator(beta, material):
    product = beta * material
    denominator = 1 + product
    if np.any(np.abs(denominator) <= _ROUND_OFF * (1 + np.abs(product))):
        raise ValueError("CIE denominator is numerically singular")
    return denominator


def material_value_grad(J, E, material, beta, weights):
    """Return the half weighted squared CIE residual and its real gradient."""
    J, E, material, beta, weights = _inputs(J, E, material, beta, weights)
    if beta == 0:
        return 0.0, np.zeros_like(material)
    factor = beta / _denominator(beta, material)
    weight = np.abs(factor) ** 2
    residual = J - material[:, None] * E
    energy = np.sum(weights * np.abs(residual) ** 2, axis=1)
    overlap = np.sum(weights * (residual.conj() * E).real, axis=1)
    value = 0.5 * np.sum(weight * energy)
    gradient = -weight * (overlap + factor.real * energy)
    return float(value), gradient


def _stationary_roots(constant, linear, quadratic):
    """Solve one real polynomial per row, marking absent roots with NaN."""
    scale = np.maximum.reduce([abs(constant), abs(linear), abs(quadratic)])
    scale = np.where(scale == 0, 1, scale)
    constant, linear, quadratic = constant / scale, linear / scale, quadratic / scale
    discriminant = linear * linear - 4 * quadratic * constant
    tolerance = _ROUND_OFF * (linear * linear + 4 * abs(quadratic * constant))
    real_quadratic = (quadratic != 0) & (discriminant >= -tolerance)
    sqrt_discriminant = np.sqrt(np.maximum(discriminant, 0))
    q = -0.5 * (linear + np.copysign(sqrt_discriminant, linear))
    root1 = np.full_like(q, np.nan)
    root2 = np.full_like(q, np.nan)
    is_linear = (quadratic == 0) & (linear != 0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        np.divide(q, quadratic, out=root1, where=real_quadratic)
        np.divide(constant, q, out=root2, where=real_quadratic & (q != 0))
        np.divide(-constant, linear, out=root1, where=is_linear)
    return root1, root2


def material_minimum(J, E, material, beta, weights, upper, *, lower=0):
    """Return a global per-pixel minimizer on [lower, upper], to roundoff.

    A feasible previous pixel is retained when the improvement is at the
    objective's roundoff scale. A pole anywhere in the real box is invalid.
    """
    J, E, previous, beta, weights = _inputs(J, E, material, beta, weights)
    lower, upper = np.asarray(lower), np.asarray(upper)
    if np.iscomplexobj(lower) or np.iscomplexobj(upper):
        raise ValueError("Material bounds must be real")
    lower = np.broadcast_to(lower, previous.shape).astype(float, copy=False)
    upper = np.broadcast_to(upper, previous.shape).astype(float, copy=False)
    if not np.all(np.isfinite(lower) & np.isfinite(upper) & (lower >= 0) & (upper >= lower)):
        raise ValueError("Expected finite nonnegative and ordered material bounds")
    best = np.clip(previous, lower, upper)
    if beta == 0:
        return best

    # Minimize |1+beta*x| along the real interval before evaluating candidates.
    magnitude = abs(beta)
    closest = np.clip(-(beta.real / magnitude) / magnitude, lower, upper)
    base_denominator = _denominator(beta, closest)

    if beta.imag == 0 and beta.real > 0:
        # For positive real beta this is the legacy real modified-contrast LS.
        beta_real = beta.real
        slope = E + beta_real * J
        target = beta_real * J
        norm = np.sum(weights * np.abs(slope) ** 2, axis=1)
        projection = np.sum(weights * (slope.conj() * target).real, axis=1)
        minimum_ratio = beta_real * lower / (1 + beta_real * lower)
        maximum_ratio = beta_real * upper / (1 + beta_real * upper)
        ratio = np.divide(projection, norm, out=np.zeros_like(norm), where=(norm != 0))
        ratio = np.clip(ratio, minimum_ratio, maximum_ratio)
        interior = (ratio > minimum_ratio) & (ratio < maximum_ratio)
        bound = np.where(ratio == minimum_ratio, lower, upper)
        candidates = (np.divide(ratio, beta_real * (1 - ratio), out=bound, where=interior),)
    else:
        # Use t=(x-closest)/U to resolve roots near an off-axis pole.
        shifted_current = J - closest[:, None] * E if np.any(closest) else J
        scaled_field = E * upper[:, None]
        scaled_beta = beta * upper
        J2 = np.sum(weights * np.abs(shifted_current) ** 2, axis=1)
        JE = np.sum(weights * (shifted_current.conj() * scaled_field).real, axis=1)
        E2 = np.sum(weights * np.abs(scaled_field) ** 2, axis=1)
        d0 = np.abs(base_denominator) ** 2
        d1 = (base_denominator.conj() * scaled_beta).real
        d2 = np.abs(scaled_beta) ** 2
        roots = _stationary_roots(-d0 * JE - d1 * J2, d0 * E2 - d2 * J2,
                                  d1 * E2 + d2 * JE)
        with np.errstate(over="ignore", invalid="ignore"):
            roots = tuple(closest + root * upper for root in roots)
        candidates = (lower, upper, *roots)

    def row_cost(material):
        x = material[:, None]
        energy = np.sum(weights * np.abs(J - x * E) ** 2, axis=1)
        return energy / np.abs(1 + beta * material) ** 2

    best_cost = row_cost(best)
    if not np.all(np.isfinite(best_cost)):
        raise ValueError("Material objective must be finite at the clipped previous iterate")
    for candidate in candidates:
        valid = np.isfinite(candidate) & (candidate >= lower) & (candidate <= upper)
        candidate = np.where(valid, candidate, best)
        cost = row_cost(candidate)
        improved = cost < best_cost - _ROUND_OFF * np.maximum(best_cost, cost)
        best = np.where(improved, candidate, best)
        best_cost = np.where(improved, cost, best_cost)
    return best
