"""Matrix-free diagnostics in the caller's fixed, real, scaled coordinates."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


VectorAction = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class LinearMap:
    shape: tuple[int, int]
    apply: VectorAction
    adjoint: VectorAction


def _product(maps):
    """Compose maps in the order in which they act on an input."""
    for first, second in zip(maps, maps[1:]):
        if first.shape[0] != second.shape[1]:
            raise ValueError(f"Incompatible map dimensions: {first.shape}, {second.shape}")

    def apply(vector):
        for op in maps:
            vector = op.apply(vector)
        return vector

    def adjoint(vector):
        for op in reversed(maps):
            vector = op.adjoint(vector)
        return vector

    return LinearMap((maps[-1].shape[0], maps[0].shape[1]), apply, adjoint)


def trajectory_product(get_map, k, h, *, frozen=False):
    """Map state k to state k+h using consecutive linearizations or A_k^h."""
    if k < 0 or h < 1:
        raise ValueError("Require k >= 0 and h >= 1")
    at = get_map if callable(get_map) else get_map.__getitem__
    maps = (at(k),) * h if frozen else tuple(at(i) for i in range(k, k + h))
    return _product(maps)


def restrict(op, before=None, after=None):
    """Apply a physical input embedding and/or output readout, with their adjoints."""
    return _product(tuple(m for m in (before, op, after) if m is not None))


def coordinate_embedding(state_dimension, indices):
    """Embed selected real coordinates into an otherwise zero state."""
    selected = np.arange(state_dimension)[indices]
    selected = np.asarray(selected, dtype=int).reshape(-1)
    if len(np.unique(selected)) != len(selected):
        raise ValueError("Coordinates must be unique")

    def apply(vector):
        result = np.zeros(state_dimension)
        result[selected] = vector
        return result

    def adjoint(vector):
        return vector[selected]

    return LinearMap((state_dimension, len(selected)), apply, adjoint)


def transpose(op):
    """Reverse the input/output spaces of a real map."""
    return LinearMap(op.shape[::-1], op.adjoint, op.apply)


def _real_vector(vector, size):
    values = np.asarray(vector)
    if values.shape != (size,) or np.iscomplexobj(values) or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected a finite real vector of shape ({size},)")
    return values.astype(np.float64, copy=False)


def _orthogonal_span(samples):
    # The tall, narrow sample array is the only object factorized here.
    # Drop zero or nearly dependent directions before asking for their adjoints.
    basis, values, _ = np.linalg.svd(samples, full_matrices=False)
    tolerance = np.finfo(float).eps * max(samples.shape) * values[0]
    return basis[:, values > tolerance]


def leading_singular(op, rank=3, *, oversample=2, passes=2, seed=0):
    """Randomized subspace iteration with two-sided singular residuals.

    The reported values are for the projected operator Q.T @ op. Consequently
    each is a lower bound (up to roundoff), including when the residual is large.
    No spectral-norm upper bound or rank certificate follows from this routine.
    """
    rows, columns = op.shape
    if rank < 1 or oversample < 0 or passes < 0 or min(op.shape) < 1:
        raise ValueError("Require a nonempty map, rank >= 1, and nonnegative oversample and passes")
    width = min(rank + oversample, rows, columns)
    rng = np.random.default_rng(seed)
    apply_calls = adjoint_calls = 0

    def apply(vector):
        nonlocal apply_calls
        apply_calls += 1
        return _real_vector(op.apply(vector), rows)

    def adjoint(vector):
        nonlocal adjoint_calls
        adjoint_calls += 1
        return _real_vector(op.adjoint(vector), columns)

    def batch(action, vectors, count):
        if vectors.shape[1] == 0:
            return np.empty((count, 0))
        return np.column_stack([action(vectors[:, index]) for index in range(vectors.shape[1])])

    probes = rng.standard_normal((columns, width))
    q = _orthogonal_span(batch(apply, probes, rows))
    for _ in range(passes):
        if q.shape[1] == 0:
            break
        p = _orthogonal_span(batch(adjoint, q, columns))
        if p.shape[1] == 0:
            q = np.empty((rows, 0))
            break
        q = _orthogonal_span(batch(apply, p, rows))

    projected_t = batch(adjoint, q, columns)
    if q.shape[1]:
        u_small, values, right_t = np.linalg.svd(projected_t.T, full_matrices=False)
        available = min(rank, np.count_nonzero(values > np.finfo(float).eps * values[0]))
        values, right = values[:available], right_t[:available].T
        u_small = u_small[:, :available]
        left = q @ u_small
        scale = np.maximum(values, np.finfo(float).tiny)
        forward_residual = np.linalg.norm(batch(apply, right, rows) - left * values, axis=0) / scale
        adjoint_residual = np.linalg.norm(projected_t @ u_small - right * values, axis=0) / scale
    else:
        values = forward_residual = adjoint_residual = np.empty(0)
        left, right = np.empty((rows, 0)), np.empty((columns, 0))

    x, y = rng.standard_normal(columns), rng.standard_normal(rows)
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    ax, aty = apply(x), adjoint(y)
    magnitude = max(np.linalg.norm(ax), np.linalg.norm(aty), np.finfo(float).tiny)
    adjoint_error = abs(np.dot(y, ax) - np.dot(aty, x)) / magnitude
    return {
        "values": values,
        "left": left,
        "right": right,
        "norm_lower_bound": float(values[0]) if values.size else 0.0,
        "relative_residuals": np.maximum(forward_residual, adjoint_residual),
        "forward_residuals": forward_residual,
        "adjoint_residuals": adjoint_residual,
        "adjoint_error": float(adjoint_error),
        "apply_calls": apply_calls,
        "adjoint_calls": adjoint_calls,
    }


def _ritz(hessenberg, dimension):
    values, vectors = np.linalg.eig(hessenberg[:dimension, :dimension])
    last = hessenberg[dimension, dimension - 1]
    residuals = abs(last * vectors[-1, :])
    return values, vectors, residuals


def spectral_radius(op, steps=32, *, count=4, seed=0, residual_tol=1e-3):
    """Single-start Arnoldi on a frozen square map.

    The largest Ritz modulus can be biased either way. The residual is a
    diagnostic of that Ritz pair and does not exclude unseen eigenvalues.
    """
    size, columns = op.shape
    if size != columns or size < 1 or steps < 1 or count < 1 or residual_tol <= 0:
        raise ValueError("Require a nonempty square map and positive steps, count, tolerance")
    steps = min(steps, size)
    basis = np.empty((size, steps + 1), dtype=np.float64, order="F")
    hessenberg = np.zeros((steps + 1, steps))
    vector = np.random.default_rng(seed).standard_normal(size)
    basis[:, 0] = vector / np.linalg.norm(vector)
    breakdown = False
    for index in range(steps):
        dimension = index + 1
        vector = _real_vector(op.apply(basis[:, index]), size).copy()
        scale = np.linalg.norm(vector)
        q = basis[:, :dimension]
        for _ in range(2):
            projection = q.T @ vector
            hessenberg[:dimension, index] += projection
            vector -= q @ projection
        last = np.linalg.norm(vector)
        hessenberg[dimension, index] = last
        if last <= 16 * np.finfo(float).eps * scale:
            breakdown = True
            break
        basis[:, dimension] = vector / last

    values, vectors, cheap_residuals = _ritz(hessenberg, dimension)
    selected = np.argsort(-abs(values), kind="stable")[:count]
    values, cheap_residuals = values[selected], cheap_residuals[selected]
    explicit_residuals = []
    apply_calls = dimension
    for value, ritz in zip(values, vectors[:, selected].T, strict=True):
        lifted = basis[:, :dimension] @ ritz
        action = _real_vector(op.apply(lifted.real), size).astype(complex)
        apply_calls += 1
        if np.any(lifted.imag):
            action += 1j * _real_vector(op.apply(lifted.imag), size)
            apply_calls += 1
        explicit_residuals.append(np.linalg.norm(action - value * lifted))
    residuals = np.asarray(explicit_residuals)
    # Normalize with max(1, |lambda|) so that a valid near-zero Ritz value is
    # not spuriously rejected by a tiny denominator.
    relative = residuals / np.maximum(1.0, abs(values))
    earlier = max(1, dimension - max(2, dimension // 4))
    previous_values, _, _ = _ritz(hessenberg, earlier)
    rho = float(abs(values[0]))
    rho_previous = float(np.max(abs(previous_values)))
    return {
        "rho": rho,
        "rho_previous": rho_previous,
        "ritz_values": values,
        "ritz_residuals": residuals,
        "ritz_residual_estimates": cheap_residuals,
        "relative_ritz_residuals": relative,
        "arnoldi_steps": dimension,
        "happy_breakdown": breakdown,
        "status": "ritz_residual_met" if relative[0] <= residual_tol else "ritz_residual_large",
        "apply_calls": apply_calls,
    }


def adjacent_alignment(svd_k, svd_k1):
    """Signed real overlaps V_{k+1}.T @ U_k in the same state metric."""
    return svd_k1["right"].T @ svd_k["left"]
