"""Exact support restriction of the existing Kernel3 volume equation."""

from time import perf_counter
from weakref import WeakKeyDictionary
import warnings

import numpy as np
from scipy.fft import ifftn
from scipy.linalg import LinAlgWarning, solve
from scipy.linalg.lapack import get_lapack_funcs

from operators import Maxwell


_STENCILS = WeakKeyDictionary()
_TRI = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _stencil(kernel):
    """Recover the embedded stencil of this same Kernel3, including its self block."""
    cached = _STENCILS.get(kernel)
    if cached is None:
        padded = ifftn(kernel.hat, axes=(0, 1, 2))
        # Padded indexing is the same modulo indexing as Kernel3.__init__.
        cached = padded.reshape(-1, 6)
        _STENCILS[kernel] = cached
    return cached


def _restrict(kernel, active, weights, dtype=complex):
    n = kernel.n
    pad = kernel.pad
    coords = np.stack(np.unravel_index(active, (n, n, n)), axis=1)
    count = len(active)
    system = np.empty((3 * count, 3 * count), dtype=dtype, order="F")
    stencil = _stencil(kernel)
    for start in range(0, count, 64):
        stop = min(start + 64, count)
        offsets = (coords[start:, None] - coords[None, start:stop]) % pad
        key = (offsets[..., 0] * pad + offsets[..., 1]) * pad + offsets[..., 2]
        blocks = stencil[key]
        factor = -weights[start:, None] * weights[None, start:stop]
        for channel, (i, j) in enumerate(_TRI):
            values = factor * blocks[..., channel]
            system[3 * start + i::3, 3 * start + j:3 * stop + j:3] = values
            if i != j:
                system[3 * start + j::3, 3 * start + i:3 * stop + i:3] = values
    system[np.diag_indices(3 * count)] += 1
    return system


def _original(kernel, contrast, force, scalar, active, extra=None):
    original = Maxwell(kernel, force, scalar * force.T)
    response, field, residual = original.state(contrast, tol=3e-8)
    receipt = dict(original.count)
    if extra:
        for key, val in extra.items():
            receipt[key] = receipt.get(key, 0) + val
    receipt.update(state_unknowns=len(force), state_active_voxels=len(active),
                   state_residual=residual)
    return response, field, receipt


def _factor_single(system):
    try:
        factor, space, apply = get_lapack_funcs(("sytrf", "sytrf_lwork", "sytrs"), (system,))
    except ValueError as error:
        raise np.linalg.LinAlgError("Mixed-precision symmetric solve is unavailable") from error
    workspace, info = space(len(system), lower=True)
    if info:
        raise np.linalg.LinAlgError(f"Single-precision workspace query {info}")
    values, pivots, info = factor(system, lower=True, lwork=int(workspace.real), overwrite_a=True)
    if info:
        raise np.linalg.LinAlgError(f"Single-precision support factorization {info}")

    def reduce(rhs):
        rhs_single = np.array(rhs, dtype=np.complex64, order="F")
        value, info = apply(values, pivots, rhs_single, lower=True, overwrite_b=True)
        if info:
            raise np.linalg.LinAlgError(f"Single-precision support solve {info}")
        return value.astype(complex)
    return reduce


def state(kernel, points, local_chi, force, max_active=1700, *, mixed=False):
    """Solve on exactly nonzero current voxels; return fields on the whole crop.

    With S=diag(sqrt(chi)) on the active voxels and J=S u, the equation is
    (I-S G_AA S)u=S F_A. Complex symmetry permits symmetric-pivot LDLᵀ.
    A full-grid FFT verifies the original residual and recovers the exterior
    field needed by the exact DBIM tangent.
    Optional single-precision factorization uses double-precision refinement
    with the original FFT and the same current-residual acceptance check.
    """
    contrast = np.asarray(local_chi).ravel()
    nvox = len(contrast)
    if len(points) != nvox or nvox != kernel.n**3 or force.ndim != 2 or len(force) != 3*nvox:
        raise ValueError("Crop coordinates, contrast, force and FFT kernel must share one grid")
    nsrc = force.shape[1]
    scalar = kernel.k**2 * kernel.h**3 / (4 * np.pi)
    active = np.flatnonzero(contrast != 0)
    if len(active) > max_active or not np.isfinite(contrast).all():
        return _original(kernel, contrast, force, scalar, active)
    base = dict(state_unknowns=3*nvox, state_active_voxels=len(active),
                state_factor_unknowns=3*len(active), state_residual=0.)
    if not len(active):
        return np.zeros((nsrc, nsrc), dtype=complex), force.copy(), base
    weights = np.sqrt(contrast[active].astype(complex))
    signature = np.repeat(weights, 3)[:, None]
    indexes = (3 * active[:, None] + np.arange(3)[None]).ravel()
    local_force = force[indexes]
    t0 = perf_counter()
    system = _restrict(kernel, active, weights, np.complex64 if mixed else complex)
    rhs = np.asfortranarray(signature * local_force)
    receipt = dict(direct_assembly_seconds=perf_counter()-t0, direct_factorizations=1,
                   direct_factor_rhs=nsrc, forward_rhs=nsrc)
    t1 = perf_counter()
    try:
        if mixed:
            reduce = _factor_single(system)
            u = reduce(rhs)
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=LinAlgWarning)
                u = solve(system, rhs, assume_a="sym", lower=True, check_finite=False,
                          overwrite_a=True, overwrite_b=True)
    except (np.linalg.LinAlgError, LinAlgWarning):
        receipt.update(direct_factor_seconds=perf_counter()-t1, direct_rejected=1)
        return _original(kernel, contrast, force, scalar, active, receipt)
    receipt["direct_factor_seconds"] = perf_counter()-t1
    current = np.zeros_like(force, dtype=complex)
    t2 = perf_counter()
    repeated = np.repeat(contrast[active], 3)[:, None]
    rhs_norm = np.linalg.norm(repeated * local_force, axis=0)
    attempts = 3 if mixed else 1
    for iteration in range(attempts):
        current_active = signature * u
        current[indexes] = current_active
        field = force + kernel.apply(current)
        current_defect = current_active - repeated * field[indexes]
        residual = float(np.max(np.linalg.norm(current_defect, axis=0) / np.maximum(rhs_norm, 1e-30)))
        if not np.isfinite(residual) or residual <= (1e-10 if mixed else 3e-8) or iteration + 1 == attempts:
            break
        receipt["direct_factor_rhs"] += nsrc
        try:
            u += reduce(signature * field[indexes] - u)
        except np.linalg.LinAlgError:
            residual = float("inf")
            break
    receipt.update(green_rhs=nsrc * (iteration + 1), direct_refinement_steps=iteration,
                   direct_field_seconds=perf_counter()-t2)
    if not np.isfinite(residual) or residual > 3e-8:
        receipt["direct_rejected"] = 1
        return _original(kernel, contrast, force, scalar, active, receipt)
    base.update(receipt, state_residual=residual)
    return scalar * (local_force.T @ current_active), field, base
