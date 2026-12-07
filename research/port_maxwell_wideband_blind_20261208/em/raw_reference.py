"""Recover the fixed empty response from raw waves at known passive loads."""

import numpy as np
from scipy.optimize import least_squares

from blind_models import apply_load, rf_terms, shunt_states
from pec_vie import part_hermitian


def deembed_admittance(waves, array, block):
    """One reciprocal DUT admittance per known load, in the same RF reference plane."""
    states = shunt_states(array, block)
    size = array.nport
    if waves.shape != (len(states), size, size):
        raise ValueError(f"{block} requires {len(states)} complete {size}-port standard wave matrices")
    identity = np.eye(size)
    direct, tracking, match = rf_terms(array, block)
    matrices = []
    for wave, load in zip(waves, states, strict=True):
        right = np.linalg.solve(tracking, wave - direct)
        tracked = np.linalg.solve(tracking, right.T).T
        scattering = np.linalg.solve(identity + tracked @ match, tracked)
        u = (2 * np.linalg.solve(identity + scattering, identity) - identity) / array.reference - load
        matrices.append((u + u.T) / 2)
    return np.stack(matrices)


def fixed_background(waves, array, block, *, sigma=None):
    """Fit once in raw GLS with a known error box, then freeze the empty impedance.

    A value of None for sigma describes exact calibration (the synthetic blind
    contract). For a noisy reference, sigma is the independent complex RMS of
    each standard wave. The reference fit never sees the target.
    """
    candidates = deembed_admittance(waves, array, block)
    size = array.nport
    triangle = np.triu_indices(size)
    initial = candidates.mean(axis=0)
    if sigma is None:
        if not np.allclose(candidates, initial, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{block} raw standards disagree under exact calibration")
        z = np.linalg.inv(initial)
    else:
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Reference wave RMS must be positive")
        first, second = triangle
        count = len(first)
        shapes = np.zeros((count, size, size))
        shapes[np.arange(count), first, second] = 1.
        shapes[np.arange(count), second, first] = 1.
        directions = np.concatenate((shapes, 1j * shapes))
        zero = np.zeros((size, size), complex)

        def evaluate(x, jacobian=False):
            z = np.einsum("p,pij->ij", x, directions)
            if jacobian:
                _, differential = apply_load(z, zero, array, block, tangent=directions)
                j = np.moveaxis(differential[:, :, first, second], 1, -1).reshape(-1, len(x)) / sigma
                return np.concatenate((j.real, j.imag))
            predicted, _ = apply_load(z, zero, array, block)
            residual = ((predicted - waves)[:, first, second] / sigma).ravel()
            return np.concatenate((residual.real, residual.imag))

        z0 = np.linalg.inv(initial)[triangle]
        result = least_squares(evaluate, np.r_[z0.real, z0.imag], jac=lambda x: evaluate(x, True),
                               max_nfev=40, x_scale="jac")
        if not result.success:
            raise ValueError(f"{block} fixed-background GLS did not converge: {result.message}")
        z = np.einsum("p,pij->ij", result.x, directions)
    if np.linalg.eigvalsh(part_hermitian(z))[0] <= 0:
        raise ValueError(f"{block} fitted empty impedance is not strictly passive")
    return z
