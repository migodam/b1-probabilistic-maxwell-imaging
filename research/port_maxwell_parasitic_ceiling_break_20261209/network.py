"""Reciprocal power waves at a real, common 50-ohm reference plane."""

import numpy as np


def z_to_s(z, jac=None):
    z = np.asarray(z)
    identity = np.eye(z.shape[-1])
    transfer = np.linalg.solve(z + identity, np.broadcast_to(identity, z.shape))
    scattering = identity - 2 * transfer
    if jac is None:
        return scattering, None
    sensitivity = np.einsum('...ai,...ijq,...jb->...abq',
                            transfer, jac, transfer, optimize=True)
    return scattering, 2 * sensitivity


def passive_indices(n, active):
    return np.flatnonzero(~np.isin(np.arange(n), active))


def load_transfer(scattering, active, gamma):
    """Port incident waves for unit excitation at the active ports."""
    active = np.asarray(active, dtype=int)
    passive = passive_indices(len(scattering), active)
    gamma = np.atleast_2d(np.asarray(gamma, dtype=complex))
    if gamma.shape[1] != len(passive):
        raise ValueError('gamma must contain the sorted complement of active ports')
    transfer = np.zeros((len(gamma), len(scattering), len(active)), complex)
    transfer[:, active, :] = np.eye(len(active))
    if len(passive):
        sba = scattering[np.ix_(passive, active)]
        sbb = scattering[np.ix_(passive, passive)]
        transfer[:, passive] = np.linalg.solve(
            np.eye(len(passive)) - gamma[:, :, None] * sbb,
            gamma[:, :, None] * sba,
        )
    return transfer


def load(scattering, active, gamma, jac=None):
    """Return the active waves and their derivative for each diagonal load."""
    transfer = load_transfer(scattering, active, gamma)
    wave = scattering[np.asarray(active)] @ transfer
    if jac is None:
        return wave, None
    n, _, m = jac.shape
    na = len(active)
    first = transfer.transpose(0, 2, 1).reshape(-1, n) @ jac.reshape(n, -1)
    first = first.reshape(-1, na, n, m).transpose(0, 3, 1, 2)
    derivative = (first @ transfer[:, None]).transpose(0, 2, 3, 1)
    return wave, derivative


def exterior(scattering, active, series_impedance, jac=None):
    """Switch only a passive series load on each already-accessible active line."""
    active = np.asarray(active)
    reduced = scattering[np.ix_(active, active)]
    identity = np.eye(len(active))
    inverse = np.linalg.solve(identity - reduced, identity)
    z = 2 * inverse - identity
    z_by_pattern = z + identity * np.asarray(series_impedance)[:, None, :]
    if jac is None:
        return z_to_s(z_by_pattern)
    dz = 2 * np.einsum('ai,ijq,jb->abq',
                       inverse, jac[active[:, None], active], inverse, optimize=True)
    return z_to_s(z_by_pattern, np.broadcast_to(dz, (*z_by_pattern.shape, dz.shape[-1])))


def upper(wave):
    a, b = np.triu_indices(wave.shape[-1])
    return wave[..., a, b]


def upper_jac(jac):
    a, b = np.triu_indices(jac.shape[-2])
    return jac[..., a, b, :]


def real_rows(jac):
    flat = jac.reshape(-1, jac.shape[-1])
    return np.concatenate((flat.real, flat.imag), axis=0)


def cable(wave, log_d):
    d = np.exp(log_d)
    return d[:, None] * wave * d[None, :]


def gamma_to_z(gamma):
    return (1 + gamma) / (1 - gamma)
