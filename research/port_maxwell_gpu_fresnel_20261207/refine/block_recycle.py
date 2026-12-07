"""Rank-revealing block GMRES and physical-coordinate GCRO harmonic recycling."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig


def to_host(xp, array):
    return np.asarray(array) if xp is np else xp.asnumpy(array)


def basis_factor(xp, columns, relative=4e-6):
    """Thin QR followed by a small SVD so near-dependent block RHS are safe."""
    if not columns.shape[1]:
        return columns, columns[:0]
    q, r = xp.linalg.qr(columns, mode="reduced")
    u, s, vh = np.linalg.svd(to_host(xp, r), full_matrices=False)
    keep = s > (relative*s[0] if s.size else 0)
    return (q @ xp.asarray(u[:, keep], dtype=columns.dtype),
            xp.asarray(s[keep, None] * vh[keep], dtype=columns.dtype))


@dataclass
class Recycle:
    """Columns U and C satisfy M U=C, C^H C=I for one material state."""
    directions: object
    images: object
    green_images: object = None

    @property
    def rank(self):
        return self.images.shape[1]


def orthonormal_pair(xp, directions, images, green_images=None):
    if not images.shape[1]:
        return None
    q, r = xp.linalg.qr(images, mode="reduced")
    u, s, vh = np.linalg.svd(to_host(xp, r), full_matrices=False)
    keep = s > 4e-6 * s[0]
    if not np.any(keep):
        return None
    coefficients = vh.conj().T[:, keep] / s[keep]
    c = q @ xp.asarray(u[:, keep], dtype=images.dtype)
    transform = xp.asarray(coefficients, dtype=images.dtype)
    u_physical = directions @ transform
    g_physical = None if green_images is None else green_images @ transform
    return Recycle(u_physical, c, g_physical)


def refresh_recycle(xp, state_op, recycle, contrast=None):
    """Revalidate physical vectors at a new anchor; costs one M application per column."""
    if recycle is None:
        return None
    u = recycle.directions
    g = recycle.green_images
    if g is not None and contrast is not None:
        return orthonormal_pair(xp, u, u - contrast[:, None]*g, g)
    return orthonormal_pair(xp, u, state_op(u.T).T, g)


def harmonic_recycle(xp, directions, images, keep, green_images=None):
    if keep <= 0 or not images.shape[1]:
        return None
    # The trial space is in physical currents, independent of the right preconditioner.
    # Test M*S*y - theta*S*y against range(M*S).
    h = to_host(xp, images.conj().T @ images).astype(np.complex128)
    k = to_host(xp, images.conj().T @ directions).astype(np.complex128)
    values, vectors = eig(h, k, check_finite=False)
    eligible = np.flatnonzero(np.isfinite(values) & (abs(values) > 1e-10))
    if not len(eligible):
        return None
    small = eligible[np.argsort(abs(values[eligible]))[:keep]]
    coeff = xp.asarray(vectors[:, small], dtype=directions.dtype)
    g = None if green_images is None else green_images @ coeff
    return orthonormal_pair(xp, directions @ coeff, images @ coeff, g)


def block_gmres(xp, state_op, right_action, rhs, *, recycle=None, keep=0, restart_cols=24,
                max_column_mvp=240, rtol=5e-6, state_with_green=None):
    """Solve a block of row-layout sources with the original Maxwell residual.

    Search directions live in physical currents. In full arithmetic the
    computed pair K=M*S is exact, including after projection of old modes.
    Recycling across a new material must first use refresh_recycle().
    """
    b = rhs.T
    state = xp.zeros_like(b)
    residual = b.copy()
    scales = xp.linalg.norm(b, axis=0)
    threshold = rtol * scales
    work = 0
    diagnostics = {"operator_rhs": 0, "preconditioner_rhs": 0, "cycles": 0,
                   "recycle_seed_rank": 0 if recycle is None else recycle.rank}
    cache_green = keep and state_with_green is not None
    if cache_green and recycle is not None and recycle.green_images is None:
        _, g = state_with_green(recycle.directions.T)
        recycle = Recycle(recycle.directions, recycle.images, g.T)
        diagnostics["operator_rhs"] += recycle.rank
    residual_max = np.inf

    while work < max_column_mvp:
        if recycle is not None:
            coeff = recycle.images.conj().T @ residual
            state += recycle.directions @ coeff
            residual -= recycle.images @ coeff
        relative = to_host(xp, xp.linalg.norm(residual, axis=0) / xp.where(scales > 0, scales, 1))
        residual_max = float(np.max(relative))
        if residual_max <= rtol:
            break
        if not np.all(np.isfinite(relative)):
            break

        block, r0 = basis_factor(xp, residual)
        rank = block.shape[1]
        if not rank:
            break

        limit = min(restart_cols, max_column_mvp-work)
        v = xp.empty((b.shape[0], limit + rank), dtype=b.dtype)
        directions = xp.empty((b.shape[0], limit), dtype=b.dtype)
        images = xp.empty_like(directions)
        green_images = xp.empty_like(directions) if cache_green else None
        h = xp.zeros((limit + rank, limit), dtype=b.dtype)
        v[:, :rank] = block
        i, filled, used = 0, rank, 0
        while i < filled and used < limit:
            next_i = min(filled, i + rank)
            jcount = next_i - i
            # Preserve full block columns unless the final work cap requires trimming.
            jcount = min(jcount, limit - used)
            if not jcount:
                break
            physical = right_action(v[:, i:i+jcount].T).T
            if cache_green:
                operator_value, green_value = state_with_green(physical.T)
                image, g = operator_value.T, green_value.T
            else:
                image = state_op(physical.T).T
            if recycle is not None:
                cross = recycle.images.conj().T @ image
                physical = physical - recycle.directions @ cross
                image = image - recycle.images @ cross
                if cache_green:
                    g = g - recycle.green_images @ cross
            direction_slice = slice(used, used + jcount)
            directions[:, direction_slice] = physical
            images[:, direction_slice] = image
            if cache_green:
                green_images[:, direction_slice] = g
            diagnostics["operator_rhs"] += jcount
            diagnostics["preconditioner_rhs"] += jcount
            work += jcount

            previous = v[:, :filled]
            coeff = previous.T @ image.conj()
            coeff = coeff.conj()
            update = image - previous @ coeff
            again = (previous.T @ update.conj()).conj()
            update -= previous @ again
            h[:filled, direction_slice] = coeff + again
            fresh, tail = basis_factor(xp, update)
            add = fresh.shape[1]
            h[filled:filled+add, direction_slice] = tail
            v[:, filled:filled+add] = fresh
            i = next_i
            filled += add
            used += jcount
            rank = add
            if not rank:
                break

        if used == 0:
            break
        projected = to_host(xp, h[:filled, :used]).astype(np.complex128)
        small_rhs = np.zeros((filled, b.shape[1]), dtype=np.complex128)
        small_rhs[:r0.shape[0]] = to_host(xp, r0)
        y = np.linalg.lstsq(projected, small_rhs, rcond=None)[0]
        state += directions[:, :used] @ xp.asarray(y, dtype=b.dtype)
        residual = b - state_op(state.T).T
        diagnostics["operator_rhs"] += b.shape[1]
        diagnostics["cycles"] += 1
        pending = to_host(xp, xp.linalg.norm(residual, axis=0) > threshold)
        residual_max = float(np.max(to_host(xp, xp.linalg.norm(residual, axis=0)
                                               / xp.where(scales > 0, scales, 1))))
        if keep:
            trial, tested = directions[:, :used], images[:, :used]
            trial_green = None if not cache_green else green_images[:, :used]
            if recycle is not None:
                trial = xp.concatenate((recycle.directions, trial), axis=1)
                tested = xp.concatenate((recycle.images, tested), axis=1)
                if trial_green is not None:
                    trial_green = xp.concatenate((recycle.green_images, trial_green), axis=1)
            candidate = harmonic_recycle(xp, trial, tested, keep, trial_green)
            if candidate is not None:
                recycle = candidate
        if not np.any(pending):
            break

    diagnostics["relative_residual"] = residual_max
    diagnostics["recycle_rank_return"] = 0 if recycle is None else recycle.rank
    return state.T, recycle, diagnostics

