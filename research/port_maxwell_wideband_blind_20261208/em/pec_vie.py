"""Finite-port Maxwell in a single infinite PEC half-space, exp(-i omega t)."""

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, gmres


HERE = Path(__file__).resolve().parent
ARCHIVED_GREEN = HERE.parents[2] / "research/port_maxwell_vector_20261206/pilot_open_pec.py"
XYZ = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]])
REFLECTION = np.array([1., 1., -1.])
IMAGE = -REFLECTION


def green_at(frequency, eps_background):
    """Reuse the audited cubical contact, touching and ordinary dyadic integrals."""
    spec = importlib.util.spec_from_file_location("polar_cube_kernel", ARCHIVED_GREEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OMEGA = 2 * np.pi * frequency
    module.EB = eps_background
    module.K2 = module.OMEGA**2 * eps_background
    module.KB = np.sqrt(module.K2)
    module.reference_average_green = module.average_green

    def average_green(displacements, test, source, order):
        """Accumulate the six dyadic moments before forming each 3×3 block."""
        displacements = np.asarray(displacements)
        flat = displacements.reshape(-1, 3)
        offsets, weights = module.regular_pair_rule(test, source, order)
        out = np.empty((len(flat), 3, 3), complex)
        batch = max(1, 48_000 // len(weights))
        for start in range(0, len(flat), batch):
            where = slice(start, start + batch)
            x, y, z = (flat[where, :, None] + offsets.T[None]).transpose(1, 0, 2)
            r2 = x*x + y*y + z*z
            r = np.sqrt(r2)
            near = (1j * module.KB / r - 1 / r2) / module.K2
            base = (1j * module.OMEGA / (4 * np.pi)) * np.exp(1j * module.KB * r) / r * weights
            transverse = np.sum(base * (1 + near), axis=1)
            radial = base * (-1 - 3 * near) / r2
            for i, j in XYZ:
                first, last = (x, y, z)[i], (x, y, z)[j]
                use = np.sum(radial * first * last, axis=1)
                if i == j:
                    use += transverse
                out[where, i, j] = out[where, j, i] = use
        return out.reshape(displacements.shape[:-1] + (3, 3))

    module.average_green = average_green
    return module


@dataclass
class Array:
    centers: np.ndarray
    widths: np.ndarray
    axes: np.ndarray
    loss: float
    reference: float

    @property
    def nport(self):
        return len(self.centers) * self.axes.shape[1]

    @property
    def polarization(self):
        return np.tile(np.arange(self.axes.shape[1]), len(self.centers))


class MirrorFFT:
    """Pulse Galerkin. The mirror term is a second convolution of a parity image."""

    def __init__(self, n, width, center, green, order, workers=1):
        self.n = n
        self.h = h = width / n
        self.workers = workers
        self.shape = (n,) * 3
        padded = fft.next_fast_len(2 * n - 1)
        self.fft_shape = (padded,) * 3
        idx = np.arange(-(n - 1), n)
        pos = np.arange(n)
        octant = self.grid(pos)
        offsets = self.grid(idx)
        grid_idx = np.ix_(idx % padded, idx % padded, idx % padded)
        local = np.max(octant, axis=-1) <= 1
        tables = np.empty((n, n, n, 3, 3), complex)
        tables[~local] = green.average_green(h * octant[~local], h, h, order)
        for xyz in octant[local]:
            i = tuple(xyz)
            if np.any(xyz):
                tables[i] = green.touching_pair(h * xyz, h, order + 2)
            else:
                tables[i] = green.cube_self(h, order + 2)

        signs = np.where(offsets < 0, -1., 1.)
        lookup = tuple(np.moveaxis(np.abs(offsets), -1, 0))
        direct = tables[lookup]
        self.diagonal = direct[n - 1, n - 1, n - 1] * h**3
        self.direct = self.spectrum(direct, signs, grid_idx)

        image_grid = np.stack(np.meshgrid(pos, pos, idx, indexing="ij"), axis=-1)
        image_delta = h * image_grid + np.array([0, 0, 2 * center[2]])
        image = green.average_green(image_delta, h, h, order)
        signed_xy = np.abs(offsets)
        signed_xy[..., 2] = offsets[..., 2] + n - 1
        signs[..., 2] = 1
        self.image = self.spectrum(image[tuple(np.moveaxis(signed_xy, -1, 0))], signs, grid_idx)

    @staticmethod
    def grid(axis):
        return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)

    def spectrum(self, matrix, signs, inds):
        kernels = np.zeros((6, *self.fft_shape), complex)
        for index, (i, j) in enumerate(XYZ):
            kernels[index][inds] = self.h**3 * matrix[..., i, j] * signs[..., i] * signs[..., j]
        return fft.fftn(kernels, axes=(-3, -2, -1), workers=self.workers)

    @staticmethod
    def multiply(hat, kernel, out):
        x, y, z = hat[:, 0], hat[:, 1], hat[:, 2]
        xx, yy, zz, xy, xz, yz = kernel
        out[:, 0] += xx * x + xy * y + xz * z
        out[:, 1] += xy * x + yy * y + yz * z
        out[:, 2] += xz * x + yz * y + zz * z

    def apply(self, current):
        source = np.moveaxis(current.reshape(-1, *self.shape, 3), -1, 1)
        transformed = fft.fftn(source, s=self.fft_shape, axes=(-3, -2, -1), workers=self.workers)
        out = np.zeros_like(transformed)
        self.multiply(transformed, self.direct, out)
        length = self.fft_shape[-1]
        bins = np.arange(length)
        reversed_hat = transformed[..., (-bins) % length]
        phase = np.exp(-2j * np.pi * bins * (self.n - 1) / length)
        reversed_hat *= phase * IMAGE[None, :, None, None, None]
        self.multiply(reversed_hat, self.image, out)
        field = fft.ifftn(out, axes=(-3, -2, -1), workers=self.workers)
        n = self.n
        return np.moveaxis(field[:, :, :n, :n, :n], 1, -1).reshape(len(current), -1, 3)


def circuit_impedance(green, array, aperture_order, tuning=None, frequency=1.):
    """Reciprocal, finite-cube self/mutual impedance plus physical series elements."""
    n_site = len(array.centers)
    n_pol = array.axes.shape[1]
    mutual = np.empty((array.nport, array.nport), complex)
    for i in range(n_site):
        r, a = array.centers[i], array.widths[i]
        for j in range(i + 1):
            p, b = array.centers[j], array.widths[j]
            if i == j:
                direct = green.cube_self(a, aperture_order + 2)
            else:
                direct = green.average_green(r - p, a, b, aperture_order)
            image = green.average_green(r - p * REFLECTION, a, b, aperture_order) * IMAGE
            block = array.axes[i] @ (direct + image) @ array.axes[j].T
            m, n = slice(i * n_pol, (i + 1) * n_pol), slice(j * n_pol, (j + 1) * n_pol)
            mutual[m, n] = block
            mutual[n, m] = block.T

    if tuning is None:
        tuning = mutual.diagonal().imag.copy()
    # Positive reactance is a series capacitor in the chosen time convention.
    series_imag = np.where(tuning >= 0, tuning / frequency, tuning * frequency)
    z_background = np.diag(array.loss + 1j * series_imag) - mutual
    return z_background, tuning


def aperture_fields(green, points, width, array, aperture_order, *, cell_rule="averaged"):
    blocks = []
    surface = cell_rule.startswith("surface")
    if surface:
        from aperture_surface import surface_average
    for center, source_width, axes in zip(array.centers, array.widths, array.axes):
        average = width if cell_rule == "averaged" else 0.
        if surface:
            direct = surface_average(points - center, source_width, green, aperture_order)
            image = surface_average(points - center * REFLECTION, source_width, green, aperture_order) * IMAGE
        else:
            direct = green.average_green(points - center, average, source_width, aperture_order)
            image = green.average_green(points - center * REFLECTION, average, source_width, aperture_order) * IMAGE
        blocks.append((direct + image) @ axes.T)
    result = np.concatenate(blocks, axis=2)
    if cell_rule in ("helmholtz_average", "surface_helmholtz"):
        # The ordinary field solves scalar Helmholtz componentwise off each aperture support.
        result *= 1 - green.K2 * width**2 / 24
    return result


def batch_dot(x, y):
    return np.einsum("pvi,pvi->p", x.conj(), y)


def batch_krylov(apply, rhs, start, tolerance, maxiter):
    """BiCGStab with separate scalars and stop tests for the individual mode columns."""
    solution = start.copy()
    residual = rhs - apply(solution)
    shadow = residual.copy()
    rhs_norm = np.sqrt(batch_dot(rhs, rhs).real)
    error = np.sqrt(batch_dot(residual, residual).real) / rhs_norm
    eligible = np.isfinite(error) & (error > tolerance)
    direction = np.zeros_like(rhs)
    image = np.zeros_like(rhs)
    previous = np.ones(len(rhs), dtype=complex)
    alpha = np.ones_like(previous)
    omega = np.ones_like(previous)
    for step in range(1, maxiter + 1):
        active = np.flatnonzero(eligible)
        if not len(active):
            return solution, error, step - 1
        r = residual[active]
        dot = batch_dot(shadow[active], r)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = (dot / previous[active]) * (alpha[active] / omega[active])
        direction[active] = r + beta[:, None, None] * (direction[active] - omega[active, None, None] * image[active])
        previous[active] = dot
        image[active] = apply(direction[active])
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha[active] = dot / batch_dot(shadow[active], image[active])
        partial = r - alpha[active, None, None] * image[active]
        error[active] = np.sqrt(batch_dot(partial, partial).real) / rhs_norm[active]
        solution[active] += alpha[active, None, None] * direction[active]
        remaining = error[active] > tolerance
        eligible[active] = np.isfinite(error[active]) & remaining
        active, partial = active[eligible[active]], partial[eligible[active]]
        if not len(active):
            continue
        second = apply(partial)
        with np.errstate(divide="ignore", invalid="ignore"):
            omega[active] = batch_dot(second, partial) / batch_dot(second, second).real
        solution[active] += omega[active, None, None] * partial
        residual[active] = partial - omega[active, None, None] * second
        error[active] = np.sqrt(batch_dot(residual[active], residual[active]).real) / rhs_norm[active]
        eligible[active] = np.isfinite(error[active]) & (error[active] > tolerance)
    return solution, error, maxiter


class Fixture:
    def __init__(self, n, width, center, array, *, frequency=1., eps=1.+.01j,
                 kernel_order=4, port_order=6, circuit_order=14, workers=1,
                 tuning=None, cell_rule="averaged", kernel_type=MirrorFFT):
        self.n = n
        self.width = width
        self.center = np.array(center)
        self.h = width / n
        self.frequency = frequency
        self.array = array
        green = green_at(frequency, eps)
        self.omega = green.OMEGA
        self.points = (MirrorFFT.grid(np.arange(n)).reshape(-1, 3) - (n - 1) / 2) * self.h + self.center
        self.kernel = kernel_type(n, width, self.center, green, kernel_order, workers)
        self.background, self.tuning = circuit_impedance(green, array, circuit_order, tuning, frequency)
        b = aperture_fields(green, self.points, self.h, array, port_order, cell_rule=cell_rule)
        self.drive = b
        self.rx = -self.h**3 * b.reshape(-1, array.nport).T
        self.metal = None
        if os.environ.get("PM_MAXWELL_METAL") == "1":
            from pec_metal import MetalKernel
            self.metal = MetalKernel(self.kernel)

    def state(self, contrast, *, tolerance=3e-9, maxiter=160, start=None, batch=4):
        if not np.any(contrast):
            return np.zeros_like(self.background), self.drive, 0., 0
        x = -1j * self.omega * np.asarray(contrast)
        rhs = np.moveaxis(self.drive, -1, 0)
        solution = np.empty_like(rhs)
        pinv = np.linalg.inv(np.eye(3) - self.kernel.diagonal @ x)

        def apply(fields):
            currents = np.einsum("vij,pvj->pvi", x, fields)
            return fields - self.kernel.apply(currents)

        def precondition(fields):
            return np.einsum("vij,pvj->pvi", pinv, fields)

        def preconditioned(fields):
            return precondition(apply(fields))

        duration = 0
        initial = rhs if start is None else np.moveaxis(start, -1, 0)
        batch = min(batch, max(1, 2_400_000 // np.prod(self.kernel.fft_shape)))
        for begin in range(0, len(rhs), batch):
            group = slice(begin, min(begin + batch, len(rhs)))
            if self.metal is None:
                values, _, steps = batch_krylov(preconditioned, precondition(rhs[group]), initial[group],
                                               tolerance / 4, maxiter)
                duration = max(duration, steps)
            else:
                # Restart corrections on an independently evaluated complex128 residual.
                values = initial[group].copy()
                steps = 0
                for _ in range(3):
                    residual = rhs[group] - apply(values)
                    errors = np.linalg.norm(residual.reshape(len(values), -1), axis=1)
                    reference = np.linalg.norm(rhs[group].reshape(len(values), -1), axis=1)
                    targets = errors > tolerance/2 * reference
                    if not np.any(targets):
                        break
                    rr = residual[targets] / errors[targets, None, None]
                    correction, corrections = self.metal.correction(x, pinv, rr)
                    values[targets] += errors[targets, None, None] * correction
                    steps += corrections
                duration = max(duration, steps)
            solution[group] = values
        errors = np.linalg.norm((apply(solution) - rhs).reshape(len(rhs), -1), axis=1)
        errors /= np.linalg.norm(rhs.reshape(len(rhs), -1), axis=1)
        errors[~np.isfinite(errors)] = np.inf
        if np.any(errors > tolerance):
            dimension = 3 * len(x)
            op = LinearOperator((dimension, dimension),
                                matvec=lambda v: apply(v.reshape(1, -1, 3)).ravel(), dtype=complex)
            pre = LinearOperator(op.shape, matvec=lambda v: precondition(v.reshape(1, -1, 3)).ravel(), dtype=complex)
            for p in np.flatnonzero(errors > tolerance):
                flat, info = gmres(op, rhs[p].ravel(), M=pre, restart=36, maxiter=15, rtol=tolerance)
                solution[p] = flat.reshape(-1, 3)
                errors[p] = np.linalg.norm(op @ flat - rhs[p].ravel()) / np.linalg.norm(rhs[p])
                if info != 0 or errors[p] > tolerance * 1.04:
                    raise ArithmeticError(f"source {p} failed to reach VIE residual target: {errors[p]:.3e}")

        current = np.einsum("vij,pvj->pvi", x, solution).reshape(len(rhs), -1)
        dz = self.rx @ current.T
        return dz, np.moveaxis(solution, 0, -1), float(max(errors)), duration


def part_hermitian(a):
    return (a + a.conj().T) / 2


def compute_waves(z, dz, zref, shunt=None, polarizations=None, *, drop_feedback=False):
    """All arrays are at the same reference plane. Shunt is in native admittance units."""
    eye = np.eye(len(z))
    background = np.linalg.inv(z)
    if drop_feedback:
        u = background - background @ dz @ background
    else:
        u = np.linalg.inv(z + dz)
    if polarizations is not None:
        block = polarizations[:, None] == polarizations[None, :]
        u = background + (u - background) * block
    if shunt is not None:
        u = u + shunt
    waves = 2 * np.linalg.inv(eye + zref * u) - eye
    return waves


def gate(d_g, d_a, pairs, sigma):
    grid, ablation = d_g[pairs], d_a[pairs]
    denominator = np.linalg.norm(grid) * np.linalg.norm(ablation)
    return {
        "grid_sigma": float(np.sqrt(np.mean(abs(grid)**2)) / sigma),
        "omission_sigma": float(np.sqrt(np.mean(abs(ablation)**2)) / sigma),
        "combined_sigma": float(np.sqrt(np.mean(abs(grid + ablation)**2)) / sigma),
        "whitened_cosine": float(np.vdot(grid, ablation).real / denominator) if denominator else None,
    }
