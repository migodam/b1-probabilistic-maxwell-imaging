"""FFT realization of the archived three-component cubical Galerkin PEC VIE."""

from ctypes import CDLL, c_size_t, c_void_p
from functools import lru_cache
from pathlib import Path
import os
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.fft import fftn, ifftn
from scipy.linalg import norm

HERE = Path(__file__).resolve().parent
PEC = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
sys.path.insert(0, str(PEC))
import forward as parent


LIBRARY = HERE.parents[1] / ".artifacts" / HERE.name / "a_pcb" / "pcb_dyadic.dylib"
if LIBRARY.is_file():
    DYADIC = CDLL(str(LIBRARY)).pcb_dyadic
    DYADIC.argtypes = [c_size_t, c_size_t, *([c_void_p] * 5)]
    DYADIC.restype = None
else:
    DYADIC = None


def contract(direct, image, spectrum, reflected):
    if DYADIC is None:
        result = np.einsum("xyzab,rxyzb->rxyza", direct, spectrum)
        result += np.einsum("xyzab,rxyzb->rxyza", image, reflected)
        return result
    source = tuple(np.ascontiguousarray(item) for item in (direct, image, spectrum, reflected))
    result = np.empty(spectrum.shape, dtype=complex)
    DYADIC(np.prod(spectrum.shape[1:4]), len(spectrum),
           *(item.ctypes.data for item in (*source, result)))
    return result


def padded(n, data):
    result = np.zeros((2 * n,) * 3 + (3, 3), complex)
    offsets = np.arange(-n + 1, n)
    result[np.ix_(offsets, offsets, offsets)] = data
    return fftn(result, axes=(0, 1, 2))


@lru_cache(maxsize=4)
def kernels(n, frequency, order):
    pilot = parent._pilot(frequency)
    h = parent.VECTOR_WIDTH / n
    index = np.moveaxis(np.indices((n,) * 3), 0, -1)
    close = np.max(index, axis=-1) <= 1
    positive = np.empty((n,) * 3 + (3, 3), complex)
    positive[~close] = pilot.average_green(h * index[~close], h, h, order)
    for i, j, k in np.argwhere(close):
        if i == j == k == 0:
            positive[i, j, k] = pilot.cube_self(h, order + 2)
        else:
            positive[i, j, k] = pilot.touching_pair(h * np.array([i, j, k]), h, order + 2)
    displacement = np.moveaxis(np.indices((2 * n - 1,) * 3) - n + 1, 0, -1)
    x, y, z = np.moveaxis(np.abs(displacement), -1, 0)
    signs = np.where(displacement < 0, -1., 1.)
    direct = positive[x, y, z] * signs[..., :, None] * signs[..., None, :]
    ir = np.moveaxis(np.indices((n, n, 2 * n - 1)), 0, -1)
    reflected = pilot.average_green(h * ir + [0., 0., 2 * parent.VECTOR_CENTER[2] - (n - 1) * h], h, h, order)
    signs[..., 2] = 1.
    image = reflected[x, y, displacement[..., 2] + n - 1]
    image *= signs[..., :, None] * signs[..., None, :] * pilot.IMAGE
    return padded(n, direct * h**3), padded(n, image * h**3), h**3 * positive[0, 0, 0, 0, 0]


class Fixture:
    def __init__(self, n, frequency=1., motion_mm=0., holdout=False, order=3):
        self.n = n
        self.shape = (n,) * 3
        self.frequency = float(frequency)
        self.order = order
        self.ports = 14 if holdout else 12
        h = parent.VECTOR_WIDTH / n
        wave_mm = 299792458e3 / 4e9
        self.voxel = h**3
        offsets = (np.arange(n) - (n - 1) / 2) * h
        self.axes = tuple(offsets + center for center in parent.VECTOR_CENTER)
        centers = np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape(-1, 3)
        nominal = np.asarray(parent.VECTOR_SITES[:self.ports // 2])
        sites = nominal.copy()
        # The independent receiving station, sample and PEC plane stay fixed.
        sites[:6] += (motion_mm / wave_mm) * np.array([.48, -.36, .80])
        site_ids = np.repeat(np.arange(len(sites)), 2)
        pol = np.asarray(parent.VECTOR_POLARIZATIONS[:len(sites)]).ravel()
        pilot = parent._pilot(self.frequency)
        self.beta = -1j * pilot.OMEGA
        self.direct, self.image, self.diagonal = kernels(n, self.frequency, order)
        self.reverse = (-np.arange(2 * n)) % (2 * n)
        self.phase = np.exp(-2j * np.pi * np.arange(2 * n) * (n - 1) / (2 * n))[None, None, None, :, None]
        blocks = pilot.background_green(centers, sites, h, parent.VECTOR_APERTURE, order, True)
        self.rhs = np.ascontiguousarray(blocks[:, site_ids, :, pol]
                                        .reshape(self.ports, *self.shape, 3))
        pivot = parent._vector_coupling(parent._pilot(1.), nominal, 5)
        radiation = parent._vector_coupling(pilot, sites, 5)
        c = radiation[site_ids[:, None], site_ids, pol[:, None], pol]
        fixed = pivot[site_ids, site_ids, pol, pol]
        self.empty = np.diag(parent.VECTOR_LOCAL_R + 1j * parent.VECTOR_GAIN * fixed.imag) - parent.VECTOR_GAIN * c
        self.last_iteration = 0
        self.last_residual = 0.

    def apply(self, current):
        spectrum = fftn(current, s=(2 * self.n,) * 3, axes=(1, 2, 3))
        reflected = spectrum[:, :, :, self.reverse, :] * self.phase
        result = contract(self.direct, self.image, spectrum, reflected)
        field = ifftn(result, axes=(1, 2, 3))
        return np.ascontiguousarray(field[:, :self.n, :self.n, :self.n, :])

    def field(self, x, initial=None, tolerance=1e-9):
        polarization = self.beta * np.asarray(x).reshape(1, *self.shape, 1)
        if not np.any(polarization):
            self.last_iteration, self.last_residual = 0, 0.
            return self.rhs
        diagonal_inv = 1. / (1 - self.diagonal * polarization)

        def op(e):
            return e - self.apply(polarization * e)

        def dot(a, b):
            return np.sum(a.conj() * b, axis=(1, 2, 3, 4), keepdims=True)

        e = self.rhs.copy() if initial is None else initial.copy()
        r = self.rhs - op(e)
        left = r.copy()
        scale = np.maximum(np.sqrt(dot(self.rhs, self.rhs).real), 1e-300)
        v, p = np.zeros_like(r), np.zeros_like(r)
        rho_old, alpha, omega = 1., 1., 1.
        for iteration in range(1, 151):
            valid = np.sqrt(dot(r, r).real) > tolerance * scale
            if not np.any(valid):
                break
            rho = dot(left, r)
            ratio = np.divide(rho, rho_old, out=np.zeros_like(rho), where=valid)
            beta = np.divide(ratio * alpha, omega, out=np.zeros_like(rho), where=valid)
            p = np.where(valid, r + beta * (p - omega * v), 0.)
            phat = diagonal_inv * p
            v = op(phat)
            alpha = np.divide(rho, dot(left, v), out=np.zeros_like(rho), where=valid)
            s = r - alpha * v
            extend = np.sqrt(dot(s, s).real) > tolerance * scale
            e += alpha * phat
            if not np.any(extend):
                break
            shat = diagonal_inv * np.where(extend, s, 0.)
            t = op(shat)
            omega = np.divide(dot(t, s), dot(t, t), out=np.ones_like(rho), where=extend)
            e += omega * shat
            r = s - omega * t
            rho_old = rho
        residual = self.rhs - op(e)
        relative = np.sqrt(dot(residual, residual).real) / scale
        self.last_residual = float(np.max(relative))
        self.last_iteration = iteration
        if not self.last_residual <= 5 * tolerance:
            raise ArithmeticError(f"PEC VIE BiCGSTAB residual {self.last_residual:g} on {self.n}^3 after {iteration} loops")
        return e

    def impedance(self, x, field=None):
        e = self.field(x) if field is None else field
        coefficient = -parent.VECTOR_GAIN * self.voxel * self.beta
        current = e * np.asarray(x).reshape(1, *self.shape, 1)
        z = self.empty + coefficient * self.rhs.reshape(self.ports, -1) @ current.reshape(self.ports, -1).T
        return (z + z.T) / 2

    def jacobian(self, field):
        e = field.reshape(self.ports, -1, 3)
        coefficient = -parent.VECTOR_GAIN * self.voxel * self.beta
        return coefficient * np.einsum("imc,jmc->ijm", e, e)


def check():
    rng = np.random.default_rng(456)
    n = 6
    fft = Fixture(n)
    dense = parent.build("3d")
    current = rng.normal(size=(2, n, n, n, 3)) + 1j * rng.normal(size=(2, n, n, n, 3))
    contrast = rng.uniform(0, 3, fft.shape)
    basis = fft.field(contrast)
    z = fft.impedance(contrast, basis)
    reference, tangent = dense.forward(contrast, jac=True)
    ratios = {
        "kernel_relative_error": norm(fft.apply(current).reshape(2, -1) - current.reshape(2, -1) @ dense._g.T)
                                 / norm(current.reshape(2, -1) @ dense._g.T),
        "port_z_relative_error": norm(z - reference) / norm(reference),
        "material_jacobian_relative_error": norm(fft.jacobian(basis) - tangent) / norm(tangent),
        "iterative_state_residual": fft.last_residual,
    }
    if max(ratios.values()) > 1e-7:
        raise ArithmeticError(ratios)
    return ratios


if __name__ == "__main__":
    print(check())
