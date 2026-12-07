import numpy as np
from scipy.fft import fftn, ifftn, next_fast_len
K = 2 * np.pi
SIDE3 = 0.8

def dyadic(offset, k):
    """SRAP free-space dyadic with an explicit frequency."""
    radius = np.linalg.norm(offset, axis=-1)
    unit = offset / radius[..., None]
    outward = unit[..., :, None] * unit[..., None, :]
    return (np.exp(1j * k * radius) / (4 * np.pi * radius))[..., None, None] * (
        k**2 * (np.eye(3) - outward)
        + (1j * k / radius - 1 / radius**2)[..., None, None] * (np.eye(3) - 3 * outward)
    )

def cube_self(h, k):
    """Cube self term by its exact dyadic trace and scalar Duffy quadrature."""
    u, w = np.polynomial.legendre.leggauss(16)
    u, v, w_coord = np.meshgrid((1 + u) / 2, (1 + u) / 2, (1 + u) / 2, indexing="ij")
    weights = np.einsum("i,j,k->ijk", w, w, w) / 8
    radius = (h / 2) * u * np.sqrt(1 + v**2 + w_coord**2)
    integral = 24 * (h / 2)**3 * np.sum(weights * u**2 * np.exp(1j * k * radius) / (4 * np.pi * radius))
    return (2 * k**2 * integral - 1) / 3

class Kernel3:
    def __init__(self, n, side=SIDE3, k=K, chart="integrated"):
        self.n, self.side, self.k = n, side, k
        self.h = side / n
        offsets = np.arange(1 - n, n)
        centers = (np.arange(n) + 0.5 - n / 2) * self.h
        self.points = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), -1).reshape(-1, 3)
        offsets_xyz = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), -1)
        off = np.any(offsets_xyz != 0, axis=-1)
        kernel = np.zeros(off.shape + (3, 3), dtype=complex)
        locations = self.h * offsets_xyz[off]
        kernel[off] = self.h**3 * dyadic(locations, k)
        if chart == "integrated":
            near = off & (np.max(abs(offsets_xyz), axis=-1) <= 2)
            xyz = self.h * offsets_xyz[near]
            u, w = np.polynomial.legendre.leggauss(4)
            points = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
            weights = np.einsum("i,j,k->ijk", w, w, w).ravel() / 8
            kernel[near] = self.h**3 * np.einsum(
                "q,xqij->xij", weights, dyadic(xyz[:, None] - 0.5 * self.h * points, k)
            )
            self.self_term = cube_self(self.h, k)
        else:
            self.self_term = -1 / 3 + 1j * k**3 * self.h**3 / (6 * np.pi)
        kernel[~off] = self.self_term * np.eye(3)
        self.pad = next_fast_len(2 * n - 1)
        ix = offsets % self.pad
        shape = (self.pad,) * 3 + (6,)
        stencil = np.zeros(shape, dtype=complex)
        r, c = np.triu_indices(3)
        stencil[np.ix_(ix, ix, ix)] = kernel[..., r, c]
        self.hat = fftn(stencil, axes=(0, 1, 2))
        self.hat_h = self.hat.conj()

    def apply(self, field, adjoint=False, *, spectrum=None):
        n = self.n
        axes = (0, 1, 2)
        field = field.reshape(n, n, n, 3, -1)
        x = fftn(field, s=(self.pad,) * 3, axes=axes)
        if spectrum is None:
            c = self.hat_h if adjoint else self.hat
        else:
            c = np.moveaxis(spectrum, 0, -1)
            if adjoint:
                c = c.conj()
        c = c[..., None]
        y = np.empty_like(x)
        y[..., 0, :] = c[..., 0, :] * x[..., 0, :] + c[..., 1, :] * x[..., 1, :] + c[..., 2, :] * x[..., 2, :]
        y[..., 1, :] = c[..., 1, :] * x[..., 0, :] + c[..., 3, :] * x[..., 1, :] + c[..., 4, :] * x[..., 2, :]
        y[..., 2, :] = c[..., 2, :] * x[..., 0, :] + c[..., 4, :] * x[..., 1, :] + c[..., 5, :] * x[..., 2, :]
        return ifftn(y, axes=axes)[:n, :n, :n].reshape(n**3 * 3, -1)
