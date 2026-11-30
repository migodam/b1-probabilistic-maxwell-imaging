"""Verbatim minimal generation dependencies from the 2026-11-30 TAP campaign."""
from collections import Counter
import json

import numpy as np
from scipy import fft
from scipy.special import hankel1, jv


def _bump(counts, name, n=1):
    counts[name] = counts.get(name, 0) + n


class FFTGreen:
    """Exact finite-grid Toeplitz action. Kernel is embedded before FFT."""

    def __init__(self, kernel, shape, counts):
        self.shape = tuple(shape)
        self.n = int(np.prod(shape))
        self.pad = kernel.shape
        self.cost = Counter() if counts is None else counts
        self.diagonal = kernel[0, 0]
        self.spectrum = fft.fftn(kernel)
        self._adjoint = self.spectrum.conj()
        _bump(self.cost, "Green_kernel_FFT_setup")
        _bump(self.cost, "Green_kernel_FFT_2D_transforms")

    def apply(self, current, adjoint=False):
        x = np.asarray(current, dtype=np.complex128)
        if x.ndim not in (1, 2) or x.shape[0] != self.n:
            raise ValueError("expected a cell vector or cell-by-source array")
        nrhs = 1 if x.ndim == 1 else x.shape[1]
        batch = x.reshape(self.n, nrhs).T.reshape((nrhs,) + self.shape)
        spec = fft.fftn(batch, s=self.pad, axes=(-2, -1))
        spec *= self._adjoint if adjoint else self.spectrum
        result = fft.ifftn(spec, axes=(-2, -1), overwrite_x=True)
        _bump(self.cost, "Green_adjoint_calls" if adjoint else "Green_forward_calls")
        _bump(self.cost, "Green_FFT_calls")
        _bump(self.cost, "Green_IFFT_calls")
        _bump(self.cost, "Green_FFT_2D_transforms", nrhs)
        _bump(self.cost, "Green_IFFT_2D_transforms", nrhs)
        cropped = result[:, :self.shape[0], :self.shape[1]]
        return cropped.reshape(nrhs, self.n).T.reshape(x.shape)

    def adjoint(self, current):
        return self.apply(current, adjoint=True)


def _kernel(centers, shape, radius, k, dense=None):
    """R8 disk-pulse lag formula, or lags sampled directly from a stored G."""
    grid = centers.reshape(shape + (2,))
    i, j = np.meshgrid(*(np.arange(1-size, size) for size in shape), indexing="ij")
    pad = tuple(fft.next_fast_len(2 * size - 1) for size in shape)
    kernel = np.zeros(pad, dtype=np.complex128)
    if dense is None:
        v0, v1 = grid[1, 0] - grid[0, 0], grid[0, 1] - grid[0, 0]
        d = np.linalg.norm(i[..., None] * v0 + j[..., None] * v1, axis=-1)
        zero = (i == 0) & (j == 0)
        values = .5j*np.pi*k*radius*jv(1, k*radius)*hankel1(0, k*np.where(zero, 1., d))
        values[zero] = .5j*np.pi*k*radius*hankel1(1, k*radius)-1
    else:
        positive = np.maximum(i, 0) * shape[1] + np.maximum(j, 0)
        negative = np.maximum(-i, 0) * shape[1] + np.maximum(-j, 0)
        values = dense[positive, negative]
    kernel[i % pad[0], j % pad[1]] = values
    return kernel


def _atomic_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def _atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)
