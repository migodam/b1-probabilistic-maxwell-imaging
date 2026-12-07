"""Independent open-space truncated Fourier quadrature for smooth 3D dielectric objects."""

import numpy as np
from scipy import fft

from pec_vie import MirrorFFT, XYZ


def radial_transform(q, k, radius):
    """Analytic 3D Fourier transform of truncated exp(i k r)/(4 pi r)."""
    values = np.empty_like(q, dtype=complex)

    def oscillatory_integral(s):
        out = np.full(s.shape, radius, dtype=complex)
        np.divide(np.expm1(1j * radius * s), 1j * s, where=abs(s) > 1e-12, out=out)
        return out

    present = q > 0
    query = q[present]
    values[present] = (oscillatory_integral(k + query) - oscillatory_integral(k - query)) / (2j * query)
    values[~present] = (np.exp(1j * radius * k) * (1 - 1j * radius * k) - 1) / k**2
    return values


class SpectralFFT(MirrorFFT):
    """Nyström/trapezoid. Direct contact terms are spectral; the image is smooth."""

    def __init__(self, n, width, center, green, order, workers=1):
        self.n = n
        self.h = h = width / n
        self.workers = workers
        self.shape = (n,) * 3
        side = fft.next_fast_len(2 * n - 1)
        self.fft_shape = (side,) * 3
        # First transform computes open convolution weights. The production
        # transform uses only the differences needed by the material cube.
        padded = fft.next_fast_len(max(4 * n, order * n))
        q_axis = 2 * np.pi * fft.fftfreq(padded, d=h)
        q_square = q_axis**2
        q = np.sqrt(q_square[:, None, None] + q_square[None, :, None] + q_square[None, None, :])
        scalar = 1j * green.OMEGA * radial_transform(q, green.KB, radius=1.9 * width)
        del q
        axes = [q_axis[:, None, None], q_axis[None, :, None], q_axis[None, None, :]]
        odd_axis = q_axis.copy()
        if padded % 2 == 0:
            odd_axis[padded // 2] = 0
        odd = [odd_axis[:, None, None], odd_axis[None, :, None], odd_axis[None, None, :]]
        span = np.arange(-n+1, n)
        p_indices = np.ix_(span % padded, span % padded, span % padded)
        indices = np.ix_(span % side, span % side, span % side)
        kernels = np.zeros((6, *self.fft_shape), complex)
        self.diagonal = np.zeros((3, 3), complex)
        for t, (i, j) in enumerate(XYZ):
            if i == j:
                kernel_hat = scalar * (1 - axes[i]**2 / green.K2)
            else:
                kernel_hat = scalar * (-odd[i] * odd[j] / green.K2)
            kernel = fft.ifftn(kernel_hat, workers=workers)
            kernels[t][indices] = kernel[p_indices]
            if i == j:
                self.diagonal[i, i] = kernel[0, 0, 0]
        self.direct = fft.fftn(kernels, axes=(-3, -2, -1), workers=workers)

        offsets = self.grid(span)
        delta = h * offsets + np.array([0, 0, 2 * center[2]])
        image = green.green(delta)
        for t, (i, j) in enumerate(XYZ):
            kernels[t][indices] = h**3 * image[..., i, j]
        self.image = fft.fftn(kernels, axes=(-3, -2, -1), workers=workers)
