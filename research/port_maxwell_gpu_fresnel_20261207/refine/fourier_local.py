"""Fourier–local right preconditioning for isotropic, vector 3D VIE."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import fftn, ifftn


def frobenius_six(spectrum):
    a, b, c, d, e, f = spectrum
    return np.sqrt(abs(a)**2 + abs(d)**2 + abs(f)**2 + 2*(abs(b)**2 + abs(c)**2 + abs(e)**2))


def lower_imag_gershgorin(spectrum):
    a, b, c, d, e, f = spectrum.imag
    return float(min(np.min(a-abs(b)-abs(c)), np.min(d-abs(b)-abs(e)), np.min(f-abs(c)-abs(e))))


def repair_proxy_passivity(spectrum):
    """A local shift of the Fourier proxy only, preserving the original Green operator."""
    a, b, c, d, e, f = spectrum.imag
    lower = np.minimum.reduce((a-abs(b)-abs(c), d-abs(b)-abs(e), f-abs(c)-abs(e)))
    compensation = np.maximum(0., -lower)
    fixed = spectrum.copy()
    fixed[[0, 3, 5]] += 1j*compensation
    return fixed, float(np.max(compensation))


@dataclass(frozen=True)
class Reference:
    mean: complex
    projected: complex
    imag_lower: float
    required_inverse_damping: float
    margin: float


def reference_contrast(green_six, contrast, self_term, margin_fraction=.035):
    """Complex weighted LS projection onto a certified disk."""
    x = np.asarray(contrast)
    active = x[x != 0]
    if not len(active):
        return Reference(0j, 0j, 0., 0., 0.)
    denom = np.abs(1 - self_term*active)**2
    if min(denom) == 0:
        raise ValueError("A local physical diagonal was singular")
    w = 1 / denom
    mean = complex(np.dot(w, active) / w.sum())
    lower = lower_imag_gershgorin(green_six)
    margin = margin_fraction * max(1., float(np.max(frobenius_six(green_six))))
    required = max(0., margin - lower)
    if required == 0:
        return Reference(mean, mean, lower, required, margin)
    radius = .5 / required
    center = 1j * radius
    vector = mean - center
    projected = mean if abs(vector) <= radius else center + (radius / abs(vector)) * vector
    return Reference(mean, complex(projected), lower, required, margin)


def inverse_symbol(green_six, contrast):
    """Adjugate/determinant inverse of I - contrast * C_hat on a six-component layout."""
    a, b, c, d, e, f = -contrast * green_six
    a, d, f = 1+a, 1+d, 1+f
    aa, bb, cc = d*f-e*e, c*e-b*f, b*e-c*d
    dd, ee, ff = a*f-c*c, b*c-a*e, a*d-b*b
    determinant = a*aa + b*bb + c*cc
    scale = np.maximum(1, np.maximum.reduce([abs(a), abs(b), abs(c), abs(d), abs(e), abs(f)]))
    if np.any(abs(determinant) <= 32*np.finfo(np.float64).eps * scale**3):
        raise np.linalg.LinAlgError("A Fourier denominator is numerically singular")
    inverse = np.stack((aa, bb, cc, dd, ee, ff)) / determinant
    if np.any(~np.isfinite(inverse)):
        raise np.linalg.LinAlgError("The Fourier inverse is nonfinite")
    return inverse


def physical_six(physical):
    return np.ascontiguousarray(physical.hat.transpose(3, 0, 1, 2), dtype=np.complex128)


def support_weighted_symbol(physical, contrast):
    """Fourier symbol of the exact pair-overlap tapered Green stencil."""
    support = np.asarray(contrast).reshape(physical.n, physical.n, physical.n, 3) != 0
    if np.any(support != support[..., :1]):
        raise ValueError("The support must be common to all three polarizations")
    occupied = support[..., 0]
    count = np.count_nonzero(occupied)
    green = physical_six(physical)
    if not count:
        return np.zeros_like(green)
    if physical.pad < 2 * physical.n - 1:
        raise ValueError("The padded grid must preserve distinct physical offsets")
    mask_hat = fftn(occupied, s=(physical.pad,) * 3)
    pairs = np.rint(ifftn(abs(mask_hat)**2).real)
    weight = pairs / count
    axes = (-3, -2, -1)
    return fftn(ifftn(green, axes=axes) * weight, axes=axes)


def project_proxy_passivity(spectrum):
    """Nearest PSD Hermitian imaginary part for each complex symmetric block."""
    rows, cols = np.triu_indices(3)
    imag = np.empty((*spectrum.shape[1:], 3, 3), dtype=np.float64)
    imag[..., rows, cols] = np.moveaxis(spectrum.imag, 0, -1)
    imag[..., cols, rows] = imag[..., rows, cols]
    values, vectors = np.linalg.eigh(imag)
    negative = np.minimum(values, 0.)
    correction = (vectors * (-negative)[..., None, :]) @ vectors.swapaxes(-1, -2)
    projected = spectrum.copy()
    projected.imag += np.moveaxis(correction[..., rows, cols], -1, 0)
    return projected, float(np.min(values)), float(np.linalg.norm(negative.ravel()))


def support_reference(contrast, inverse_bound=24.):
    """Use mean inverse susceptibility and the passive-mode Frobenius bound."""
    active = np.asarray(contrast, dtype=np.complex128)
    active = active[active != 0]
    if not active.size:
        return 0j, 0j, 0.
    mean_inverse = complex(np.mean(1 / active))
    real = mean_inverse.real
    damping = max(-mean_inverse.imag, np.sqrt(3) * abs(real) / np.sqrt(inverse_bound**2 - 3))
    if damping == 0:
        return 0j, mean_inverse, 0.
    return 1 / complex(real, -damping), mean_inverse, float(damping)


class FourierLocal:
    """P^{-1}=T Q_mu T on the active support, identity on its complement."""
    def __init__(self, worker, physical, contrast, reference, green_six=None):
        self.worker = worker
        xp = worker.cp
        self.xp = xp
        x = np.asarray(contrast, dtype=np.complex128)
        diagonal = 1 - x * physical.self_term
        if np.any(np.abs(diagonal) < 1e-10):
            raise np.linalg.LinAlgError("A local physical block is nearly singular")
        scale = 1 - reference * physical.self_term
        t = np.sqrt(scale / diagonal)
        self.active = xp.asarray(x != 0)
        self.t = xp.asarray(t, dtype=xp.complex64)
        self.diagonal = xp.asarray(1 / diagonal, dtype=xp.complex64)
        self.bulk = None
        self.bulk_norm_bound = 1.0
        if reference != 0:
            inverse = inverse_symbol(physical_six(physical) if green_six is None else green_six, reference)
            self.bulk_norm_bound = float(np.max(frobenius_six(inverse)))
            self.bulk = xp.asarray(inverse, dtype=xp.complex64)

    def apply(self, field):
        if self.bulk is None:
            return field * self.diagonal
        occupied = self.xp.where(self.active, field*self.t, 0)
        bulk = self.worker.apply(occupied, spectrum=self.bulk)
        return self.xp.where(self.active, bulk*self.t, field)

