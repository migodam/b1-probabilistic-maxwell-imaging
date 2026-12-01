"""Frozen specimen geometry, illumination, and material laws."""

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, label

from wave import C0, Wave


FREQ = np.array([0.50, 0.80, 1.20, 1.60, 2.20, 3.00])
NAMES = ("separated", "closed_shell", "open_cavity", "multibody_3p5l")
SIGMA_LEVELS = np.array([0, .015, .03, .075, .15, .30, .60, .90])
DELTA_LEVELS = np.array([0, .6, 1.2, 2.4, 3.6, 4.8, 6.0])
TRAIN_S = np.array([0, 1, 3, 4, 5, 6, 8, 9, 11])
TRAIN_R = np.array([0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23])
HELD_S = np.setdiff1d(np.arange(12), TRAIN_S)
HELD_R = np.setdiff1d(np.arange(24), TRAIN_R)
AMPLITUDE = 1 / np.sqrt(len(FREQ) * 12)
EPS0 = 8.8541878128e-12
REAL = np.array([6.25, .85])
DELTA_RATIO = np.array([1., .13])
TAU = 125e-12
SIGMA_RATIO = np.array([1., .2])
H = .0075
FINE_H = .005
ROI = np.array([[-.195, .195], [-.115, .115]])
IMAGE_SHAPE = (14, 22)
NOISE_FRAC = .010
BUDGET = 16
SCALE_X = {"nondisp": np.array([6.25, .15]), "debye": np.array([6.25, 2.4, .15])}
UPPER_X = {"nondisp": np.array([12., 1.20]), "debye": np.array([12., 7.2, 1.20])}


def omega(f):
    return 2 * np.pi * f * 1e9


def pole(f, tau=TAU):
    return 1 / (1 - 1j * omega(f) * tau)


def make_waves(step=H, alphas=None, half=.42, pml_start=.295, frequencies=FREQ):
    shifts = np.zeros(len(frequencies)) if alphas is None else alphas
    return [Wave(f, step=step, half=half, pml_start=pml_start, alpha=a)
            for f, a in zip(frequencies, shifts, strict=True)]


def disk(x, y, cx, cy, radius):
    return (x - cx)**2 + (y - cy)**2 <= radius**2


def shape(name, x, y):
    if name == "separated":
        high = disk(x, y, -.071, -.018, .053)
        low = disk(x, y, .078, .025, .035)
    elif name in ("closed_shell", "open_cavity"):
        center_x, center_y = (-.014, .002) if name == "closed_shell" else (.009, -.006)
        xx, yy = x - center_x, y - center_y
        outer, inner = (.087, .061) if name == "closed_shell" else (.086, .054)
        high = disk(xx, yy, 0, 0, outer) & ~disk(xx, yy, 0, 0, inner)
        if name == "open_cavity":
            angle = (np.arctan2(yy, xx) - np.deg2rad(18) + np.pi) % (2*np.pi) - np.pi
            high &= np.abs(angle) >= np.deg2rad(30)
        low = disk(xx, yy, .017, -.010, .025)
    elif name == "multibody_3p5l":
        edge = 1.75 * C0 / (FREQ[-1] * 1e9)
        high = disk(x, y, -edge + .039, -.024, .039)
        high |= disk(x, y, -.037, .047, .041)
        high |= disk(x, y, .066, -.033, .035)
        high |= disk(x, y, edge - .031, .027, .031)
        low = disk(x, y, -.047, -.058, .024) | disk(x, y, .057, .057, .023)
    else:
        raise ValueError(name)
    return high, low


def fractions(wave, name, subsamples=8):
    """Volume fractions at scalar contrast nodes, preserving passive mixtures."""
    weights = np.zeros((2, wave.n))
    centers = (np.arange(subsamples) + .5) / subsamples - .5
    x, y = wave.xy.T
    for dy in centers:
        for dx in centers:
            weights += np.asarray(shape(name, x + dx*wave.step, y + dy*wave.step))
    return weights / subsamples**2


def material(f, sigma=0., delta=0., tau=TAU, ratio=SIGMA_RATIO):
    """Two-region complex contrast at f, real contrast anchored at lowest f."""
    return (REAL + delta * DELTA_RATIO * (pole(f, tau) - np.real(pole(FREQ[0], tau)))
            + 1j * sigma * ratio / (omega(f) * EPS0))


def material_columns(f, law):
    values = np.array([1, 1j/(omega(f)*EPS0)]) if law == "nondisp" else np.array(
        [1, pole(f), 1j/(omega(f)*EPS0)])
    return values * SCALE_X[law]


def observation_id(name, case, grid="primary"):
    return f"ld26_{name}__{case}__{grid}"


def spectrum_cases():
    return {
        "equal_tau_equal_sigma": (TAU, np.ones(2)),
        "equal_tau_split_sigma": (TAU, SIGMA_RATIO),
        "split_tau_equal_sigma": (np.array([160e-12, 55e-12]), np.ones(2)),
        "split_tau_split_sigma": (np.array([160e-12, 55e-12]), SIGMA_RATIO),
    }


class ImageBasis:
    """Bilinear materials on a fixed rectangular coefficient grid."""

    def __init__(self, wave):
        x, y = wave.xy.T
        self.ids = np.flatnonzero((x >= ROI[0, 0]) & (x <= ROI[0, 1]) &
                                  (y >= ROI[1, 0]) & (y <= ROI[1, 1]))
        ny, nx = IMAGE_SHAPE
        gx = self._coords(x[self.ids], ROI[0], nx)
        gy = self._coords(y[self.ids], ROI[1], ny)
        ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
        wx, wy = gx - ix, gy - iy
        cols = np.stack((iy*nx+ix, iy*nx+np.minimum(ix+1, nx-1),
                         np.minimum(iy+1, ny-1)*nx+ix,
                         np.minimum(iy+1, ny-1)*nx+np.minimum(ix+1, nx-1)), axis=1)
        vals = np.stack(((1-wy)*(1-wx), (1-wy)*wx, wy*(1-wx), wy*wx), axis=1)
        self.ncoef = nx * ny
        self.n = wave.n
        self.basis = sparse.csr_matrix((vals.ravel(),
                                        (np.repeat(np.arange(len(self.ids)), 4), cols.ravel())),
                                       shape=(len(self.ids), self.ncoef))

    @staticmethod
    def _coords(a, extent, n):
        return np.clip(n * (a-extent[0])/(extent[1]-extent[0]) - .5, 0, n-1)

    def to_nodes(self, coefficients):
        q = np.zeros((self.n,) + coefficients.shape[1:], dtype=coefficients.dtype)
        q[self.ids] = self.basis @ coefficients
        return q

    def to_tangent(self, tangent):
        return (self.basis.T @ tangent.reshape(-1, len(self.ids)).T).T


def score_material(wave, basis, weight, truth, q, peak=None):
    ids = basis.ids
    strong, weak = weight[:, ids]
    pred, actual = q[ids], truth[ids]
    error = np.abs(pred-actual)**2
    interior = strong + weak
    background = 1 - interior
    if peak is None:
        strong_core = strong >= .99
        peak = np.median(actual.real[strong_core])
    result = {
        "complex_rel": float(np.linalg.norm(pred-actual)/np.linalg.norm(actual)),
        "real_rel": float(np.linalg.norm(pred.real-actual.real)/np.linalg.norm(actual.real)),
        "strong_complex_rms": float(np.sqrt(np.average(error, weights=strong))),
        "weak_complex_rms": float(np.sqrt(np.average(error, weights=weak))),
        "background_complex_rms": float(np.sqrt(np.average(error, weights=background))),
        "weak_real_bias": float(np.average((pred-actual).real, weights=weak)),
        "weak_real_mean": float(np.average(pred.real, weights=weak)),
    }
    is_strong = strong >= .50
    high = pred.real >= .45*peak
    result["strong_iou"] = float(np.sum(is_strong & high) / np.sum(is_strong | high))
    mask = np.zeros(wave.n, bool)
    mask[ids] = is_strong
    components, count = label(mask.reshape(wave.ny, wave.nx), np.ones((3, 3), int))
    dmap = distance_transform_edt(~mask.reshape(wave.ny, wave.nx), sampling=wave.step)
    near_air = (dmap.ravel()[ids] <= .0301) & (interior < .10)
    result["rim_fraction"] = float(np.mean(pred.real[near_air] >= .25*peak))
    result["rim_rms"] = float(np.sqrt(np.mean(pred.real[near_air]**2)))
    shifts = []
    dropped = 0
    comp = components.ravel()[ids]
    distances = np.stack([distance_transform_edt(components != j, sampling=wave.step).ravel()[ids]
                          for j in range(1, count+1)])
    nearest = np.argmin(distances, axis=0)
    for j in range(1, count+1):
        original = comp == j
        recovered = high & (nearest == j-1) & (distances[j-1] <= .045)
        if np.sum(recovered) < .2*np.sum(original):
            dropped += 1
        else:
            center = np.mean(wave.xy[ids][original], axis=0)
            recon_center = np.average(wave.xy[ids][recovered], axis=0, weights=pred.real[recovered])
            shifts.append(np.linalg.norm(recon_center-center))
    result["centroid_max_mm"] = float(1000*max(shifts)) if shifts else None
    result["components_dropped"] = dropped
    x, y = wave.xy[ids].T
    for tag, center, r in [("closed_shell", (-.014, .002), .058), ("open_cavity", (.009, -.006), .051)]:
        cavity = disk(x, y, *center, r) & (interior < .10)
        result[f"{tag}_interior_false"] = float(np.mean(pred.real[cavity] >= .25*peak)) if np.any(cavity) else None
    xx, yy = x-.009, y+.006
    angle = (np.arctan2(yy, xx)-np.deg2rad(18)+np.pi) % (2*np.pi)-np.pi
    gap = (np.abs(angle) <= np.deg2rad(28)) & (xx**2+yy**2 > .054**2) & (xx**2+yy**2 < .086**2)
    result["open_cavity_gap_fill"] = float(np.mean(pred.real[gap] >= .45*peak))
    return result
