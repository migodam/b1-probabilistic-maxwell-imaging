"""Frozen grades, sample generators, and exposed-port measurement actions."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

PORTS = 8
BANDS = (400, 460)
ROI = 0.52
SHELL_RADIUS = 0.88
THICKNESS = (0.010, 0.025, 0.055, 0.110, 0.200)
CONTRAST = (0.5, 2.0, 4.5)
DWELL_S = 0.010
POWER_W = 0.001
WAVE_AMPLITUDE = np.sqrt(POWER_W)
IF_NOISE_SQRT_W = 1.2e-6
GAIN_STD = 2.5e-4
PHASE_STD_RAD = np.deg2rad(0.025)
LOAD_STD = 6e-4
DEV_COUNT = 12
TEST_COUNT = 36


@dataclass(frozen=True)
class Shape:
    center: tuple
    axes: tuple
    angle: float
    contrast: float
    ripple: float = 0.0
    gradient: float = 0.0
    phase: float = 0.0


@dataclass(frozen=True)
class Specimen:
    target: Shape
    local_r: np.ndarray
    local_l: np.ndarray
    local_c: np.ndarray
    positions: np.ndarray
    hidden_r: np.ndarray
    hidden_l: np.ndarray
    hidden_c: np.ndarray
    shell_seed: int


@dataclass(frozen=True)
class Grade:
    kind: str
    count: int = 0
    thickness: float = 0.0
    contrast: float = 0.0

    @property
    def name(self):
        if self.kind == "shell":
            return f"shell_d{round(1000 * self.thickness):03d}_chi{self.contrast:g}"
        return f"hidden_{self.count:d}"


GRADES = tuple(Grade("hidden", count=n) for n in range(5)) + tuple(
    Grade("shell", thickness=d, contrast=chi) for d, chi in product(THICKNESS, CONTRAST)
)


def specimen(i):
    seed = (410305 + i) if i < DEV_COUNT else (971219 + i - DEV_COUNT)
    rng = np.random.default_rng(seed)
    shape = Shape(tuple(rng.uniform(-0.185, 0.185, 2)),
                  (rng.uniform(0.145, 0.245), rng.uniform(0.095, 0.155)),
                  rng.uniform(0, np.pi), rng.uniform(0.37, 1.9),
                  rng.uniform(-0.09, 0.09), rng.uniform(-0.26, 0.26),
                  rng.uniform(0, 2 * np.pi))
    # Each unseen feed is placed in one of four different inter-port arcs.
    slots = rng.choice(PORTS, 4, replace=False)
    azimuth = (slots + 0.29 + rng.uniform(0.17, 0.83, 4)) * 2 * np.pi / PORTS
    positions = rng.uniform(0.91, 1.04, 4)[:, None] * np.column_stack(
        (np.cos(azimuth), np.sin(azimuth)))
    return Specimen(shape, rng.uniform(1, 37, PORTS), rng.uniform(5, 75, PORTS),
                    rng.uniform(5, 75, PORTS), positions, rng.uniform(0.3, 7.0, 4),
                    rng.uniform(8, 110, 4), rng.uniform(8, 110, 4),
                    int(rng.integers(1_000_000)))


def impedance(band, r, inductive, capacitive):
    """Series RLC at exp(-iωt), with Lω0 and 1/(Cω0) expressed in Ω."""
    t = band / BANDS[0]
    return r + 1j * (capacitive / t - inductive * t)


def local_series(spec, band, count=0):
    z = impedance(band, spec.local_r, spec.local_l, spec.local_c)
    return np.r_[z, np.zeros(count, complex)]


def hidden_load(spec, band, count):
    z = impedance(band, spec.hidden_r[:count], spec.hidden_l[:count],
                  spec.hidden_c[:count])
    return np.diag((z - 50) / (z + 50))


@lru_cache(maxsize=8)
def _cell_samples(side, subsamples):
    grid = (np.arange(side) + 0.5) * 2 / side - 1
    sy, sx = np.meshgrid(grid, grid, indexing="ij")
    centers = np.column_stack((sx.ravel(), sy.ravel()))
    d = ((np.arange(subsamples) + 0.5) / subsamples - 0.5) * 2 / side
    ay, ax = np.meshgrid(d, d, indexing="ij")
    xy = centers[:, None, :] + np.column_stack((ax.ravel(), ay.ravel()))
    xy.flags.writeable = False
    return xy


@lru_cache(maxsize=25)
def annulus_fraction(side, thickness, subsamples=12):
    """Physical area weights used for the box on every legal shell cell."""
    r = np.linalg.norm(_cell_samples(side, subsamples), axis=-1)
    a = np.mean(abs(r - SHELL_RADIUS) <= thickness / 2, axis=1)
    a.flags.writeable = False
    return a


def target_cells(disk, shape, subsamples=8):
    """Sub-cell-integrated unknown dielectric. Outside the public ROI is air."""
    if isinstance(shape, Specimen):
        shape = shape.target
    xy = _cell_samples(disk.shape[0], subsamples)
    x, y = np.moveaxis(xy - np.asarray(shape.center), -1, 0)
    c, s = np.cos(shape.angle), np.sin(shape.angle)
    px, py = (c * x + s * y) / shape.axes[0], (-s * x + c * y) / shape.axes[1]
    polar = np.arctan2(py, px)
    limit = 1 + shape.ripple * np.cos(3 * polar + shape.phase)
    inside = (px ** 2 + py ** 2 <= limit ** 2) & (np.linalg.norm(xy, axis=-1) <= ROI)
    intensity = 1 + shape.gradient * np.clip(0.68 * px + 0.32 * py, -1, 1)
    return shape.contrast * np.mean(inside * intensity, axis=1)


def calibration_shapes():
    """Public ellipse standards. Their parameters are fixed before specimens."""
    centers = np.linspace(-0.20, 0.20, 5)
    sizes = ((0.15, 0.105), (0.195, 0.125), (0.24, 0.145))
    angles = np.arange(4) * np.pi / 4
    contrasts = (0.35, 0.58, 0.84, 1.13, 1.48, 1.9, 2.15)
    return (Shape((x, y), size, angle, chi)
            for x, y, size, angle, chi in product(centers, centers, sizes, angles, contrasts))


def holdout_gamma(band):
    """Calibrated coupled five-port termination, with first three accessible."""
    a = np.zeros((PORTS, PORTS), complex)
    phase = (band - BANDS[0]) * 0.004
    q = np.arange(5)
    a[3:, 3:] = np.diag(np.array([0.25, -0.34, 0.22, 0.36, -0.29])
                        * np.exp(1j * (phase + 0.31 * q)))
    for j, k, v in ((3, 4, .27), (4, 5, -.20), (5, 6, .22), (6, 7, .25), (3, 7, -.14)):
        a[j, k] = a[k, j] = v * np.exp(1j * (0.3 * (j - k) + phase))
    return a
