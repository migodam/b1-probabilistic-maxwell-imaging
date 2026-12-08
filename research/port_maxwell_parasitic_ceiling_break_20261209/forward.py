"""Reciprocal full-wave scalar-contrast port fixtures for the ceiling study.

TE uses the Dec 6 conservative Hz finite-volume formulation and the Dec 8
cell-to-link dielectric construction. The 3D fixture uses the Dec 6 cubical
Galerkin electric-current VIE with its tangentially cancelling PEC image.
Lengths are in center-frequency vacuum wavelengths. The e^(-i omega t)
convention gives passive material a nonnegative imaginary permittivity.

Port impedances are relative to 50 ohms; fixed ideal transformers couple the
dimensionless Maxwell source modes to the normalized port basis. Reference
meshes preserve the physical aperture locations and the material box.
"""

from functools import lru_cache
import importlib.util
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.sparse import bmat, coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import splu


TE_LENGTH_XY = (1.12, .88)
TE_SITES = (
    (-.424, -.267), (-.378, .035), (-.416, .260), (-.095, .353),
    (.387, .278), (.425, .032), (.415, -.292), (.054, -.345),
    (.198, .354),
)
TE_APERTURE_RADII = (.060, .054)
TE_GAIN = .011
TE_LOCAL_R = .16
TE_CALIBRATION_N = 28

VECTOR_CENTER = (0., 0., .28)
VECTOR_WIDTH = .24
VECTOR_SITES = (
    (-.216, -.092, .341), (-.061, -.220, .296), (.213, -.105, .363),
    (.193, .148, .269), (-.063, .211, .350), (-.132, .021, .485),
    (.080, .048, .493),
)
VECTOR_POLARIZATIONS = ((0, 2), (0, 1), (1, 2), (0, 2), (0, 1), (0, 1), (1, 2))
VECTOR_APERTURE = .088
VECTOR_GAIN = .055
VECTOR_LOCAL_R = .18

VIE_SOURCE = (Path(__file__).resolve().parent.parent / "port_maxwell_vector_20261206"
              / "pilot_open_pec.py")


def build(kind, frequency=1.0, fine=False, holdout=False):
    """Construct a TE or 3D fixture. An integer fine value selects its mesh size.

    The first 16 TE or 12 vector ports are the original fixture. With holdout,
    two additional ports form a separate station used to validate original-port
    drives. An open-circuit probe leaves the original impedance block intact.
    """
    kind = str(kind).lower()
    if kind in ("te", "2d", "te2d"):
        constructor, coarse, refined = TeCavity, 18, TE_CALIBRATION_N
    elif kind in ("3d", "vector", "pec3d"):
        constructor, coarse, refined = PecVolume, 6, 9
    else:
        raise ValueError(f"unknown Maxwell fixture {kind!r}")
    if isinstance(fine, (bool, np.bool_)):
        n = refined if fine else coarse
    elif isinstance(fine, (int, np.integer)) and fine >= 2:
        n = int(fine)
    else:
        raise ValueError("fine must be a boolean or mesh width of at least two cells")
    frequency = float(frequency)
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency must be finite and positive")
    return constructor(n, frequency, bool(holdout))


def _material(x, shape):
    x = np.asarray(x)
    if x.size != np.prod(shape) or np.iscomplexobj(x) or not np.all(np.isfinite(x)):
        raise ValueError(f"contrast must contain {np.prod(shape)} finite real cells")
    return x.astype(float, copy=False).reshape(shape)


def _termination(ports, active, load_z):
    active = np.asarray(active)
    if active.dtype == bool and active.shape == (ports,):
        active = np.flatnonzero(active)
    elif active.dtype.kind in "iu":
        active = active.astype(int, copy=False).reshape(-1)
    else:
        raise ValueError("active ports must be integer indices or a fixture-length mask")
    if not len(active) or np.any(active < 0) or np.any(active >= ports):
        raise ValueError("each active port must belong to the fixture")
    if len(np.unique(active)) != len(active):
        raise ValueError("active port indices must be distinct")
    passive = np.setdiff1d(np.arange(ports), active)
    loads = np.asarray(load_z, dtype=complex)
    if loads.ndim == 0:
        loads = np.full(len(passive), loads)
    if loads.ndim == 1 and len(loads) == len(passive):
        if np.any(np.isnan(loads)):
            raise ValueError("termination impedances cannot contain NaN")
        finite = np.isfinite(loads)
        return active, passive[finite], np.diag(loads[finite])
    if loads.shape != (len(passive), len(passive)) or not np.all(np.isfinite(loads)):
        raise ValueError("provide one impedance per passive port or a finite passive matrix")
    if not np.allclose(loads, loads.T, rtol=1e-12, atol=1e-14):
        raise ValueError("the passive impedance matrix must be reciprocal")
    return active, passive, loads


def _relative(left, right):
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-30))


class _Fixture:
    def forward(self, x, jac=False, *, audit=False):
        """Return the full normalized Z and optionally its material Jacobian."""
        active = np.arange(self.ports)
        return self._solve(_material(x, self.shape), active, active[:0],
                           np.zeros((0, 0)), jac, audit)

    def loaded_volume(self, x, active, load_z, jac=False, *, audit=False):
        """Solve the volume field with passive port currents as extra unknowns.

        Active currents are columns of the identity in the supplied port
        order. Passive indices are the sorted complement. An infinite diagonal
        impedance leaves that port open. This routine assembles and factors a
        separate loaded state operator for every call.
        """
        active, passive, loads = _termination(self.ports, active, load_z)
        return self._solve(_material(x, self.shape), active, passive, loads, jac, audit)

    def _record(self, z, residue, phase, started):
        self.last_audit = {
            "discretization": self.discretization,
            "grid": self.n,
            "frequency": self.frequency,
            "state": phase,
            "relative_state_residual": residue,
            "relative_reciprocity_error": _relative(z.T, z),
            "minimum_resistance_normalized_50ohm": float(np.linalg.eigvalsh((z.real + z.real.T) / 2)[0]),
            "seconds": perf_counter() - started,
        }


def _profile(x, y, hx, hy, center, samples=10):
    offsets = (np.arange(samples) + .5) / samples - .5
    rx, ry = TE_APERTURE_RADII
    x2 = ((x[None, :, None, None] + hx * offsets[None, None, :, None] - center[0]) / rx)**2
    y2 = ((y[:, None, None, None] + hy * offsets[None, None, None, :] - center[1]) / ry)**2
    return (np.maximum(1 - x2 - y2, 0.)**3).mean(axis=(2, 3))


class TeCavity(_Fixture):
    """Conservative PEC Hz state with an independently augmented load solve."""

    discretization = "TE conservative Hz finite volume, rectangular PEC cavity"

    def __init__(self, n, frequency, holdout):
        self.n, self.frequency = n, frequency
        self.shape = (n, n)
        self.k = 2 * np.pi * frequency
        self.eps_b = 1 + .10j / frequency
        self.ports = 18 if holdout else 16
        self.port_sites = np.repeat(np.asarray(TE_SITES[:self.ports // 2]), 2, axis=0)
        self.port_polarizations = np.tile([0, 1], self.ports // 2)
        # For an odd material n, two aligned field cells per material cell
        # keep the central half-cavity ROI fixed.
        self._ratio = 1 + n % 2
        self.field_n = mesh = 2 * n * self._ratio
        self.hx, self.hy = lx, ly = np.asarray(TE_LENGTH_XY) / mesh
        vx = (np.arange(mesh + 1) - mesh / 2) * lx
        vy = (np.arange(mesh + 1) - mesh / 2) * ly
        cx, cy = vx[:-1] + lx / 2, vy[:-1] + ly / 2
        self._lo, self._hi = mesh // 4, 3 * mesh // 4
        roi = slice(self._lo, self._hi)
        self.axes = tuple(g[roi].reshape(n, self._ratio).mean(axis=1) for g in (cy, cx))
        self.grid = np.stack(np.meshgrid(self.axes[1], self.axes[0]), axis=-1)
        wx, wy = np.full(mesh + 1, lx), np.full(mesh + 1, ly)
        wx[[0, -1]] *= .5
        wy[[0, -1]] *= .5
        self._mass = np.outer(wy, wx).ravel()
        self._work_x, self._work_y = ly * wx[None, :], lx * wy[:, None]
        self._stiffness_x, self._stiffness_y = wy[:, None] / lx, wx[None, :] / ly
        self._jx = np.zeros((mesh, mesh + 1, self.ports))
        self._jy = np.zeros((mesh + 1, mesh, self.ports))
        vx = vx.copy()
        vy = vy.copy()
        vx[[0, -1]] += [.25 * lx, -.25 * lx]
        vy[[0, -1]] += [.25 * ly, -.25 * ly]
        for col, (site, polarization) in enumerate(zip(self.port_sites, self.port_polarizations)):
            if polarization == 0:
                profile = _profile(vx, cy, lx, ly, site)
                self._jx[:, :, col] = profile / np.sum(profile * self._work_x)
            else:
                profile = _profile(cx, vy, lx, ly, site)
                self._jy[:, :, col] = profile / np.sum(profile * self._work_y)
        # The source and receiver support must remain outside the material,
        # including all field links that touch the allowed material cells.
        if (self._jx[roi, self._lo:self._hi + 1].any()
                or self._jy[self._lo:self._hi + 1, roi].any()):
            raise ValueError("a TE current aperture overlaps the allowed contrast cells")
        ids = np.arange((mesh + 1)**2).reshape(mesh + 1, mesh + 1)
        ends_a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
        ends_b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
        self._sparsity = (np.r_[ends_a, ends_a, ends_b, ends_b],
                          np.r_[ends_a, ends_b, ends_a, ends_b])
        rhs = np.zeros(ids.shape + (self.ports,))
        flux_y = wx[None, :, None] * self._jx
        flux_x = -wy[:, None, None] * self._jy
        rhs[:-1] += flux_y
        rhs[1:] -= flux_y
        rhs[:, :-1] += flux_x
        rhs[:, 1:] -= flux_x
        self._rhs_geom = rhs.reshape(ids.size, self.ports)
        jx = self._jx.reshape(-1, self.ports)
        jy = self._jy.reshape(-1, self.ports)
        self._local_geom = (
            jx.T @ (jx * np.broadcast_to(self._work_x, ids[:-1].shape).reshape(-1, 1))
            + jy.T @ (jy * np.broadcast_to(self._work_y, ids[:, :-1].shape).reshape(-1, 1))
        )
        self._rhs = self._rhs_geom / self.eps_b
        self._readout = (1j * TE_GAIN / self.k) * self._rhs.T
        # Empty-aperture tuning is fixed in the hardware at the center
        # frequency on the common calibration mesh.
        self._reactance = (self._pivot_reactance()
                           if self.field_n == 2 * TE_CALIBRATION_N else _te_calibration(holdout))
        self._feed = ((1j * TE_GAIN / (self.k * self.eps_b)) * self._local_geom
                      + np.diag(TE_LOCAL_R - 1j * self._reactance))

    def _operator(self, eta, k):
        east = np.concatenate((eta[:1], .5 * (eta[1:] + eta[:-1]), eta[-1:]), axis=0)
        north = np.concatenate((eta[:, :1], .5 * (eta[:, 1:] + eta[:, :-1]), eta[:, -1:]), axis=1)
        links = np.r_[(east * self._stiffness_x).ravel(), (north * self._stiffness_y).ravel()]
        count = len(self._mass)
        stiffness = coo_matrix((np.r_[-links, links, links, -links], self._sparsity),
                               shape=(count, count)).tocsc()
        return stiffness + diags(k**2 * self._mass, format="csc")

    def _pivot_reactance(self):
        k = 2 * np.pi
        eta = 1 / (1 + .10j)
        rhs = np.asarray(eta * self._rhs_geom, order="F")
        operator = self._operator(np.full((self.field_n, self.field_n), eta), k)
        state = splu(operator).solve(rhs)
        raw = np.diag(eta * self._local_geom) + np.sum(rhs * state, axis=0)
        return (1j * TE_GAIN * raw / k).imag

    def _derivative(self, h, active_count, eta):
        lo, hi = self._lo, self._hi
        ratio = self._ratio
        h = h.reshape(self.field_n + 1, self.field_n + 1, active_count)
        # On the ROI links J is zero. The derivatives pair displacement
        # fields without conjugation, consistent with reciprocal port work.
        dx = (1j / self.k) * np.diff(h[lo:hi + 1, lo:hi + 1], axis=0) / self.hy
        dy = (-1j / self.k) * np.diff(h[lo:hi + 1, lo:hi + 1], axis=1) / self.hx
        px = self._work_x[:, lo:hi + 1, None, None] * dx[..., :, None] * dx[..., None, :]
        py = self._work_y[lo:hi + 1, :, None, None] * dy[..., :, None] * dy[..., None, :]
        sensitivity = (1j * self.k * TE_GAIN / 2) * eta[lo:hi, lo:hi, None, None]**2 * (
            px[:, 1:] + px[:, :-1] + py[1:] + py[:-1]
        )
        if ratio > 1:
            sensitivity = sensitivity.reshape(self.n, ratio, self.n, ratio,
                                              active_count, active_count).sum(axis=(1, 3))
        return sensitivity.reshape(-1, active_count, active_count).transpose(1, 2, 0)

    def _solve(self, x, active, passive, loads, jac, audit):
        started = perf_counter()
        lo, hi = self._lo, self._hi
        ratio = self._ratio
        expanded = x.repeat(ratio, axis=0).repeat(ratio, axis=1)
        eta = np.full((self.field_n, self.field_n), 1 / self.eps_b)
        eta[lo:hi, lo:hi] = 1 / (self.eps_b + expanded)
        operator = self._operator(eta, self.k)
        rhs = self._rhs[:, active]
        if len(passive):
            operator = bmat((
                (operator, csc_matrix(-self._rhs[:, passive])),
                (csc_matrix(self._readout[passive]), csc_matrix(self._feed[np.ix_(passive, passive)] + loads)),
            ), format="csc")
            rhs = np.vstack((rhs, -self._feed[np.ix_(passive, active)]))
        states = splu(operator).solve(rhs)
        h, i_passive = states[:len(self._mass)], states[len(self._mass):]
        z = (self._feed[np.ix_(active, active)] + self._readout[active] @ h
             + self._feed[np.ix_(active, passive)] @ i_passive)
        if audit:
            self._record(z, _relative(operator @ states, rhs),
                         "coupled" if len(passive) else "current driven", started)
        return z, self._derivative(h, len(active), eta) if jac else None


@lru_cache(maxsize=2)
def _te_calibration(holdout):
    return TeCavity(TE_CALIBRATION_N, 1., holdout)._reactance


@lru_cache(maxsize=8)
def _pilot(frequency):
    """Use a separately bound Dec 6 physical Green module per frequency."""
    spec = importlib.util.spec_from_file_location("_ceiling_pec_vie", VIE_SOURCE)
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    pilot.OMEGA = 2 * np.pi * frequency
    pilot.EB = 1 + .01j / frequency
    pilot.K2 = pilot.OMEGA**2 * pilot.EB
    pilot.KB = np.sqrt(pilot.K2)
    return pilot


def _vector_green(pilot, n, h, order):
    """Reuse Duffy contact, exact cubical self and smooth pair quadrature."""
    centers = np.indices((n,) * 3).reshape(3, -1).T
    direct_ijk = np.moveaxis(np.indices((n,) * 3), 0, -1)
    direct = np.empty((n, n, n, 3, 3), complex)
    adjacent = direct_ijk.max(axis=-1) <= 1
    direct[~adjacent] = pilot.average_green(h * direct_ijk[~adjacent], h, h, order)
    direct[0, 0, 0] = pilot.cube_self(h, order + 2)
    for i, j, k in np.argwhere(adjacent & (direct_ijk.max(axis=-1) > 0)):
        direct[i, j, k] = pilot.touching_pair(h * np.array([i, j, k]), h, order + 2)

    image_ijk = np.moveaxis(np.indices((n, n, 2 * n - 1)), 0, -1)
    image_xyz = h * image_ijk + [0., 0., 2 * VECTOR_CENTER[2] - (n - 1) * h]
    reflection = pilot.average_green(image_xyz, h, h, order)
    offsets = centers[:, None] - centers[None, :]
    signs = np.where(offsets < 0, -1., 1.)
    x, y, z = np.moveaxis(abs(offsets), -1, 0)
    blocks = direct[x, y, z] * (signs[..., :, None] * signs[..., None, :])
    signs[..., 2] = 1
    z_image = centers[:, None, 2] + centers[None, :, 2]
    blocks += reflection[x, y, z_image] * (signs[..., :, None] * signs[..., None, :]) * pilot.IMAGE
    return (h**3 * blocks.transpose(0, 2, 1, 3)).reshape(3 * n**3, 3 * n**3)


def _vector_coupling(pilot, sites, order):
    aperture = VECTOR_APERTURE
    delta = sites[:, None] - sites[None, :]
    same = np.eye(len(sites), dtype=bool)
    pair = np.empty(delta.shape[:-1] + (3, 3), complex)
    pair[same] = pilot.cube_self(aperture, order + 2)
    pair[~same] = pilot.average_green(delta[~same], aperture, aperture, order)
    image = sites[:, None] - sites[None, :] * pilot.REFLECTION
    pair += pilot.average_green(image, aperture, aperture, order) * pilot.IMAGE
    return pair


class PecVolume(_Fixture):
    """Open half-space with one PEC plane, full dyadic and compact currents."""

    discretization = "3D cubical pulse-Galerkin VIE, open half-space with single PEC"
    field_dimension = 3

    def __init__(self, n, frequency, holdout):
        started = perf_counter()
        self.n, self.frequency = n, frequency
        self.shape = (n, n, n)
        self.ports = 14 if holdout else 12
        h = VECTOR_WIDTH / n
        self.voxel = h**3
        offsets = (np.arange(n) - (n - 1) / 2) * h
        self.axes = tuple(offsets + center for center in VECTOR_CENTER)
        self.grid = np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1)
        geometry = np.asarray(VECTOR_SITES[:self.ports // 2])
        self.port_sites = np.repeat(geometry, 2, axis=0)
        self.port_polarizations = np.asarray(VECTOR_POLARIZATIONS[:len(geometry)]).ravel()
        sites = np.repeat(np.arange(len(geometry)), 2)
        pol = self.port_polarizations
        order = 3 if n <= 6 else 5
        self.quadrature_order = order
        pilot = _pilot(frequency)
        self._beta = -1j * pilot.OMEGA
        self._g = _vector_green(pilot, n, h, order)
        blocks = pilot.background_green(self.grid.reshape(-1, 3), geometry, h,
                                         VECTOR_APERTURE, order, True)
        self._b = np.ascontiguousarray(blocks[:, sites, :, pol].transpose(1, 2, 0)
                                       .reshape(3 * n**3, self.ports))
        coupling = _vector_coupling(pilot, geometry, 5)
        pivot = coupling if frequency == 1. else _vector_coupling(_pilot(1.), geometry, 5)
        c = coupling[sites[:, None], sites, pol[:, None], pol]
        pivot_self = pivot[sites, sites, pol, pol]
        self._feed = np.diag(VECTOR_LOCAL_R + 1j * VECTOR_GAIN * pivot_self.imag) - VECTOR_GAIN * c
        self._c = -VECTOR_GAIN * self.voxel * self._b.T
        self.setup_seconds = perf_counter() - started

    def _solve(self, x, active, passive, loads, jac, audit):
        started = perf_counter()
        cells = np.flatnonzero(x.ravel())
        fd = self.field_dimension
        support = (fd * cells[:, None] + np.arange(fd)).ravel()
        polarization = self._beta * np.repeat(x.ravel()[cells], fd)
        size = len(support)
        i_passive = np.zeros((0, len(active)), complex)
        if size:
            operator = -self._g[np.ix_(support, support)] * polarization
            operator.flat[::size + 1] += 1
            rhs = self._b[np.ix_(support, active)]
        else:
            operator, rhs = np.zeros((0, 0), complex), np.zeros((0, len(active)), complex)
        if len(passive):
            operator = np.block([
                [operator, -self._b[np.ix_(support, passive)]],
                [self._c[np.ix_(passive, support)] * polarization, self._feed[np.ix_(passive, passive)] + loads],
            ])
            rhs = np.vstack((rhs, -self._feed[np.ix_(passive, active)]))
        if len(operator):
            states = solve(operator, rhs, check_finite=False)
            field, i_passive = states[:size], states[size:]
        else:
            states = field = np.zeros((0, len(active)), complex)
        current = polarization[:, None] * field
        z = (self._feed[np.ix_(active, active)] + self._c[np.ix_(active, support)] @ current
             + self._feed[np.ix_(active, passive)] @ i_passive)
        if audit:
            self._record(z, _relative(operator @ states, rhs),
                         "coupled" if len(passive) else "current driven", started)
        if not jac:
            return z, None
        e = self._b[:, active] + self._b[:, passive] @ i_passive
        if size:
            e += self._g[:, support] @ current
        e = e.reshape(-1, fd, len(active))
        derivative = -VECTOR_GAIN * self.voxel * self._beta * np.einsum("mci,mcj->ijm", e, e)
        return z, derivative
