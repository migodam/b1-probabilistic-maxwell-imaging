"""Two-dimensional compact-array fields with an optional exact PEC half-plane."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lu_factor, lu_solve, svdvals

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1]
for source in (ART / 'w2_classical_graft', ART / 'report_revision' / 'background'):
    sys.path.insert(0, str(source))

from active_state import active_state
from background_models import inverse
from graft_data import (COARSE_SIDE, FINE_SIDE, FREQUENCIES_HZ, GAMMA, N_PORTS, geometry,
                        laplacian, terminal_background, wavenumber)
from fine_forward import pair_kernel, point_green, points, square_point_green
from graft_refinement import TVPrior
from inverse_physics import CurrentOperator
from port_maxwell_block import MaxwellFactory, PhysicalManifest, PortMaxwellObservationBlock
from run_classical_graft import (DUT_PLANE, DiskGreen, REFERENCE_OHM, TV_EPSILON, TV_WEIGHT,
                                 relative)

WIDTH, RADIUS, WALL_X = .84, .64, .720
GEOMETRIES = ('open', 'pec')
MATERIAL_NAMES = ('near_double', 'near_ridge')
MODELS = ('full_port', 'point', 'reference_point', 'without_feedback', 'full_fixed_gls')
LIMITS = (6., .6)
SHAPE = (COARSE_SIDE,) * 2
KAPPA = -1j * GAMMA


def image(points):
    result = points.copy()
    result[:, 0] = 2 * WALL_X - result[:, 0]
    return result


def scalar_green(k, receivers, sources, boundary, self_term=False):
    result = point_green(k, receivers, sources, self_term=self_term)
    if boundary == 'pec':
        result -= point_green(k, receivers, image(sources))
    return result


def apertures():
    centers, _, modes = geometry()
    angles = np.arctan2(centers[:, 1], centers[:, 0])
    radial = np.column_stack((np.cos(angles), np.sin(angles)))
    tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
    centers = RADIUS * radial
    nodes_gl, _ = np.polynomial.legendre.leggauss(3)
    lengths = .120 + .007 * np.sin(4 * angles + .5)
    nodes = centers[:, None] + nodes_gl[None, :, None] * lengths[:, None, None] * tangent[:, None]
    return centers, nodes.reshape(-1, 2), modes, 2 * lengths


def truth_material(xy, material_index):
    x, y = xy.T

    def ell(cx, cy, radius_x, radius_y, azimuth):
        q = (x-cx)*np.cos(azimuth) + (y-cy)*np.sin(azimuth)
        t = -(x-cx)*np.sin(azimuth) + (y-cy)*np.cos(azimuth)
        return (q/radius_x)**2 + (t/radius_y)**2 <= 1

    if material_index == 0:
        return (3.3 * ell(.278, .273, .138, .094, .74)
                + 2.1 * ell(-.178, -.153, .151, .132, .29)).astype(complex)
    ridge = (abs(x-y-.045) < .072) & (x+y > -.54) & (x+y < .69)
    edge = ell(.277, .276, .128, .083, .74)
    pocket = ell(-.211, .164, .112, .161, -.39)
    real = np.maximum.reduce([3.7*ridge, 5.*edge, 2.7*pocket])
    return real + 1j * .046 * np.where(real > 0., 1. + real, 0.)


def relative_impedance(frequency, nodes, modes, boundary):
    k = wavenumber(frequency)
    _, old_nodes, old_modes = geometry()
    old_radiation = KAPPA * old_modes.T @ point_green(k, old_nodes, old_nodes, self_term=True) @ old_modes
    rlc = terminal_background(frequency, physical=True) - old_radiation
    rlc += (.070 - .100j * frequency/FREQUENCIES_HZ[0]) * laplacian(np.ones(N_PORTS))
    radiation = KAPPA * modes.T @ scalar_green(k, nodes, nodes, boundary, self_term=True) @ modes
    return rlc + radiation, radiation


@dataclass(frozen=True)
class Background:
    B: np.ndarray
    C: np.ndarray
    G: np.ndarray
    G_open: np.ndarray
    Z: np.ndarray
    U: np.ndarray
    point_B: np.ndarray
    point_C: np.ndarray
    pair_gain: np.ndarray
    radiation: np.ndarray
    point_radiation: np.ndarray


@lru_cache(maxsize=4)
def compact_background(frequency, boundary):
    centers, nodes, modes, _ = apertures()
    k = wavenumber(frequency)
    inverse_op = CurrentOperator(COARSE_SIDE, WIDTH, k, nodes)
    grid = inverse_op.centers
    mass = inverse_op.coeff
    g_open = (DiskGreen(inverse_op).dense() if boundary == 'open'
              else compact_background(frequency, 'open').G_open)
    g = g_open if boundary == 'open' else g_open - mass * point_green(k, grid, image(grid))
    b = scalar_green(k, grid, nodes, boundary) @ modes
    c = KAPPA * mass * b.T
    bp = scalar_green(k, grid, centers, boundary)
    cp = KAPPA * mass * bp.T
    z, radiation = relative_impedance(frequency, nodes, modes, boundary)
    point_radiation = KAPPA * scalar_green(k, centers, centers, boundary, self_term=True)
    gain = radiation / point_radiation
    np.testing.assert_allclose(gain * point_radiation, radiation, rtol=2e-14, atol=1e-15)
    return Background(b, c, g, g_open, z, inverse(z), bp, cp, gain, radiation, point_radiation)


class PointResponse:
    """Open-current prediction converted to admittance with known coupled empty Z."""

    def __init__(self, manifest, background, normalize, diagonal_linear=False):
        self.Z = np.diag(np.diag(background.Z)) if diagonal_linear else background.Z
        self.U = inverse(self.Z)
        self.linear = diagonal_linear
        self.gain = background.pair_gain if normalize else np.ones_like(self.Z)
        self.reference = active_state(MaxwellFactory.from_reduced(
            manifest, background.point_B, background.G, background.point_C, self.Z
        ).drive('current', dense_state=True))
        self.counts = self.reference.counts

    def state(self, x):
        return self.reference.state(x)

    def forward(self, x, state=None):
        dz = self.gain * self.reference.forward(x, state)
        return -self.U @ dz @ self.U if self.linear else inverse(self.Z + dz) - self.U

    def diagonal_jacobian(self, x, state=None):
        dz = self.gain[:, :, None] * self.reference.diagonal_jacobian(x, state)
        u = self.U if self.linear else inverse(self.Z + self.gain * self.reference.forward(x, state))
        return -np.einsum('ai,ijp,jb->abp', u, dz, u, optimize=True)


def from_background(frequency, boundary, model):
    b = compact_background(frequency, boundary)
    manifest = PhysicalManifest(frequency, DUT_PLANE, tuple(range(N_PORTS)), SHAPE,
                                f'compact_tm_{boundary}_{frequency:g}', impedance_scale_ohm=REFERENCE_OHM,
                                material_assembly="relative permittivity contrast",
                                port_normalization="unit terminal RMS, 50 ohm real references",
                                antenna_boundary_fingerprint=f'compact_tm_apertures_0p64_{boundary}',
                                reciprocal=True)
    if model in ('point', 'reference_point', 'diagonal_point', 'diagonal_reference_point'):
        return PointResponse(manifest, b, 'reference' in model, model.startswith('diagonal'))
    if model == 'without_feedback':
        return active_state(PortMaxwellObservationBlock.from_driven(
            manifest, b.B @ b.U, b.G, -b.U @ b.C, b.U, mode='omitted_feedback',
            data_kind='delta_admittance', dense_state=True))
    g = b.G_open if model == 'without_pec_propagation' else b.G
    return active_state(MaxwellFactory.from_reduced(manifest, b.B, g, b.C, b.Z).drive(
        'voltage', dense_state=True))


@lru_cache(maxsize=2)
def free_kernel(k):
    return pair_kernel(k, FINE_SIDE, WIDTH/FINE_SIDE)


@lru_cache(maxsize=2)
def reflected_kernel(k):
    side = FINE_SIDE
    h = WIDTH/side
    dy, dx = np.indices((2*side-1, 2*side-1)) - (side-1)
    lags = h * np.column_stack((dx.ravel(), dy.ravel()))
    boundary_image = np.array([[2 * WALL_X, 0.]])
    # Average the smooth image kernel with a triangular difference density.
    nodes, weights = np.polynomial.legendre.leggauss(3)
    positive = .5 * (nodes+1)
    offset = np.r_[-positive, positive]
    mass = np.tile(.5*weights*(1-positive), 2)
    result = np.zeros(len(lags), complex)
    for u, wu in zip(offset, mass, strict=True):
        for v, wv in zip(offset, mass, strict=True):
            result += wu * wv * point_green(k, lags+h*np.array([u,v]), boundary_image)[:,0]
    return result.reshape(dx.shape)


def cell_support_green(k, support, boundary):
    side = FINE_SIDE
    y, x = np.unravel_index(support, (side, side))
    free = free_kernel(k)[np.abs(y[:, None]-y), np.abs(x[:, None]-x)].copy()
    if boundary == 'pec':
        free -= reflected_kernel(k)[y[:,None]-y+side-1, x[:,None]+x]
    return free



def fine_open_port(frequency, boundary, chi):
    centers, nodes, modes, _ = apertures()
    del centers
    k = wavenumber(frequency)
    xy = points(FINE_SIDE, WIDTH)
    h = WIDTH / FINE_SIDE
    support = np.flatnonzero(chi)
    z_b, _ = relative_impedance(frequency, nodes, modes, boundary)
    # Fine cell test functions differ from the inverse disk-pulse quadrature.
    b = square_point_green(k, xy[support], nodes, h)
    if boundary == 'pec':
        b -= square_point_green(k, xy[support], image(nodes), h)
    b = b @ modes
    g = cell_support_green(k, support, boundary)
    rho = (k*h)**2 * chi[support, None]
    A = np.eye(len(support)) - rho*g
    rhs = rho*b
    j = lu_solve(lu_factor(A, check_finite=False), rhs, check_finite=False)
    residual = relative(A@j-rhs, rhs)
    zt = z_b + KAPPA*b.T @ j
    # Check the actual Dirichlet trace of the analytic point-plus-image field.
    boundary_points = np.column_stack((np.full(21, WALL_X), np.linspace(-1., 1., 21)))
    base = point_green(k, boundary_points, nodes)
    boundary_error = relative(base-point_green(k, boundary_points, image(nodes)), base)
    return z_b, zt, residual, boundary_error


def recovered_physics(frequency, boundary, x):
    b = compact_background(frequency, boundary)
    block = from_background(frequency, boundary, 'full_port')
    st = block.state(x)
    bv = b.B @ b.U
    feedback = b.B @ b.U @ (b.C @ st.J)
    oc_scattering = b.G @ st.J
    idx = np.flatnonzero(x)
    g_v = block.dense_G()
    active_xg = x[idx, None] * g_v[np.ix_(idx, idx)]
    sv = svdvals(np.eye(x.size)-x[:, None]*g_v, check_finite=False)
    inv = inverse(b.Z)
    full = block.forward(x, st)
    born = (-inv @ b.C) @ (x[:, None]*bv)
    return dict(
        circuit_off_diagonal_over_diagonal=relative(b.Z-np.diag(np.diag(b.Z)), np.diag(np.diag(b.Z))),
        feedback_over_interior_scattered_field=relative(feedback, oc_scattering),
        state_sigma_min=float(sv[-1]),
        state_condition=float(sv[0]/sv[-1]),
        state_interaction_spectral_radius=float(np.max(np.abs(np.linalg.eigvals(active_xg)))),
        born_gap_admittance=relative(born-full, full),
        target_zwave_reciprocity_defect=relative(full-full.T, full),
        background_impedance_passivity=float(np.min(np.linalg.eigvalsh((b.Z+b.Z.conj().T)/2))),
        target_impedance_passivity=float(np.min(np.linalg.eigvalsh(
            (inverse(full+b.U)+inverse(full+b.U).conj().T)/2))),
    )
