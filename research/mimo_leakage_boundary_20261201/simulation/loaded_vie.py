"""Power-wave acquisition in the legacy reciprocal scalar TM pulse VIE.

All waves are RMS in sqrt(W), the dielectric uses exp(-i omega t), and the
admittance reference planes have 50 ohm real reference impedance.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import j0

ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / "research/mimo_material_compensation/environment"
sys.path.insert(0, str(LEGACY))
from probe import Circuit, DiskGreen, point, R
sys.path.remove(str(LEGACY))

RADIUS = 1.08
GAIN2 = 48.0
OHMIC = 8.0


@dataclass(frozen=True)
class MaterialState:
    ids: np.ndarray
    chi: np.ndarray
    g: np.ndarray
    b: np.ndarray
    c: np.ndarray
    z: np.ndarray
    series: np.ndarray
    lu: tuple
    j_per_current: np.ndarray


def interface(s):
    """Current-driven physical Z in ohms at the supplied reference planes."""
    ident = np.eye(s.shape[0])
    return R * (2 * np.linalg.solve(ident - s, ident) - ident)


def offdiag(a):
    return a - np.diag(np.diag(a))


def loaded_response(s, gamma, drive=None):
    """Wave-domain prediction/audit only. Acquisition uses LoadedVIE.acquire."""
    drive = np.eye(len(s)) if drive is None else drive
    return np.linalg.solve(np.eye(len(s)) - s @ gamma, s @ drive)


def restrict_terminated(s, count, natural_gamma):
    """Response at count live reference planes after terminating all extras."""
    full = np.zeros_like(s)
    full[count:, count:] = natural_gamma
    return loaded_response(s, full, np.eye(len(s), count))[:count]


def shell_cells(disk, thickness, contrast, *, radius=.88, profile_seed=0,
                subsamples=12):
    """Subcell-averaged scalar chi for an angle-varying geometric annulus."""
    width = 2 / disk.shape[0]
    axis = (np.arange(subsamples) + .5) / subsamples - .5
    y, x = np.meshgrid(axis, axis, indexing="ij")
    grid = disk.centers[:, None, :] + width * np.column_stack((x.ravel(), y.ravel()))
    angle = np.arctan2(grid[..., 1], grid[..., 0])
    radial = np.linalg.norm(grid, axis=-1)
    rng = np.random.default_rng(profile_seed)
    p = rng.uniform(0, 2 * np.pi, 3)
    shape = .7 + .16 * np.cos(3 * angle + p[0]) + .12 * np.sin(7 * angle + p[1])
    weights = np.abs(radial - radius) <= thickness / 2 if thickness else np.zeros_like(radial, dtype=bool)
    modulation = shape + .08 * np.cos(5 * angle + p[2]) * (radial - radius) / max(thickness, width)
    return contrast * np.mean(weights * modulation, axis=1)


class LoadedVIE:
    """Legacy Green and antenna formulas with a circular instrument geometry."""

    def __init__(self, side=32, band=400, ports=8, hidden_positions=()):
        self.disk = DiskGreen(side, band)
        self.side, self.band, self.ports = side, band, ports
        angles = (np.arange(ports) + 0.29) * (2 * np.pi / ports)
        perimeter = RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))
        extras = np.asarray(hidden_positions, dtype=float).reshape(-1, 2)
        self.positions = np.concatenate((perimeter, extras))
        self.size = len(self.positions)
        self.gain = np.full(self.size, np.sqrt(GAIN2))
        self.ohmic = np.full(self.size, OHMIC)
        self.feed_reactance = 12 * (band / 400 - 400 / band) + 2 * np.cos(np.arange(self.size))
        self.b = point(np.linalg.norm(self.disk.centers[:, None] - self.positions, axis=-1),
                       self.disk.k) * self.gain
        self.c = self.disk.pulse * self.b.T
        d = np.linalg.norm(self.positions[:, None] - self.positions, axis=-1)
        if np.any(d[np.triu_indices(len(d), 1)] == 0):
            raise ValueError("Coincident point feeds.")
        self.radiation = self.gain[:, None] * self.gain * j0(self.disk.k * d) / 4
        np.fill_diagonal(d, 1)
        mutual = point(d, self.disk.k)
        np.fill_diagonal(mutual, .25j)
        self.z0 = (-1j * self.gain[:, None] * mutual * self.gain
                   + np.diag(self.ohmic + 1j * self.feed_reactance))
        self.lag = np.fft.ifft2(self.disk.kernel.spectrum)
        self.pad = self.disk.kernel.pad

    def green(self, ids):
        y, x = np.unravel_index(ids, (self.side, self.side))
        return self.lag[(y[:, None] - y) % self.pad[0], (x[:, None] - x) % self.pad[1]]

    def setup(self, chi, series=None, *, support=None):
        """Factor bare material equation and recover j / port current exactly.

        support may include zeros and is useful for differentiated trial models.
        Series represents additional reciprocal local impedances in ohms.
        """
        x = np.asarray(chi, dtype=complex).ravel()
        if x.size != self.side ** 2 or np.any(x.imag < 0):
            raise ValueError("Expected passive scalar chi on the declared grid.")
        series = np.zeros(self.size, complex) if series is None else np.asarray(series, complex)
        if series.shape != (self.size,) or np.any(series.real < 0):
            raise ValueError("Expected one passive series one-port per physical feed.")
        ids = np.flatnonzero(x) if support is None else np.asarray(support, int)
        if support is not None and np.count_nonzero(x[ids]) != np.count_nonzero(x):
            raise ValueError("The support omits nonzero dielectric cells.")
        b, c, x, g = self.b[ids], self.c[:, ids], x[ids], self.green(ids)
        a = np.eye(len(ids)) - x[:, None] * g
        lu = lu_factor(a, check_finite=False)
        j = lu_solve(lu, x[:, None] * b, check_finite=False) if len(ids) else np.empty_like(b)
        z = self.z0 + np.diag(series) - 1j * (c @ j)
        return MaterialState(ids, x, g, b, c, z, series, lu, j)

    def matched(self, state, jac=False):
        """Exact matched scattering and optionally dS/dchi for state.ids."""
        im = np.linalg.solve(state.z + R * np.eye(self.size), np.eye(self.size))
        s = np.eye(self.size) - 2 * R * im
        if not jac:
            return s
        e = state.b + state.g @ state.j_per_current
        left = lu_solve(state.lu, state.c.T, trans=1, check_finite=False).T
        ds = -2j * R * np.einsum("im,mj->ijm", im @ left, e @ im)
        return s, ds

    def acquire(self, state, gamma, incident, *, audit=True, independent=False):
        """Close the selected load inside voltage/current and solve each shot.

        Gamma relates the reflected waves to external incident waves as
        a = u + Gamma b. Using I rather than a remains regular at a real open.
        independent additionally solves the full coupled [J,I] block.
        """
        start, cpu = perf_counter(), process_time()
        gamma, u = np.asarray(gamma, complex), np.asarray(incident, complex)
        if u.ndim == 1:
            u = u[:, None]
        n = self.size
        ident = np.eye(n)
        if gamma.shape != (n, n) or u.shape[0] != n:
            raise ValueError("Expected loads and excitations at every reference plane.")
        nrm = np.linalg.norm(gamma, 2)
        if nrm > 1 + 1e-12:
            raise ValueError("A load network must be contractive.")
        gm = ident - gamma
        mat = gm @ state.z + R * (ident + gamma)
        src = 2 * np.sqrt(R) * u
        current = np.linalg.solve(mat, src)
        j = state.j_per_current @ current
        voltage = (self.z0 + np.diag(state.series)) @ current - 1j * state.c @ j
        a = (voltage + R * current) / (2 * np.sqrt(R))
        b = (voltage - R * current) / (2 * np.sqrt(R))
        if not audit:
            return b
        g = state.g
        load_error = np.max(np.abs(a - u - gamma @ b))
        p_feed = np.sum((self.ohmic + state.series.real)[:, None] * abs(current) ** 2, axis=0)
        p_rad = np.sum(np.real(current.conj() * (self.radiation @ current)), axis=0)
        p_rad += self.disk.pulse * (
            np.sum(np.real(j.conj() * (g.imag @ j)), axis=0)
            + 2 * np.sum(np.real(current.conj() * (state.b.imag.T @ j)), axis=0))
        material_loss = np.divide(state.chi.imag, abs(state.chi) ** 2,
                                  out=np.zeros(len(j)), where=abs(state.chi) > 0)
        p_mat = self.disk.pulse * np.sum(material_loss[:, None] * abs(j) ** 2, axis=0)
        pout = np.sum(abs(b) ** 2, axis=0)
        p_feedback = np.sum(abs(gamma @ b) ** 2, axis=0)
        p_in = np.sum(abs(u) ** 2, axis=0)
        source_overlap = 2 * np.real(np.sum(u.conj() * (gamma @ b), axis=0))
        result = dict(
            load_norm=float(nrm),
            load_reciprocity_abs=float(np.linalg.norm(gamma - gamma.T)),
            loaded_system_cond=float(np.linalg.cond(mat / R)),
            min_impedance_real_eig_ohm=float(np.linalg.eigvalsh((state.z + state.z.conj().T) / 2)[0]),
            antenna_reciprocity_rel=float(np.linalg.norm(state.z - state.z.T) / np.linalg.norm(state.z)),
            material_residual_abs=float(np.linalg.norm(j - state.chi[:, None] * (state.b @ current + g @ j))),
            wave_boundary_residual_abs=float(load_error),
            power_balance_max_W=float(np.max(abs(p_in - (pout - p_feedback) + source_overlap
                                                    - p_feed - p_rad - p_mat))),
            incident_W=p_in.tolist(), total_outgoing_W=pout.tolist(), feedback_W=p_feedback.tolist(),
            ohmic_W=p_feed.tolist(), dielectric_W=p_mat.tolist(), radiated_W=p_rad.tolist(),
            source_feedback_overlap_W=source_overlap.tolist(),
        )
        if independent:
            m = len(state.ids)
            block = np.block([
                [np.eye(m) - state.chi[:, None] * g, -state.chi[:, None] * state.b],
                [-1j * gm @ state.c, gm @ (self.z0 + np.diag(state.series)) + R * (ident + gamma)]])
            xi = np.linalg.solve(block, np.concatenate((np.zeros((m, u.shape[1])), src)))
            ii, jj = xi[m:], xi[:m]
            vv = (self.z0 + np.diag(state.series)) @ ii - 1j * state.c @ jj
            result["independent_block_wave_max_abs"] = float(np.max(abs(b - (vv - R * ii) / (2 * np.sqrt(R)))))
        result["wall_s"] = perf_counter() - start
        result["cpu_s"] = process_time() - cpu
        return b, result

    def natural_load(self, reactance, resistance=0):
        """Diagonal gamma for passive series RL/C hidden oscillator loading."""
        zload = np.broadcast_to(resistance, np.shape(reactance)) + 1j * np.asarray(reactance)
        if np.any(zload.real < 0):
            raise ValueError("Negative load resistance.")
        return np.diag(np.atleast_1d((zload - R) / (zload + R)))


def regression_against_legacy(side=32, band=400):
    """Open-circuit probe regression using the original saved 24-feed file."""
    ix = np.flatnonzero(abs(DiskGreen(side, band).centers[:, 0]) < .15)[::3]
    legacy = Circuit(side, band, ix)
    chi = np.linspace(.1, 1.5, len(ix))
    s = legacy.solve(chi)
    g = np.zeros_like(s)
    g[-1, -1] = 1
    via_scatter = loaded_response(s, g, np.eye(len(s), len(s) - 1))[:-1]
    bare = np.eye(len(ix)) - chi[:, None] * legacy.g
    j = np.linalg.solve(bare, chi[:, None] * legacy.b[:, :-1])
    z = legacy.z0[:-1, :-1] - 1j * legacy.c[:-1] @ j
    via_open_vie = np.eye(len(z)) - 2 * R * np.linalg.solve(z + R * np.eye(len(z)), np.eye(len(z)))
    return float(np.max(abs(via_scatter - via_open_vie)))


def hidden_reactance(band, capacitor_400, inductor_400):
    """Reactance in ohms for a passive series C/L at the exp(-i omega t) convention."""
    f = band / 400
    return np.asarray(capacitor_400) / f - np.asarray(inductor_400) * f
