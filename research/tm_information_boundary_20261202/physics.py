"""Scalar TM cell-pulse VIE and real-material reciprocity derivatives."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import lu_factor, lu_solve
from scipy.ndimage import convolve1d
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import hankel1


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.mimo_invfree_cie_20261201.fine_forward import gauss01, pair_kernel, points


@lru_cache(maxsize=12)
def pulse_kernel(side, h, k, quadrature):
    """The convolution weights include the k²h² test/source mass."""
    if quadrature == "square":
        return (k * h) ** 2 * pair_kernel(k, side, h)
    if quadrature == "deconvolved":
        # Undo source and test box filtering to fourth order on smooth currents.
        # With L's symbol 2-2cos(theta), 1+L/12+L²/90 matches sinc(theta/2)^-2.
        offsets = np.arange(-side - 1, side + 2)
        raw = pulse_kernel(side + 2, h, k, "square")[np.ix_(abs(offsets), abs(offsets))]
        delta = np.array([0, 0, 1, 0, 0])
        first = np.array([0, -1, 2, -1, 0])
        second = np.array([1, -4, 6, -4, 1])
        weights = delta + first / 12 + second / 90
        corrected = convolve1d(convolve1d(raw, weights, axis=0), weights, axis=1)
        return corrected[side + 1:2 * side + 1, side + 1:2 * side + 1].copy()
    if quadrature != "disk":
        raise ValueError(f"Unknown pulse quadrature {quadrature!r}")
    y, x = np.indices((side, side))
    radii = h * np.hypot(y, x)
    radii[0, 0] = h
    kernel = 0.25j * (k * h) ** 2 * hankel1(0, k * radii)
    ka = k * h / np.sqrt(np.pi)
    kernel[0, 0] = 0.5j * np.pi * ka * hankel1(1, ka) - 1
    return kernel


def receiver_average(k, centers, positions, h, order):
    """Square-cell mean of outgoing point Green functions."""
    nodes, weights = gauss01(order)
    dx = centers[:, None, 0] - positions[None, :, 0]
    dy = centers[:, None, 1] - positions[None, :, 1]
    value = np.zeros(dx.shape, dtype=complex)
    for x, wx in zip(nodes, weights, strict=True):
        for y, wy in zip(nodes, weights, strict=True):
            distance = np.hypot(dx + h * (x - 0.5), dy + h * (y - 0.5))
            value += 0.25j * wx * wy * hankel1(0, k * distance)
    return value


@dataclass(frozen=True)
class State:
    m: np.ndarray
    data: np.ndarray
    current: np.ndarray
    tx_total: np.ndarray
    rx_total: np.ndarray | None
    linear_error: float
    forward_wall_s: float
    forward_cpu_s: float


class TMOperator:
    """Full rectangular angle view, data in [Tx,Rx] and pixels in [y,x].

    TX angles describe the direction toward the source. A wave arriving from
    theta has E=exp(-ik r·s(theta)). The time convention is exp(-i omega t).
    S acts on unintegrated contrast current and includes the k²h² mass.
    """

    def __init__(self, side, width, k, tx_angles, rx_angles, rx_radius,
                 loss=0.05, *, quadrature="square", receiver_order=3,
                 rtol=1e-8, dense_limit=6200, bounds=(0.0, 3.0)):
        wall, cpu = perf_counter(), process_time()
        self.side = int(side)
        self.n = self.side ** 2
        self.width = float(width)
        self.k = float(k)
        self.h = self.width / self.side
        self.loss = float(loss)
        self.loss_factor = 1 + 1j * self.loss
        self.bounds = tuple(bounds)
        self.rtol = float(rtol)
        self.dense_limit = int(dense_limit)
        self.rx_radius = float(rx_radius)
        self.tx_angles = np.asarray(tx_angles, dtype=float)
        self.rx_angles = np.asarray(rx_angles, dtype=float)
        if (min(self.side, self.width, self.k) <= 0 or self.loss < 0
                or self.rx_radius <= self.width / np.sqrt(2)
                or self.tx_angles.ndim != 1 or self.rx_angles.ndim != 1
                or not self.tx_angles.size or not self.rx_angles.size):
            raise ValueError("Invalid TM grid, material, or acquisition geometry")
        self.centers = points(self.side, self.width)
        self.coeff = (self.k * self.h) ** 2
        tx_pos = self.directions(self.tx_angles)
        self.E = np.exp(-1j * self.k * (self.centers @ tx_pos.T))
        rx_pos = self.rx_radius * self.directions(self.rx_angles)
        if quadrature == "deconvolved":
            self.rx_incident = receiver_average(self.k, self.centers, rx_pos, self.h, 1)
        else:
            self.E *= np.prod(np.sinc(self.k * self.h / (2 * np.pi) * tx_pos), axis=1)
            self.rx_incident = receiver_average(self.k, self.centers, rx_pos, self.h, receiver_order)
        self.S = self.coeff * self.rx_incident.T
        self.data_shape = (len(self.tx_angles), len(self.rx_angles))
        self.kernel = pulse_kernel(self.side, self.h, self.k, quadrature)
        self.pad = next_fast_len(2 * self.side - 1)
        offsets = np.arange(1 - self.side, self.side)
        embedded = np.zeros((self.pad, self.pad), dtype=complex)
        embedded[np.ix_(offsets % self.pad, offsets % self.pad)] = self.kernel[
            np.ix_(abs(offsets), abs(offsets))]
        self.spectrum = fft2(embedded, workers=1)
        self.counts = Counter()
        self.G = None
        self.setup_wall_s = perf_counter() - wall
        self.setup_cpu_s = process_time() - cpu

    @staticmethod
    def directions(angles):
        return np.column_stack((np.cos(angles), np.sin(angles)))

    def _green_block(self, row, col):
        iy, ix = np.divmod(row, self.side)
        jy, jx = np.divmod(col, self.side)
        return self.kernel[abs(iy[:, None] - jy), abs(ix[:, None] - jx)]

    def dense_green(self):
        """Build once when a current-space method requires a dense Green matrix."""
        if self.G is None:
            idx = np.arange(self.n)
            self.G = self._green_block(idx, idx)
            self.counts["dense_green"] += 1
        return self.G

    def green(self, values):
        """Apply the free-space volume Green matrix to each current column."""
        values = np.asarray(values)
        was_vector = values.ndim == 1
        if was_vector:
            values = values[:, None]
        if values.ndim != 2 or values.shape[0] != self.n:
            raise ValueError(f"Currents must have leading dimension {self.n}")
        self.counts["green_calls"] += 1
        self.counts["green_rhs"] += values.shape[1]
        if self.G is not None:
            result = self.G @ values
        else:
            result = np.empty(values.shape, dtype=complex)
            batch_size = max(1, min(32, 800_000 // self.pad ** 2))
            for start in range(0, values.shape[1], batch_size):
                stop = start + batch_size
                batch = values[:, start:stop].T.reshape(-1, self.side, self.side)
                spectrum = fft2(batch, s=(self.pad, self.pad), workers=1)
                field = ifft2(spectrum * self.spectrum, workers=1)
                result[:, start:stop] = field[:, :self.side, :self.side].reshape(-1, self.n).T
        return result[:, 0] if was_vector else result

    def _dense_state(self, active, contrast, rhs):
        size = len(active)
        system = np.empty((size, size), dtype=complex, order="F")
        for start in range(0, size, 192):
            stop = min(start + 192, size)
            cols = active[start:stop]
            block = self._green_block(active, cols) if self.G is None else self.G[np.ix_(active, cols)]
            system[:, start:stop] = -block * contrast[start:stop]
        system.ravel(order="F")[::size + 1] += 1
        factor = lu_factor(system, overwrite_a=True, check_finite=False)
        self.counts["lu"] += 1
        return lu_solve(factor, rhs, check_finite=False)

    def _fft_state(self, active, contrast, rhs):
        iy, ix = np.divmod(active, self.side)
        work = np.zeros((self.pad, self.pad), dtype=complex)

        def apply(x):
            work[iy, ix] = contrast * x
            propagated = ifft2(fft2(work, workers=1) * self.spectrum, workers=1)
            self.counts["gmres_green_rhs"] += 1
            return x - propagated[iy, ix]

        size = len(active)
        op = LinearOperator((size, size), matvec=apply, dtype=complex)
        inv_diag = 1 / (1 - self.kernel[0, 0] * contrast)
        precond = LinearOperator((size, size), matvec=lambda x: inv_diag * x, dtype=complex)
        result = np.empty_like(rhs)
        for i, column in enumerate(rhs.T):
            result[:, i], code = gmres(op, column, M=precond, restart=85, maxiter=24,
                                      rtol=self.rtol / 5, atol=0)
            self.counts["gmres_rhs"] += 1
            if code:
                raise RuntimeError(f"TM GMRES failed at RHS {i}, status {code}")
        return result

    def state(self, m, *, need_rx=True):
        """Solve the original-frequency material state and verify each VIE RHS."""
        wall, cpu = perf_counter(), process_time()
        material = np.asarray(m)
        if np.iscomplexobj(material) and np.any(material.imag):
            raise ValueError("The material parameter m is real; the known loss factor is applied internally")
        m = np.asarray(material.real, dtype=float).reshape(-1)
        if (m.size != self.n or not np.isfinite(m).all() or np.any(m < self.bounds[0])
                or np.any(m > self.bounds[1])):
            raise ValueError(f"Material must be real, finite and in {self.bounds}")
        self.counts["state"] += 1
        tx = self.data_shape[0]
        incident = np.concatenate((self.E, self.rx_incident), axis=1) if need_rx else self.E
        active = np.flatnonzero(m)
        current = np.zeros(incident.shape, dtype=complex)
        error = 0.0
        total = incident
        if active.size:
            contrast = self.loss_factor * m[active]
            source = incident[active]
            if active.size <= self.dense_limit:
                active_total = self._dense_state(active, contrast, source)
            else:
                active_total = self._fft_state(active, contrast, source)
            self.counts["linear_rhs"] += incident.shape[1]
            current[active] = contrast[:, None] * active_total
            total = incident + self.green(current)
            error = float(np.max(np.linalg.norm(total[active] - active_total, axis=0)
                                 / np.maximum(np.linalg.norm(source, axis=0), 1e-300)))
            if not np.isfinite(error) or error > self.rtol:
                raise RuntimeError(f"TM state fails relative VIE audit, {error:.6g} > {self.rtol:.6g}")
            total[active] = active_total
        data = (self.S @ current[:, :tx]).T.copy()
        return State(m.copy(), data, current[:, :tx], total[:, :tx],
                     total[:, tx:] if need_rx else None, error,
                     perf_counter() - wall, process_time() - cpu)

    def jacobian(self, state, *, columns=None):
        """Exact complex Jacobian wrt real material, [Tx*Rx, pixel]."""
        tx, rx = self._field_pair(state, columns)
        self.counts["jacobian"] += 1
        product = np.einsum("pt,pr->trp", tx, rx, optimize=True)
        product *= self.coeff * self.loss_factor
        return product.reshape(-1, tx.shape[0])

    def _field_pair(self, state, columns=None):
        if state.rx_total is None:
            raise ValueError("The derivative requires state(m, need_rx=True)")
        if columns is None:
            return state.tx_total, state.rx_total
        return state.tx_total[columns], state.rx_total[columns]

    def jvp(self, state, delta):
        """Exact Jacobian action, with output in [Tx,Rx] order."""
        tx, rx = self._field_pair(state)
        self.counts["jvp"] += 1
        return self.coeff * self.loss_factor * (tx.T @ (np.asarray(delta).reshape(-1, 1) * rx))

    def jtp(self, state, cotangent):
        """Real pullback against the usual complex Frobenius inner product."""
        tx, rx = self._field_pair(state)
        self.counts["jtp"] += 1
        value = np.sum((tx @ np.asarray(cotangent).conj()) * rx, axis=1)
        return np.real(self.coeff * self.loss_factor * value)

    def forward(self, m):
        return self.state(m, need_rx=False).data

    def born(self, m):
        return (self.S @ (self.loss_factor * np.asarray(m).reshape(-1, 1) * self.E)).T
