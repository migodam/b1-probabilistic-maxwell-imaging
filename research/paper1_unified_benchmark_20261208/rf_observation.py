"""Raw-wave observation on a declared active port plane.

The inversion entry point in this module only opens its legal packet. Held
frequency, port, RF truth and material arrays are outside this interface.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIRECTORY = ROOT / '.artifacts/paper1_unified_benchmark_20261208/rf'
FREQUENCIES = np.array([.88, 1., 1.12])
SIGMA = 2e-4
TE_CASES = ('TEWB01', 'TEWB02', 'TEWB04', 'TEWB05', 'TEWB07', 'TEWB08')
VECTOR_CASES = tuple(f'pmwb3d_blind_{i:02d}' for i in range(6))
REGIMES = ('R1', 'R2', 'R3')
DIRECT = ('oracle', 'stale_solt', 'per_port_refresh', 'shared_m_seven',
          'native_five', 'four_0p5', 'four_1p0')
ACTIVE = ('shallow', 'shallow_profile', 'deep_plain', 'deep_fixed', 'deep_adaptive')
METHODS = DIRECT + ACTIVE
TAIL_PRIOR = .035


def sym(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) * .5


def upper(matrix):
    return matrix[..., *np.triu_indices(matrix.shape[-1])]


@dataclass(frozen=True)
class Chart:
    """Reciprocal wave map W(Y)=A+K(Q+Y)^-1 K^T."""

    a: np.ndarray
    k: np.ndarray
    q: np.ndarray

    def shift(self, offset):
        return Chart(self.a, self.k, sym(self.q + offset))

    @classmethod
    def from_matrix(cls, matrix):
        n = len(matrix) // 2
        ar, br = matrix[:n, :n], matrix[:n, n:]
        cr, dr = matrix[n:, :n], matrix[n:, n:]
        inverse = np.linalg.inv(cr)
        a = sym(ar @ inverse)
        q = sym(inverse @ dr)
        beta = np.trace(cr.T @ (br - ar @ q)) / n
        return cls(a, np.sqrt(complex(beta)) * inverse.T, q)

    def matrix(self):
        c = np.linalg.inv(self.k.T)
        d = c @ self.q
        return np.block([[self.a @ c, self.a @ d + self.k], [c, d]])

    def array(self):
        return np.stack((self.a, self.k, self.q))

    def apply(self, y, tangent=None):
        inverse = np.linalg.inv(self.q + y)
        left = self.k @ inverse
        wave = sym(self.a + left @ self.k.T)
        if tangent is None:
            return wave
        return wave, sym(-left[..., None, :, :] @ tangent @ left[..., None, :, :].swapaxes(-1, -2))

    def inverse(self, wave):
        return sym(self.k.T @ np.linalg.solve(wave - self.a, self.k) - self.q)


def reduce_ports(z, index, reserve_load, tangent=None):
    """Eliminate ports terminated in the original, unchanged TE load."""
    if len(index) == len(z):
        return sym(z) if tangent is None else (sym(z), sym(tangent))
    idle = np.setdiff1d(np.arange(len(z)), index)
    yy = z[np.ix_(idle, idle)] + np.linalg.inv(reserve_load)
    response = np.linalg.solve(yy, z[np.ix_(idle, index)])
    left = np.zeros((len(index), len(z)), complex)
    left[:, index] = np.eye(len(index))
    left[:, idle] = -response.T
    result = sym(left @ z[:, index])
    return result if tangent is None else (result, sym(left @ tangent @ left.T))


def active_inputs(z, series, compensation, bridge, tail, tangent=None):
    """Known downstream series interventions and an additional loaded bridge.

    A shallow bank acts on the sum of the unknown DUT admittance and its
    downstream tail shunt. A deep bank sees zero tail by construction.
    """
    bare = np.linalg.inv(z)
    u = sym(bare + tail)
    left = np.linalg.inv(np.eye(len(z)) + u @ series)
    delta = left @ u - u + compensation
    ub = u + bridge
    left_b = np.linalg.inv(np.eye(len(z)) + ub @ series[0])
    values = sym(np.concatenate((delta, (left_b @ ub - u)[None]), axis=0))
    if tangent is None:
        return values
    du = -bare @ tangent @ bare
    load_jac = left[:, None] @ du @ left[:, None].swapaxes(-1, -2) - du
    bridge_jac = left_b @ du @ left_b.T - du
    return values, sym(np.concatenate((load_jac, bridge_jac[None]), axis=0))


def profile_shallow(chart, z, dz, series, comp, bridge, nominal_tail, observed, sigma):
    """Profile a bounded complex diagonal tail with a fixed board prior.

    The final pseudo-row contains only the quadratic tail prior, represented
    on the diagonal. All earlier rows are paid RF states. The returned tangent
    uses the variable-projection Gauss–Newton derivative of the profiled step.
    """
    from scipy.optimize import least_squares

    n = len(z)
    nstate = len(series) + 1
    r, c = np.triu_indices(n)
    diagonal = r == c
    elems = np.eye(n)[:, :, None] * np.eye(n)[:, None, :]
    tail_basis = np.concatenate((elems, 1j * elems))
    # Derivatives are convenient as synthetic dZ because d(U+P)/dZ is exact.
    tail_as_z = -z @ tail_basis @ z
    limit = .14
    floor = max(-limit, -.9 * np.linalg.eigvalsh(nominal_tail.real)[0])
    low = np.r_[np.full(n, floor), np.full(n, -limit)]
    high = np.full(2*n, limit)
    prior = np.zeros((len(r), 2*n), complex)
    prior[diagonal, :n] = np.eye(n) / TAIL_PRIOR
    prior[diagonal, n:] = 1j * np.eye(n) / TAIL_PRIOR
    scale = sigma[:, None]

    def real_stack(array, parameters=False):
        values = array.reshape(-1, array.shape[-1]) if parameters else array.ravel()
        return np.concatenate((values.real, values.imag))

    def evaluate(eta, tangent):
        tail = nominal_tail + np.diag(eta[:n] + 1j * eta[n:])
        raw = active_inputs(z, series, comp, bridge, tail, tangent)
        input_y, d_input = raw
        wave, jac = pack_prediction(chart.apply(input_y, d_input), tangent)
        append = prior @ eta
        return np.concatenate((wave, append[None])), jac

    def residual(eta):
        value, _ = evaluate(eta, tail_as_z)
        return real_stack((value - observed) / scale)

    def differential(eta):
        _, j = evaluate(eta, tail_as_z)
        padded = np.concatenate((j, prior[None]))
        return real_stack(padded / scale[..., None], parameters=True)

    best = least_squares(residual, np.zeros(2*n), jac=differential, bounds=(low, high),
                         max_nfev=8, ftol=1e-7, gtol=1e-6, xtol=1e-7)
    if dz is None:
        result, _ = evaluate(best.x, tail_as_z)
        return result, None
    result, full_jacobian = evaluate(best.x, np.concatenate((dz, tail_as_z)))
    j_material = np.concatenate((full_jacobian[..., :len(dz)], np.zeros((1, len(r), len(dz)))))
    j_tail = np.concatenate((full_jacobian[..., len(dz):], prior[None]))
    free = best.active_mask == 0
    a = real_stack(j_tail[..., free] / scale[..., None], parameters=True)
    b = real_stack(j_material / scale[..., None], parameters=True)
    parameter_tangent = -np.linalg.lstsq(a, b, rcond=1e-10)[0]
    return result, j_material + j_tail[..., free] @ parameter_tangent


@dataclass
class RFObservation:
    """Legal data and frozen RF maps for one material, condition and method."""

    case: str
    regime: str
    method: str
    z_background: np.ndarray
    zero_impedance: np.ndarray
    effective_impedance: np.ndarray
    active_port_index: np.ndarray
    reserve_load: np.ndarray
    maps: tuple
    wave: np.ndarray
    sigma: np.ndarray
    series: np.ndarray
    compensation: np.ndarray
    bridge: np.ndarray
    tail: np.ndarray
    anchors: np.ndarray
    anchor_wave: np.ndarray
    anchor_sigma: np.ndarray
    seconds: float
    audit: dict
    frequencies: np.ndarray

    def native_increment_band(self, k):
        if self.method not in DIRECT:
            raise ValueError('A natural-plane differential increment requires a direct background map.')
        i, j = np.triu_indices(self.zero_impedance.shape[-1])
        wave = np.zeros_like(self.zero_impedance[k])
        wave[i, j] = wave[j, i] = self.wave[k, 0]
        return self.maps[k].inverse(wave)

    def predict_admittance_band(self, k, delta_u, tangent=None):
        if self.method not in DIRECT:
            raise ValueError('This method requires its target-period loaded-state input.')
        result = self.maps[k].apply(np.asarray(delta_u)[None], tangent)
        return pack_prediction(result, tangent)

    def direct_input_band(self, k, z):
        """Map the natural physical port plane into the method's RF chart."""
        u = np.linalg.inv(z)
        ub = np.linalg.inv(self.zero_impedance[k])
        if self.method == 'shared_m_seven':
            # The seventh state separates absolute *effective* admittance.
            # The physics still predicts the DUT-plane Z. Translate the
            # characterized fixed parallel board admittance at each endpoint;
            # its contribution then cancels in the relative RF input.
            effective_ub = np.linalg.inv(self.effective_impedance[k])
            board = effective_ub - ub
            return (u + board - effective_ub)[None], u
        return (u - ub)[None], u

    def predict_band(self, k, z, dz=None):
        reduced = reduce_ports(z, self.active_port_index, self.reserve_load[k], dz)
        active_z, tangent = (reduced, None) if dz is None else reduced
        if self.method == 'shallow_profile':
            return profile_shallow(self.maps[k], active_z, tangent, self.series[k], self.compensation[k],
                                   self.bridge[k], self.tail[k], self.wave[k], self.sigma[k])
        if self.method in DIRECT:
            delta, u = self.direct_input_band(k, active_z)
            if tangent is not None:
                tangent = -u @ tangent @ u
            result = self.maps[k].apply(delta, tangent)
        else:
            state = active_inputs(active_z, self.series[k], self.compensation[k], self.bridge[k], self.tail[k], tangent)
            raw_load, load_tangent = (state, None) if tangent is None else state
            result = self.maps[k].apply(raw_load, load_tangent)
        return pack_prediction(result, tangent)

    def predict(self, z, dz=None):
        rows = [self.predict_band(k, item, None if dz is None else dz[k]) for k, item in enumerate(z)]
        return np.stack([row[0] for row in rows]), (None if dz is None else np.stack([row[1] for row in rows]))


def pack_prediction(result, tangent):
    if tangent is None:
        return upper(result), None
    wave, jacobian = result
    return upper(wave), np.moveaxis(upper(jacobian), -2, -1)


def load_observation(case, regime, method, directory=None):
    directory = DEFAULT_DIRECTORY if directory is None else Path(directory)
    path = directory / 'legal' / f'{case}__{regime}.npz'
    with np.load(path, allow_pickle=False) as archive:
        audit = json.loads(str(archive['metadata']))['methods'][method]
        if audit.get('failed'):
            raise ValueError(f'{case} / {regime} / {method} was not calibrated: {audit["reason"]}')

        def get(key):
            return archive[f'{method}__{key}']

        maps = tuple(Chart(*materials) for materials in get('chart'))
        return RFObservation(case, regime, method, archive['z_background'], archive['zero_impedance'],
                             get('effective_impedance'), archive['active_port_index'], archive['reserve_load'],
                             maps, get('wave'), get('sigma'), get('series'), get('compensation'), get('bridge'),
                             get('tail'), get('anchors'), get('anchor_wave'), get('anchor_sigma'),
                             float(audit['seconds']), audit, archive['frequencies'])
