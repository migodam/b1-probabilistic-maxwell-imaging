"""Reciprocal wave calibration, series loading, and finite passive shunt selection."""

from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular, sqrtm


ROOT = Path(__file__).resolve().parents[2]
for source in ('port_maxwell_20261203/w3_learning_graft', 'port_branch_inversion_20261206'):
    sys.path.insert(0, str(ROOT / '.artifacts' / source))

from pm_raw_gls import reciprocal_fit
from w3_calibration import fit_native_background


METHODS = ('uncompensated', 'fixed', 'adaptive', 'background_gls')
CONDITIONS = ('nominal', 'shared', 'unshared')
SIGMA_40MS = 3e-4
TIME_BUDGET = 16.
PILOT_SHARE = .12
SWITCH_SECONDS = .035
DRIVE_SECONDS = .005
SHUNT_STEP = .005
MAX_BRANCH = 8.


def sym(a):
    return (a + np.swapaxes(a, -1, -2)) / 2


def independent(a):
    return a[..., *np.triu_indices(a.shape[-1])]


def pack(a):
    x = independent(a).ravel()
    return np.r_[x.real, x.imag]


def matrix_basis(n):
    rows, cols = np.triu_indices(n)
    ans = np.zeros((len(rows), n, n))
    ans[np.arange(len(rows)), rows, cols] = 1.
    ans[np.arange(len(rows)), cols, rows] = 1.
    return ans


@dataclass
class Chart:
    a: np.ndarray
    k: np.ndarray
    q: np.ndarray

    def apply(self, y):
        return self.a + self.k @ np.linalg.solve(self.q + y, np.broadcast_to(self.k.T, y.shape))

    def inverse(self, w):
        return sym(self.k.T @ np.linalg.solve(w-self.a, self.k) - self.q)

    def matrix(self):
        c = np.linalg.inv(self.k.T)
        d = c @ self.q
        return np.block([[self.a @ c, self.a @ d + self.k], [c, d]])

    @classmethod
    def from_matrix(cls, matrix):
        n = len(matrix) // 2
        a, b = matrix[:n, :n], matrix[:n, n:]
        c, d = matrix[n:, :n], matrix[n:, n:]
        c_inv = np.linalg.inv(c)
        q = c_inv @ d
        return cls(sym(a @ c_inv), b - a @ q, sym(q))


def standards(n):
    eye = np.eye(n)
    edges = eye - np.roll(eye, 1, axis=0)
    label = np.linspace(.38, 2.36, n)
    ideal = np.stack([0 * eye, eye, 2 * eye, np.diag(label), .60 * eye + .39 * edges.T @ edges])
    actual = ideal.astype(complex)
    # Perturbations are measured and used in GLS. The first three labels remain exact.
    actual[3] += np.diag(.002 * np.cos(np.arange(n)) - .002j * np.linspace(.5, 1., n))
    actual[4] += (.004 - .003j) * edges.T @ edges
    return ideal, actual


def calibrate(ideal, loads, waves, sigma, prior):
    started = perf_counter()
    failures = []
    try:
        first, _ = fit_native_background(ideal, waves)
    except (ValueError, np.linalg.LinAlgError) as exc:
        failures.append(str(exc))
        first = prior.matrix()
    candidates = []
    for seed in (first, prior.matrix()):
        try:
            mat, details = reciprocal_fit(loads, waves, seed, sigma)
            chart = Chart.from_matrix(mat)
            finite = all(np.isfinite(x).all() for x in (chart.a, chart.k, chart.q))
            if finite:
                candidates.append((details['final_rms_sigma'], chart, details))
                if details['final_rms_sigma'] <= 1.55:
                    break
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            failures.append(str(exc))
    if not candidates:
        return prior, {'fallback': True, 'failures': failures, 'seconds': perf_counter() - started}
    _, selected, report = min(candidates, key=lambda item: item[0])
    report.update(fallback=False, failures=failures, seconds=perf_counter() - started)
    return selected, report


def shunt_bank(y):
    """Quantize the labeled RLC branch values, preserving strict dissipative margin."""
    n = len(y)
    row, col = np.triu_indices(n, 1)
    real = np.zeros((n, n))
    imag = real.copy()

    def quantize(x, low):
        return np.clip(SHUNT_STEP * np.round(x / SHUNT_STEP), low, MAX_BRANCH)

    # Resistive edges have a fixed difference or sum mode. Each contributes |g| to both grounds.
    real[row, col] = real[col, row] = quantize(y.real[row, col], -MAX_BRANCH)
    real_load = np.abs(real).sum(axis=1)
    real_ground = quantize(np.diag(y.real) - real_load, SHUNT_STEP)
    np.fill_diagonal(real, real_load + real_ground)

    # Reactive edges are difference-mode branches with either signed susceptance.
    imag[row, col] = imag[col, row] = quantize(y.imag[row, col], -MAX_BRANCH)
    imag_ground = quantize(np.diag(y.imag) + imag.sum(axis=1), -MAX_BRANCH)
    np.fill_diagonal(imag, imag_ground - imag.sum(axis=1))
    return real + 1j * imag


def positive_series_root(delta, series):
    r = np.sqrt(np.diag(series).real)
    reduced = r[:, None] * delta * r[None, :]
    identity = np.eye(len(series))
    root = sqrtm(identity - 4 * np.linalg.inv(reduced))
    result = sym(r[:, None] * ((root-identity)/2) * r[None, :])
    floor = np.linalg.eigvalsh(result.real)[0]
    if not np.isfinite(result).all() or floor < 1e-4:
        raise ValueError('principal square root is not strictly dissipative in the accessible impedance chart')
    predicted = series_delta(result, series)
    if np.linalg.norm(predicted - delta) > 1e-6 * (1 + np.linalg.norm(delta)):
        raise ValueError('principal square root does not reproduce the decoded series difference')
    return result


def series_delta(z, s):
    return sym(np.linalg.inv(z+s) - np.linalg.inv(z))


def mixed_bridge(n):
    eye = np.eye(n)
    v, w = eye[0]-eye[1], eye[2]-eye[3]
    return .17 * eye + (.20 + .27j) * np.outer(v,v) + (.18 - .12j) * np.outer(w,w)


def science_inputs(z, series, compensation, bridge, jac=None):
    """Two full-depth standards and one series state with a bare-side mixed bridge."""
    u = np.linalg.inv(z)
    loaded = np.linalg.inv(z[None, ...] + series)
    h = u + bridge
    left = np.linalg.inv(np.eye(len(z)) + h @ series[0])
    values = np.concatenate((loaded-u+compensation, (left @ h - u)[None]), axis=0)
    if jac is None:
        return sym(values)
    du = -u @ jac @ u
    loaded_jac = -loaded[:, None, ...] @ jac @ loaded[:, None, ...]
    bridge_jac = left @ du @ left.T
    dloads = np.concatenate((loaded_jac-du, (bridge_jac-du)[None]), axis=0)
    return sym(values), sym(dloads)


def predict(chart, inputs, tangent):
    lhs = chart.k @ np.linalg.inv(chart.q + inputs)
    value = sym(chart.a + lhs @ chart.k.T)
    if tangent is None:
        return value
    jac = -lhs[:, None] @ tangent @ lhs[:, None].swapaxes(-1, -2)
    return value, sym(jac)


def chart_jacobian(chart, inputs):
    n = len(chart.k)
    idx = np.triu_indices(n)
    tri = matrix_basis(n)
    basis_k = np.eye(n*n).reshape(n*n, n, n)
    left = chart.k @ np.linalg.inv(inputs + chart.q)
    da = np.broadcast_to(tri[:, *idx].T, (len(inputs), len(tri), len(tri)))
    dq = -(left[:, None] @ tri @ left[:, None].swapaxes(-1,-2))[..., *idx].transpose(0, 2, 1)
    dk = basis_k @ left[:, None].swapaxes(-1,-2)
    dk = (dk + dk.swapaxes(-1,-2))[..., *idx].transpose(0, 2, 1)
    return np.concatenate((da, dq, dk), axis=-1)


def real_jacobian(complex_jac):
    flat = complex_jac.reshape(-1, complex_jac.shape[-1])
    return np.block([[flat.real, -flat.imag], [flat.imag, flat.real]])


def leverage_root(chart, anchors, sigma):
    return np.linalg.qr(real_jacobian(chart_jacobian(chart, anchors)/sigma), mode='r')


def choose_compensations(z, series, loads, chart, sigma_a, sigma_s):
    """Optimize propagated average variance over a finite menu from distinct anchors."""
    upper = leverage_root(chart, loads, sigma_a)
    bank = []
    for ri, s in enumerate(series):
        delta = series_delta(z,s)
        compensation = np.stack([shunt_bank(anchor-delta) for anchor in loads])
        input_guess = delta + compensation
        jac = chart_jacobian(chart, input_guess) / sigma_s[ri]
        losses = []
        for jac_k in jac:
            qr_t = solve_triangular(upper.T, real_jacobian(jac_k).T, lower=True)
            losses.append(np.linalg.norm(qr_t)**2)
        bank.append((compensation, np.array(losses), input_guess))
    # With trace loss, the cross-state covariance does not contribute to the objective.
    joint = bank[0][1][:, None] + bank[1][1][None, :]
    np.fill_diagonal(joint, np.inf)
    i, j = np.unravel_index(np.argmin(joint), joint.shape)
    chosen = np.stack([bank[0][0][i], bank[1][0][j]])
    local_distances = [np.linalg.norm(value[k]-loads[k], 2) for (_,_,value),k in zip(bank,(i,j))]
    return chosen, {'anchors': [int(i),int(j)], 'estimated_input_errors': list(map(float,local_distances)),
                    'loss': float(joint[i,j]), 'passivity_floor': float(np.linalg.eigvalsh(chosen.real).min())}


def calibration_metrics(z, series, comp, bridge, chart, loads, std_a, std_s):
    """First-order independent anchor/receiver noise audit at a sealed physical target."""
    inputs, derivatives = science_inputs(z, series, comp, bridge, matrix_basis(len(z)))
    result = {}
    for count, key in ((2,'series'), (3,'all')):
        jac = real_jacobian(chart_jacobian(chart, inputs[:count]) / std_s[:count,None,None])
        r = leverage_root(chart, loads, std_a)
        transfer = solve_triangular(r.T, jac.T, lower=True).T
        cov = np.eye(len(transfer)) + transfer @ transfer.T
        _, dz_wave = predict(chart, inputs[:count], derivatives[:count])
        jac_z = real_jacobian(independent(dz_wave).transpose(0,2,1)/std_s[:count,None,None])
        rz = np.linalg.qr(jac_z, mode='r')
        covz0_root = solve_triangular(rz, np.eye(len(rz)))
        weighted = solve_triangular(cholesky(cov, lower=True), jac_z, lower=True)
        rzg = np.linalg.qr(weighted, mode='r')
        covzg_root = solve_triangular(rzg, np.eye(len(rzg)))
        covz0 = covz0_root @ covz0_root.T
        covzg = covzg_root @ covzg_root.T
        result[key] = {'wave_rms_factor': float(np.sqrt(np.trace(cov) / len(cov))),
                       'wave_max_factor': float(np.sqrt(eigvalsh(cov)[-1])),
                       'z_max_factor': float(np.sqrt(eigvalsh(covzg, covz0)[-1])),
                       'z_rms_sd': float(np.linalg.norm(covzg_root)/np.sqrt(2*len(covzg)))}
    return result


def scan_schedule(n, adaptive):
    overhead = SWITCH_SECONDS + n * DRIVE_SECONDS
    tp = PILOT_SHARE * TIME_BUDGET if adaptive else 0.
    precise_weights = np.array([.143] * 5 + [.112] * 2 + [.061])
    exact_int = precise_weights * (TIME_BUDGET - tp - 8 * overhead) / n
    pilot_int = (tp - 6*overhead)/(6*n) if adaptive else 0.
    std_precise = SIGMA_40MS*np.sqrt(.040/exact_int)
    std_pilot = SIGMA_40MS*np.sqrt(.040/pilot_int) if adaptive else None
    return exact_int, pilot_int, std_precise, std_pilot


def wave_noise(rng, n, count=1):
    i,j = np.triu_indices(n)
    v = (rng.standard_normal((count,len(i))) + 1j*rng.standard_normal((count,len(i))))/np.sqrt(2)
    a = np.zeros((count,n,n),dtype=complex)
    a[:,i,j] = a[:,j,i] = v
    return a


def hardware(n, frequency, seed, condition):
    rng = np.random.default_rng(seed)
    eye = np.eye(n)
    modes = rng.normal(size=(n,n)) / np.sqrt(n)
    g = .35*eye + .18*(modes@modes.T)
    skew = (modes-modes.T)/2
    common = 0 if condition == 'nominal' else 1
    c = np.diag((.96-.033*common)*np.exp((.045+.24*common)*1j*frequency*rng.uniform(.4,1.1,n)))
    c = c @ np.linalg.solve(eye-.31*common*skew,eye+.31*common*skew)
    p = (.015+.044*common)*g - (.002+.012*common)*1j*frequency*g
    if condition != 'unshared':
        return c, p, c.copy(), p.copy()
    phase = np.exp((.37j*frequency)*rng.uniform(-.6,1.15,n))
    c_t = np.diag(.94*phase) @ c
    r = rng.normal(size=(n,2)) / np.sqrt(n)
    extra = .075*np.diag(rng.uniform(.6,1.3,n)) + (.15-.15j*frequency)*(r@r.T)
    return c, p, c_t, p+extra


def exact_chart(z, feed, node_shunt):
    return Chart(-(feed@feed.T), np.sqrt(2)*feed, np.eye(len(z))+node_shunt+np.linalg.inv(z))


def receiver(z):
    n = z.shape[-1]
    eye = np.eye(n)
    return sym(eye-2*np.linalg.inv(eye+z))
