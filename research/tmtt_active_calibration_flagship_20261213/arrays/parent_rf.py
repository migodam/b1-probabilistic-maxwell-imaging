"""Inv_SLAM parent circuit subset. exp(+jwt), normalized to 50 ohm.
Sources: report_revision/rf/run_rf_reference_planes.py, ws4_run_analysis.py
and research/port_maxwell_full_audit_remediation_20261211/c_broadband_rf.py.
Preserve parent arithmetic, with the ON selection optionally per edge.
"""
import numpy as np
from scipy import linalg
Z0=50.
RON=1.6
CAP=40e-15
LEAD=.55e-9
BASE_NOISE=1e-4

def blocks(matrix):
    n = len(matrix) // 2
    return matrix[:n, :n], matrix[:n, n:], matrix[n:, :n], matrix[n:, n:]


def action(matrix, y):
    a, b, c, d = blocks(matrix)
    return linalg.solve((c @ y + d).T, (a @ y + b).T, check_finite=False).T


def shift(y):
    i, z = np.eye(len(y)), np.zeros_like(y)
    return np.block([[i, y], [z, i]])


def series(z):
    i, y = np.eye(len(z)), np.zeros_like(z)
    return np.block([[i, y], [z, i]])


def w_to_y_matrix(n):
    eye = np.eye(n)
    return np.block([[-eye, eye], [eye, eye]])


def line_gamma(frequency, relative_epsilon):
    e_eff = relative_epsilon + .12 * (frequency / 6e9)**2
    return (.22 + .31 * np.sqrt(frequency / 1e9)) + 2j * np.pi * frequency * np.sqrt(e_eff) / 299792458.


def line_abcd(gamma_length, impedance):
    c, s = np.cosh(gamma_length), np.sinh(gamma_length)
    return np.block([[np.diag(c), np.diag(s / impedance)], [np.diag(s * impedance), np.diag(c)]])


def stamp(y, i, j, element):
    y[np.ix_([i, j], [i, j])] += element


def edge(y, i, j, admittance):
    stamp(y, i, j, admittance * np.asarray([[1., -1.], [-1., 1.]]))


def line(y, i, j, gamma_length, impedance):
    s, c = np.sinh(gamma_length), np.cosh(gamma_length)
    stamp(y, i, j, np.array([[c, -1.], [-1., c]]) / (s * impedance))


def eliminate(y, n):
    return y[:n, :n] - y[:n, n:] @ linalg.solve(y[n:, n:], y[n:, :n], check_finite=False)


def ring_edges(n):
    return [(0, 1)] if n == 2 else [(k, (k + 1) % n) for k in range(n)]


def fixed_off(f, n):
    y = np.eye(n, dtype=complex) * (0.0015 + 50j * 2 * np.pi * f * .098e-12)
    for i, j in ring_edges(n):
        edge(y, i, j, 50j * 2 * np.pi * f * .016e-12)
    return y


def make_dut(n, rng, offset=0.):
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q * (rng.uniform(.56, 1.07, n) + offset + 1j * rng.uniform(-.36, .36, n))) @ q.T


def background_matrix(f, n):
    return line_abcd(line_gamma(f, 2.05) * (.34 + .037 * np.cos(np.arange(n) * 1.1)),
                     .97 + .077 * np.sin(np.arange(n)))


def up_fixture(f, n):
    w = 2 * np.pi * f
    y = np.eye(n, dtype=complex) * .014
    for i, j in ring_edges(n):
        edge(y, i, j, .018 + 50j * w * .034e-12)
    line_m = line_abcd(line_gamma(f, 2.25) * (.43 + .13 * np.sin(np.arange(n) * 1.3)),
                       1. + .08 * np.cos(np.arange(n) * .7))
    return w_to_y_matrix(n) @ shift(y) @ line_m


def sample_sym_noise(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * (sigma / np.sqrt(2.0))
    return np.triu(z) + np.triu(z, 1).T


def branch_increment(frequency, ohm, ron, capacitance, inductance):
    """Difference of the ON/OFF branch admittances over a physical resistor."""
    jw = 2j * np.pi * frequency
    off = Z0 / (ohm + jw * inductance + 1 / (1e-9 + jw * capacitance))
    on = Z0 / (ohm + ron + jw * inductance)
    return on - off, off


def passive_ring(frequency, n, resistance, capacitor, enabled, half_trace=.006):
    """Ring with traces, finite bridge contacts, common pad shunts and local loads."""
    connections = ring_edges(n)
    y = np.zeros((n + 2 * len(connections),) * 2, complex)
    w = 2 * np.pi * frequency
    for k, (i, j) in enumerate(connections):
        left, right = n + 2 * k, n + 2 * k + 1
        half = line_gamma(frequency, 3.08) * half_trace * (1 + .035 * np.sin(1.7 * k))
        line(y, i, left, half, 61. / Z0)
        line(y, j, right, half, 61. / Z0)
        contact = 2 * (resistance if (enabled if isinstance(enabled,bool) else enabled[k]) else 1 / (1e-9 + 1j * w * capacitor))
        edge(y, left, right, Z0 / (82 + contact + 1j * w * (.47e-9 + 4 * LEAD)))
        y[left, left] += Z0 * 1j * w * .071e-12
        y[right, right] += Z0 * 1j * w * .063e-12
    return eliminate(y, n)


def diag_resistors(n, count, lower, upper):
    if count == 1:
        return [np.geomspace(lower, upper, n)]
    size = int(np.ceil(np.sqrt(n)))
    levels = np.geomspace(lower, upper, size)
    index = np.arange(n)
    return [levels[index // size], levels[index % size]]


def physical_bank(frequency, n, diagonal, scalar, mode, rng, half_trace=.006):
    identity = np.eye(n, dtype=complex)
    ron = RON + (.25 if mode == "relaxed" else 0)
    cap = CAP * (1.2 if mode == "relaxed" else 1)
    gain, off = branch_increment(frequency, scalar, ron, cap, 2 * LEAD)
    states = [np.zeros_like(identity), gain * identity, 2 * gain * identity]
    common_off = 2 * off * identity.copy()
    for resistance in diagonal:
        if mode == "tolerance":
            resistance = resistance * (1 + rng.uniform(-.01, .01, n))
        change, off = branch_increment(frequency, resistance, ron, cap, 2 * LEAD)
        states.append(np.diag(change))
        common_off += np.diag(off)
    off_ring = passive_ring(frequency, n, ron, cap, False, half_trace)
    common_off += off_ring
    states.append(passive_ring(frequency, n, ron, cap, True, half_trace) - off_ring)
    return states, common_off


