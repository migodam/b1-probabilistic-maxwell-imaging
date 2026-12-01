"""Frozen calibrated 3-chain load actions and reciprocal Virtual VNA recovery."""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.optimize import least_squares

from loaded_vie import loaded_response

CHAINS = (0, 2, 5)
DWELL_S = .001
ENERGY_J = .0001
RECEIVER_SIGMAS = (0., 2e-7, 2e-6)
NOISE_CASES = ("ideal", "calibrated_quiet", "calibrated_stress")


@dataclass(frozen=True)
class LoadAction:
    name: str
    mode: str
    gamma: np.ndarray
    disabled_sources: tuple = ()


def load_protocol(ports=8, chains=CHAINS, *, anchor=False):
    """Known hardware settings including fixture offsets and phase delays.

    The calibrated Gamma matrices are complex, reciprocal, and contractive.
    The ideal-command matrices serve a load-parasitic ablation.
    """
    hidden = np.setdiff1d(np.arange(ports), chains)
    p = np.arange(len(hidden))
    offset = .055 * (1 + .07 * p) * np.exp(1j * (.25 + .13 * p))
    path = (.96 - .012 * p) * np.exp(1j * (.08 + .11 * p))
    action, ideal = [], []

    def add(name, mode, hidden_matrix):
        full, simple = np.zeros((ports, ports), complex), np.zeros((ports, ports), complex)
        sel = np.ix_(hidden, hidden)
        simple[sel] = hidden_matrix
        full[sel] = np.diag(offset) + path[:, None] * hidden_matrix * path[None, :]
        if np.linalg.norm(full, 2) >= 1:
            raise ArithmeticError(f"Non-passive calibrated load {name}")
        action.append(LoadAction(name, mode, full))
        ideal.append(LoadAction(name, mode, simple))

    m = len(hidden)
    def blank():
        return np.zeros((m, m), complex)

    add("reference", "independent", blank())
    for i in range(m):
        for j, g in enumerate((.79, -.73, .77j)):
            a = blank()
            a[i, i] = g
            add(f"single_{hidden[i]}_{j}", "independent", a)
    for i, j in combinations(range(m), 2):
        for k, (v, q) in enumerate(((.73, -.77), (.76j, .75 * np.exp(-.32j)))):
            a = blank()
            a[i, i], a[j, j] = v, q
            add(f"pair_{hidden[i]}_{hidden[j]}_{k}", "independent", a)
    edges = [(i, i + 1) for i in range(m - 1)] + [(m - 1, 0)]
    for i, j in edges:
        for k, q in enumerate((.75, .72j)):
            a = blank()
            a[i, i], a[j, j] = .08j, -.06
            a[i, j] = a[j, i] = q
            add(f"coupled_{hidden[i]}_{hidden[j]}_{k}", "coupled", a)
    def reference_anchor(name, mode, port, amplitude):
        # Calibrated absolute-reference coupler from the first monitored port.
        # The monitored port reads b but is not used as a source in this action.
        monitor = chains[0]
        full, simple = np.zeros((ports, ports), complex), np.zeros((ports, ports), complex)
        full[hidden, hidden] = offset
        full[monitor, monitor] = .052 * np.exp(.13j)
        idx = np.flatnonzero(hidden == port)[0]
        full[monitor, port] = full[port, monitor] = amplitude * path[idx] * .95 * np.exp(.1j)
        simple[monitor, port] = simple[port, monitor] = amplitude
        action.append(LoadAction(name, mode, full, (monitor,)))
        ideal.append(LoadAction(name, mode, simple, (monitor,)))
        if np.linalg.norm(full, 2) >= 1:
            raise ArithmeticError(f"Non-passive reference anchor {name}")

    if anchor:
        reference_anchor("phase_anchor_0", "anchor", hidden[0], .72)
        reference_anchor("phase_anchor_1", "anchor", hidden[-1], .68j)
    rng = np.random.default_rng(561293)
    for k in range(6):
        a = np.diag(.52 * np.exp(2j * np.pi * rng.random(m)))
        if k % 2:
            for i, j in edges[::2]:
                a[i,j] = a[j,i] = .25 * np.exp(2j * np.pi * rng.random())
        add(f"hold_{k}", "held", a)
    if anchor:
        reference_anchor("phase_anchor_hold_0", "anchor_held", hidden[1], .65*np.exp(.45j))
        reference_anchor("phase_anchor_hold_1", "anchor_held", hidden[-2], .7*np.exp(-.68j))
    return action, ideal


def predict(s, gamma, chains=CHAINS, active=None):
    drive = np.eye(len(s))[:, chains]
    if active is not None:
        drive *= active
    return loaded_response(s, gamma, drive)[list(chains)]


def active_sources(actions, chains=CHAINS):
    return np.array([[p not in a.disabled_sources for p in chains] for a in actions])


def exposed_gamma(gamma, size, natural=None):
    if size == len(gamma):
        return gamma
    out = np.zeros((size, size), complex)
    count = len(gamma)
    out[:count, :count] = gamma
    if natural is not None:
        out[count:, count:] = natural
    return out


def acquire_runs(vie, state, actions, chains=CHAINS, energy=ENERGY_J, natural=None,
                 *, audit=True, independent_indices=(), tx=None, dwell_s=DWELL_S):
    """Select each closed load before solving the corresponding VIE shots."""
    masks = active_sources(actions, chains)
    tx = np.ones(len(chains), complex) if tx is None else np.asarray(tx, complex)
    power_per_shot = energy / (dwell_s * masks.sum())
    factor = np.sqrt(masks.sum() / np.sum(masks * abs(tx)**2))
    base = np.eye(vie.size)[:, chains] * np.sqrt(power_per_shot) * factor * tx
    waves, ledger = [], []
    for i, action in enumerate(actions):
        selected = masks[i]
        incident = base[:, selected]
        full = exposed_gamma(action.gamma, vie.size, natural)
        if audit:
            b, report = vie.acquire(state, full, incident, independent=i in independent_indices)
            ledger.append({"load_id": action.name, "type": action.mode,
                           "launch_ports": np.array(chains)[selected].tolist(),
                           "shots": int(selected.sum()), "dwell_s": dwell_s * int(selected.sum()),
                           "incident_J": float(dwell_s * sum(report["incident_W"])), **report})
        else:
            b = vie.acquire(state, full, incident, audit=False)
        read = np.zeros((len(chains), len(chains)), complex)
        read[:, selected] = b[list(chains)]
        waves.append(read)
    return np.asarray(waves), ledger, np.sqrt(power_per_shot)


def virtual_recover(readings, gammas, initial, chains=CHAINS, warm=None, active=None):
    """Fit symmetric complex S to normalized load-state responses.

    Use analytic derivatives and an exhaustive sign search on the hidden modes
    when the independent-only fit is supplied as a warm start.
    """
    gammas = np.array(gammas)
    s0 = np.asarray(initial)
    n = len(s0)
    hidden = np.setdiff1d(np.arange(n), chains)
    p, q = np.triu_indices(n)
    r, c = np.triu_indices(len(chains))
    drive = np.eye(n, dtype=complex)[:, chains]
    identity = np.eye(n)
    active = np.ones((len(gammas), len(chains)), bool) if active is None else active
    select = active[:, c]
    u = readings[:, r, c][select]

    def predict_upper(s, differentiate=False):
        a = np.linalg.solve(identity - gammas @ s, np.broadcast_to(drive, (len(gammas), *drive.shape)))
        y = (s @ a)[:, list(chains)]
        if not differentiate:
            return y[:, r, c][select]
        jac = a[:, p[:, None], r] * a[:, q[:, None], c]
        sym = a[:, q[:, None], r] * a[:, p[:, None], c]
        jac += (p != q)[None, :, None] * sym
        return y[:, r, c][select], jac.transpose(0, 2, 1)[select]

    candidates = []
    if warm is not None:
        for bits in product([1., -1.], repeat=len(hidden)):
            d = np.ones(n)
            d[hidden] = bits
            s = d[:, None] * warm * d[None, :]
            candidates.append((float(np.linalg.norm(predict_upper(s) - u)), list(bits), s))
        candidates.sort(key=lambda v: v[0])
        start = candidates[0][2]
    else:
        start = s0

    def sym(x):
        out = np.zeros_like(s0)
        out[p, q] = x[:len(p)] + 1j * x[len(p):]
        out[q, p] = out[p, q]
        return out

    def cost(v):
        err = (predict_upper(sym(v)) - u).ravel()
        return np.concatenate((err.real, err.imag))

    def derivative(v):
        _, j = predict_upper(sym(v), True)
        return np.block([[j.real, -j.imag], [j.imag, j.real]])

    x0 = np.r_[start[p,q].real, start[p,q].imag]
    opt = least_squares(cost, x0, jac=derivative, ftol=1e-13, xtol=1e-13,
                        gtol=2e-14, max_nfev=150)
    sv = np.linalg.svd(opt.jac, compute_uv=False)
    return sym(opt.x), dict(nfev=opt.nfev, residual_norm=float(np.linalg.norm(opt.fun)),
                            min_jacobian_sv=float(sv[-1]), max_jacobian_sv=float(sv[0]),
                            success=bool(opt.success), stop=opt.message,
                            sign_candidates=[
                                dict(norm=e, signs=b) for e, b, _ in candidates])
