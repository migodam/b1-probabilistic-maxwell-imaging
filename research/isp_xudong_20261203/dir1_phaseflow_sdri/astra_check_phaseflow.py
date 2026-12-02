"""Independent original-frequency VIE, phase-edge and deep-shadow derivative checks.

Run from the project root with Gaussian/.venv_nn/bin/python. No optimizer, inverse
candidate or timing comparison is run here. Only archived *training* channels
enter the measured-frequency check. No production-metric code is imported.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter, process_time

import mpmath as mp
import numpy as np
import scipy
from scipy.linalg import lu_factor, lu_solve, solve
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = next(p for p in (Path.cwd(), *HERE.parents) if (p / "Gaussian").is_dir())
ORIGINAL = ROOT / ".artifacts/operator_fixedpoint_isp_20261202"
FRESNEL_ID = "fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01"
ETA = 0.05
ENVELOPE = 0.08


def power(x):
    return float(np.vdot(x, x).real)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized_error(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) /
                 max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1e-30))


@dataclass
class Medium:
    green: np.ndarray
    receiver: np.ndarray
    incident: np.ndarray
    basis: np.ndarray

    def state(self, m):
        q = self.basis @ m
        a = np.eye(len(q)) - q[:, None] * self.green
        lu = lu_factor(a)
        current = lu_solve(lu, q[:, None] * self.incident)
        total = self.incident + self.green @ current
        return q, lu, total, self.receiver @ current

    def tangent(self, state, direction):
        """Use the internal electric-field equation, independent of the current VJP."""
        q, _, total, _ = state
        direct = (self.basis @ direction)[:, None] * total
        field_slope = solve(np.eye(len(q)) - self.green * q[None, :], self.green @ direct)
        return self.receiver @ (direct + q[:, None] * field_slope)

    def pullback(self, state, cotangent):
        _, lu, total, _ = state
        response = lu_solve(lu, self.receiver.conj().T @ cotangent, trans=2)
        return self.basis.T @ np.real(total.conj() * response).sum(axis=1)


@dataclass
class Readout:
    media: list
    mapping: np.ndarray
    incident_ports: np.ndarray
    data: np.ndarray
    left: np.ndarray
    right: np.ndarray
    scale: np.ndarray

    def state(self, m):
        states = [model.state(m) for model in self.media]
        raw = np.concatenate([s[-1].ravel() for s in states])
        z = (self.incident_ports + self.mapping @ raw) / self.scale
        return states, z

    def jvp(self, states, direction):
        slopes = [op.tangent(s, direction).ravel() for op, s in zip(self.media, states)]
        return self.mapping @ np.concatenate(slopes) / self.scale

    def vjp(self, states, gradient):
        raw = self.mapping.conj().T @ (gradient / self.scale)
        out = np.zeros(self.media[0].basis.shape[1])
        start = 0
        for op, state in zip(self.media, states):
            shape = state[-1].shape
            stop = start + np.prod(shape)
            out += op.pullback(state, raw[start:stop].reshape(shape))
            start = stop
        return out


def scalar_edge(a, b, eta, rule):
    w = np.conj(a) * b
    if rule == "literal":
        return w / (np.abs(w) + eta**2)
    return w / (np.hypot(np.abs(a), eta) * np.hypot(np.abs(b), eta))


def edge_pullback(a, b, h, eta, rule):
    if rule == "literal":
        w = np.conj(a) * b
        rho = np.abs(w)
        p = rho + eta**2
        unit = np.divide(w, rho, out=np.zeros_like(w), where=rho > 0)
        # The product Jacobian first acts on w. Its two radial eigenvalues are
        # recovered without taking the derivative of |a| or |b| at zero.
        adj_w = h / p - unit * np.real(np.conj(w) * h) / p**2
        return b * np.conj(adj_w), a * adj_w
    sa, sb = np.hypot(np.abs(a), eta), np.hypot(np.abs(b), eta)
    w = np.conj(a) * b / (sa * sb)
    common = np.real(np.conj(h) * w)
    return b * np.conj(h) / (sa * sb) - common * a / sa**2, (
        a * h / (sa * sb) - common * b / sb**2)


def residual_and_jvp(z, data, left, right, dz, rule):
    a, b = z[left], z[right]
    w = a.conj()*b
    dw = dz[left].conj()*b + a.conj()*dz[right]
    if rule == "literal":
        rho = abs(w)
        tangential = np.divide(np.real(w.conj()*dw), rho, out=np.zeros_like(rho),
                               where=rho != 0)
        denominator = rho + ETA**2
        dq = (dw - w * tangential / denominator) / denominator
    else:
        sa2, sb2 = abs(a)**2 + ETA**2, abs(b)**2 + ETA**2
        denom = np.sqrt(sa2 * sb2)
        dq = (dw - w * (np.real(a.conj()*dz[left])/sa2
                        + np.real(b.conj()*dz[right])/sb2)) / denom
    raw = scalar_edge(a,b,ETA,rule) - scalar_edge(data[left],data[right],ETA,rule)
    env = .5 * (np.log(abs(z)**2 + ETA**2) - np.log(abs(data)**2 + ETA**2))
    de = np.real(z.conj()*dz) / (abs(z)**2 + ETA**2)
    def stack(edge, envelope):
        return np.r_[edge.real/np.sqrt(len(raw)), edge.imag/np.sqrt(len(raw)),
                     envelope*np.sqrt(ENVELOPE/len(z))]
    return stack(raw, env), stack(dq, de)


def metric(z, data, left, right, rule):
    a, b = z[left], z[right]
    r = scalar_edge(a, b, ETA, rule) - scalar_edge(data[left], data[right], ETA, rule)
    env = .5 * (np.log(abs(z)**2 + ETA**2) - np.log(abs(data)**2 + ETA**2))
    value = .5 * (power(r) / len(r) + ENVELOPE * power(env) / len(z))
    g = ENVELOPE / len(z) * env * z / (abs(z)**2 + ETA**2)
    u, v = edge_pullback(a, b, r / len(r), ETA, rule)
    np.add.at(g, left, u)
    np.add.at(g, right, v)
    return value, g


def frozen_modal(case):
    file = ORIGINAL / "basin" / case / "observation.npz"
    with np.load(file) as a:
        ops = [Medium(g, r, inc.astype(complex), np.eye(2)[labels])
               for g, r, inc, labels in zip(a["G"], a["R"], a["incident"], a["labels"])]
        raw = a["data"].ravel()
        truth = a["truth"]
    recalc = np.concatenate([o.state(truth)[-1].ravel() for o in ops])
    return ops, raw, {
        "file": str(file.relative_to(ROOT)), "sha256": sha256(file),
        "truth": truth.tolist(), "raw_scatter_relative_to_saved_continuum": normalized_error(recalc, raw)}


def linear_readout(ops, mapmat, empty, measured_raw, left, right, scales=None):
    observed = empty + mapmat @ measured_raw
    if scales is None:
        scales = np.full(len(observed), np.median(abs(observed)))
    return Readout(ops, mapmat, empty, observed / scales, left, right, scales)


def slab_probe():
    ops, raw, proof = frozen_modal("slab")
    kx = 2 * np.pi * np.sqrt(1. - np.array([0., .4, .68])**2)
    phases = np.exp(1j * kx * 1.21)
    empty = np.ones((3, 2, 2), complex)
    empty[:, 1, 0], empty[:, 1, 1] = phases, phases.conj()
    outgoing = np.ones_like(empty)
    outgoing[:, 1, :] = phases[:, None]
    flat = np.arange(12).reshape((3, 2, 2))
    left, right = flat[:, 0, :].ravel(), flat[:, 1, :].ravel()
    measured = empty + outgoing * raw.reshape(empty.shape)
    scale = np.broadcast_to(np.median(abs(measured), axis=1, keepdims=True), empty.shape).ravel()
    probe = linear_readout(ops, np.diag(outgoing.ravel()), empty.ravel(), raw, left, right, scale)
    return probe, proof


def cylinder_probe(m):
    ops, raw, proof = frozen_modal("cylinder")
    theta = np.arange(29) * 2 * np.pi / 29
    order = np.arange(15)
    weight = np.sqrt(np.where(order > 0, 2., 1.)) * (1j**order)
    def map_for_source(alpha):
        return np.cos((theta - alpha)[:, None] * order) * weight, (
            np.exp(1j * 2 * np.pi * 1.42 * np.cos(theta - alpha)))
    first, inc1 = map_for_source(0.)
    second, inc2 = map_for_source(2 * np.pi * 7 / 29)
    proof["scatter_parseval_gram_spectral"] = float(np.linalg.norm(
        first.conj().T @ first / len(theta) - np.eye(len(order)), ord=2))
    proof["angles"] = len(theta)
    left, right = np.arange(len(theta)), np.roll(np.arange(len(theta)), -1)
    ordinary = linear_readout(ops, first, inc1, raw, left, right)
    base_raw = np.concatenate([op.state(m)[-1].ravel() for op in ops])
    t1, t2 = inc1 + first @ base_raw, inc2 + second @ base_raw
    index = 5
    coefficient = -t1[index] / t2[index]
    shadow = linear_readout(ops, first + coefficient * second, inc1 + coefficient * inc2,
                            raw, left, right)
    proof["shadow_receiver_zero_based"] = index
    proof["shadow_source_coefficient"] = [coefficient.real, coefficient.imag]
    proof["shadow_physical_empty_modulus"] = float(abs(shadow.incident_ports[index]))
    return ordinary, shadow, proof


def measured_frequency_probes(m, small=False):
    """Use the 32² original disk Green, exact for the specified compact material."""
    raw_file = ROOT / "research/delegated/a2_literature/data/2005_iop_21_6_S09/FoamDielIntTM.exp"
    raw_measurement = np.loadtxt(raw_file, comments="#")
    files = [ORIGINAL / f"gate1/data/online/{FRESNEL_ID}--{band}.npz" for band in (2, 4)]
    arrays = []
    for path in files:
        with np.load(path) as archived:
            arrays.append(dict(archived))
    a0, a1 = arrays
    for key in ("source_ids", "receiver_ids", "tx_geometry", "rx_geometry", "mask"):
        np.testing.assert_array_equal(a0[key], a1[key])
    assert all(float(a["loss"]) == 0. for a in arrays)
    # Matched legal transmitter/receiver IDs. Other channels are excluded from this derivative check.
    tx = np.array([0, 1])
    valid = np.flatnonzero(np.all(a0["mask"][:, tx], axis=1))
    if small:
        ids = a0["receiver_ids"][valid]
        segments = np.split(valid, np.flatnonzero(np.diff(ids) != 1) + 1)
        rx = max(segments, key=len)[:8]
    else:
        rx = valid[np.linspace(0, len(valid) - 1, 13, dtype=int)]
    n_rx = len(rx)
    grid = np.arange(32**2).reshape((32, 32))
    active = (grid[14:17, 14:18] if small else grid[12:20, 12:20]).ravel()
    cy, cx = np.unravel_index(active, grid.shape)
    dy = cy[:, None] - cy[None, :]
    dx = cx[:, None] - cx[None, :]
    basis = np.column_stack((cx <= 15, cx > 15)).astype(float)
    media, backgrounds, data, proof = [], [], [], {}
    differences = []
    for freq, ar in zip((2., 4.), arrays):
        empty = np.full((360, 18), np.nan + 1j * np.nan)
        scatter = empty.copy()
        measured = raw_measurement[np.isclose(raw_measurement[:, 2], freq)]
        i = measured[:, 1].astype(int) - 1
        j = measured[:, 0].astype(int) - 1
        empty[i, j] = measured[:, 5] - 1j * measured[:, 6]
        scatter[i, j] = measured[:, 3] - 1j * measured[:, 4] - empty[i, j]
        official = np.ix_(ar["receiver_ids"][rx], ar["source_ids"][tx])
        backgrounds.append(empty[official])
        selected = ar["Y"][np.ix_(rx, tx)]
        differences.append(float(np.max(abs(scatter[official] - selected))))
        data.append(selected)
        shape = ar["kernel0"].shape
        green = ar["kernel0"][dy % shape[0], dx % shape[1]]
        media.append(Medium(green, ar["S"][np.ix_(rx, active)], ar["B"][np.ix_(active, tx)], basis))
    proof.update(files={str(p.relative_to(ROOT)): sha256(p) for p in [raw_file, *files]},
                 id=FRESNEL_ID, source_ids=a0["source_ids"][tx].tolist(),
                 receiver_ids=a0["receiver_ids"][rx].tolist(), nonzero_cells=len(active),
                 unmodified_kernel=True, frequencies_GHz=[2., 4.],
                 training_scatter_difference= max(differences))
    # The two frequencies always share one nondispersive material. The pair's
    # two transmitters are held at the same frequency-independent complex weights.
    def assembled(coeff):
        source_combination = np.kron(np.eye(n_rx), np.array([[1., coeff]]))
        mapping = np.kron(np.eye(2), source_combination)
        empty = np.concatenate([b[:, 0] + coeff * b[:, 1] for b in backgrounds])
        measured_raw = np.asarray(data).ravel()
        left = np.arange(n_rx)
        return linear_readout(media, mapping, empty, measured_raw, left, left + n_rx)
    ordinary = assembled(0.)
    physical_total = backgrounds[0] + media[0].state(m)[-1]
    # Choose within the derivative fixture, never from the unknown measurement.
    index = n_rx // 2
    coefficient = -physical_total[index, 0] / physical_total[index, 1]
    proof["shadow_receiver_id"] = int(a0["receiver_ids"][rx[index]])
    proof["shadow_at_GHz"] = 2
    proof["shadow_source_coefficient"] = [coefficient.real, coefficient.imag]
    shadow = assembled(coefficient)
    proof["shadow_physical_empty_modulus"] = float(abs(shadow.incident_ports[index]))
    return ordinary, shadow, proof


def check_fixture(model, m):
    states, z = model.state(m)
    rng = np.random.default_rng(3058)
    h = np.array([.79, -.613])
    dz = model.jvp(states, h)
    cot = rng.normal(size=z.size) + 1j * rng.normal(size=z.size)
    dual_forward = np.vdot(cot, dz).real
    dual_reverse = model.vjp(states, cot) @ h
    result = {"minimum_normalized_total": float(np.min(abs(z))), "max_normalized_total": float(np.max(abs(z))),
              "scale_min": float(model.scale.min()), "scale_max": float(model.scale.max()),
              "edge_count": len(model.left), "material_direction": h.tolist(),
              "vie_Jv_vs_VJP_relative": normalized_error(dual_forward, dual_reverse)}
    for rule in ("literal", "smooth_endpoints"):
        fun = lambda val: metric(val, model.data, model.left, model.right, rule)
        loss, g = fun(z)
        g_mat = model.vjp(states, g)
        endpoint_jvp_pair = np.vdot(g, dz).real
        slope = g_mat @ h
        # Construct a full real residual-by-real-material matrix without
        # touching the reverse edge code or the current-state linear solve.
        columns = []
        for basis_vec in np.eye(len(m)):
            fullwave_slope = model.jvp(states, basis_vec)
            residual, column = residual_and_jvp(z, model.data, model.left, model.right,
                                                fullwave_slope, rule)
            columns.append(column)
        jac = np.column_stack(columns)
        independent_material = jac.T @ residual
        explicit_rel = normalized_error(g_mat, independent_material)
        assert explicit_rel < 1e-11
        sol = jac @ h
        curves = []
        for step in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
            plus, minus = model.state(m + step * h)[1], model.state(m - step * h)[1]
            finite = (fun(plus)[0] - fun(minus)[0]) / (2 * step)
            curves.append(dict(step=step, fd=float(finite), relative=normalized_error(slope, finite)))
        audit = dict(loss=loss, gradient=g_mat.tolist(), projected_gradient=float(slope),
                     Jv_vs_VJP_relative=normalized_error(endpoint_jvp_pair, slope),
                     correct_by_explicit_residual_Jacobian=explicit_rel,
                     best_FD_relative=min(row["relative"] for row in curves), differences=curves)
        # Standard tenth-order centered difference of REAL material parameters.
        high = []
        coeff = np.array([5./6, -5./21, 5./84, -5./504, 1./1260])
        for step in (0.01, .005, .0025, .00125, .000625, .0003125):
            dres = np.zeros_like(sol)
            dcost = 0.
            for j, c in enumerate(coeff, start=1):
                plus, minus = model.state(m + j*step*h)[1], model.state(m - j*step*h)[1]
                pr, _ = residual_and_jvp(plus, model.data, model.left, model.right, np.zeros_like(z), rule)
                mr, _ = residual_and_jvp(minus, model.data, model.left, model.right, np.zeros_like(z), rule)
                dres += c*(pr-mr)/step
                dcost += c*(np.dot(pr,pr)-np.dot(mr,mr))/(2*step)
            high.append(dict(h=step, residual_Jv_relative=normalized_error(sol, dres),
                             gradient_direction_relative=normalized_error(slope, residual@dres),
                             direct_cost_FD_relative=normalized_error(slope,dcost)))
        audit["double_tenth_order_all"] = high
        result[rule] = audit
        assert audit["best_FD_relative"] < 3e-6 and audit["Jv_vs_VJP_relative"] < 2e-9
    return result


def high_precision():
    mp.mp.dps = 80
    eta = mp.mpf(".05")
    da, db = mp.mpc(".63", "-.2"), mp.mpc("-.3", ".8")
    cot = mp.mpc("1.1", ".3")
    records = []
    for a, b, name in ((mp.mpc(".24", ".93"), mp.mpc("1.7", "-.28"), "regular"),
                       (mp.mpc("1e-18", "2e-18"), mp.mpc("3.3", "-.8"), "deep"),
                       (mp.mpc(0), mp.mpc("3.3", "-.8"), "one_exact_zero"),
                       (mp.mpc(0), mp.mpc(0), "both_exact_zero")):
        for rule in ("literal", "smooth_endpoints"):
            def value(t):
                x, y = a + t * da, b + t * db
                denominator = abs(x) * abs(y) + eta**2
                if rule != "literal":
                    denominator = mp.sqrt((abs(x)**2 + eta**2) * (abs(y)**2 + eta**2))
                return mp.re(mp.conj(cot) * mp.conj(x) * y / denominator)
            step = mp.mpf("1e-43")
            derivative = (value(step) - value(-step)) / (2 * step)
            ga, gb = edge_pullback(np.array([complex(a)]), np.array([complex(b)]),
                                   np.array([complex(cot)]), float(eta), rule)
            prediction = (ga.conj() * complex(da) + gb.conj() * complex(db)).real.item()
            absolute = float(abs(derivative - prediction))
            records.append(dict(case=name, rule=rule, reference=mp.nstr(derivative, 25),
                                double=prediction, absolute=absolute,
                                relative_to_max_one=float(absolute / max(1., abs(derivative)))))
    assert max(row["relative_to_max_one"] for row in records) < 4e-14
    return records


def mp_fullwave(probe, m):
    """60-digit independent direct VIE re-solves and central differences.

    Matrices and the observation/calibration are the exact binary64 values
    used by the double run; the purpose is arithmetic and derivative verification.
    """
    mp.mp.dps = 60
    def scalar(x):
        if np.iscomplexobj(x):
            return mp.mpc(float(x.real), float(x.imag))
        return mp.mpf(float(x))
    def matrix(array):
        return mp.matrix([[scalar(x) for x in row] for row in np.atleast_2d(array)])
    gblocks = [(matrix(o.green), matrix(o.receiver), matrix(o.incident), matrix(o.basis))
               for o in probe.media]
    p, inc = matrix(probe.mapping), matrix(probe.incident_ports[:,None])
    scales = [scalar(v) for v in probe.scale]
    data = [scalar(v) for v in probe.data]
    eta = scalar(ETA)
    def field(x):
        ports = []
        for green, receiver, field0, basis in gblocks:
            q = mp.diag(basis * x)
            A = mp.eye(green.rows) - q * green
            rhs = q * field0
            current = mp.matrix(rhs.rows, rhs.cols)
            for s in range(rhs.cols):
                current[:,s] = mp.lu_solve(A, rhs[:,s])
            sc = receiver * current
            ports.extend(sc[i,j] for i in range(sc.rows) for j in range(sc.cols))
        total = inc + p * mp.matrix(ports)
        return [v / u for v, u in zip(total, scales)]
    def residual(vals, left, right, rule):
        def edge(a,b):
            denom = (abs(a)*abs(b) + eta**2 if rule == "literal"
                     else mp.sqrt((abs(a)**2 + eta**2)*(abs(b)**2 + eta**2)))
            return mp.conj(a)*b/denom
        q = [(edge(vals[i], vals[j]) - edge(data[i],data[j])) / mp.sqrt(len(left))
             for i,j in zip(left, right)]
        logs = [mp.log((abs(a)**2+eta**2)/(abs(b)**2+eta**2)) / 2
                * mp.sqrt(scalar(ENVELOPE)/len(data)) for a,b in zip(vals,data)]
        return mp.matrix([v.real for v in q]+[v.imag for v in q]+logs)
    direction = np.array([.79,-.613])
    dm = mp.matrix([scalar(v) for v in direction])
    base = mp.matrix([scalar(v) for v in m])
    h = mp.mpf("1e-23")
    f0, fp, fm = (field(base), field(base+h*dm), field(base-h*dm))
    state,z = probe.state(m)
    dz = probe.jvp(state, direction)
    n = len(z)//2
    angular_left = np.r_[np.arange(n-1), np.arange(n, 2*n-1)]
    reports = {}
    for edge_type,left,right in (("angular",angular_left,angular_left+1),
                                 ("frequency",probe.left,probe.right)):
        results = {}
        for rule in ("literal","smooth_endpoints"):
            rp, rm = residual(fp,left,right,rule), residual(fm,left,right,rule)
            dr = (rp-rm)/(2*h)
            cost_d = (mp.fdot(rp,rp)-mp.fdot(rm,rm))/(4*h)
            _, g = metric(z, probe.data, left,right,rule)
            projected = probe.vjp(state,g) @ direction
            _, tangent = residual_and_jvp(z,probe.data,left,right,dz,rule)
            tangent_rel = normalized_error(tangent, np.array([float(v) for v in dr]))
            target_rel = float(abs(cost_d - projected)/max(abs(cost_d),abs(projected),mp.mpf("1e-60")))
            assert max(tangent_rel, target_rel) < 1e-11
            results[rule] = dict(residual_Jv_relative=tangent_rel,
                                 cost_gradient_direction_relative=target_rel,
                                 abs_gradient_error=float(abs(cost_d-projected)),
                                 mp_finite_difference=mp.nstr(cost_d,24))
        reports[edge_type] = results
    return {"central_real_step":str(h), "mp_dps":mp.mp.dps,
            "normalized_min_total_high_precision":float(min(abs(v) for v in f0)), "comparisons":reports}


def invariance_and_alias():
    rng = np.random.default_rng(10)
    u = rng.normal(size=6) + 1j * rng.normal(size=6)
    i, j = np.array([0, 1, 3, 4]), np.array([1, 2, 4, 5])
    weights = np.exp(1j * np.repeat([.6, -1.3], 3))
    row = {}
    for rule in ("literal", "smooth_endpoints"):
        row[rule] = {"per_source_gauge_edge_max": float(np.max(abs(
            scalar_edge(u[i], u[j], ETA, rule) -
            scalar_edge((u*weights)[i], (u*weights)[j], ETA, rule)))),
            "same_total_relative_difference": normalized_error(u, u * weights)}
    freq = np.array([2., 4.])
    delay = np.array([.12, .62])
    field = np.exp(2j * np.pi * np.outer(delay, freq))
    row["delay_example"] = {"frequencies_GHz": freq.tolist(), "delays_ns": delay.tolist(),
        "two_frequency_total_difference": float(np.max(abs(field[1] - field[0]))),
        "edge_difference": float(abs(np.diff(scalar_edge(field[:, 0], field[:, 1], ETA, "smooth_endpoints"))[0])),
        "unmeasured_3GHz_total_difference": float(abs(np.diff(np.exp(2j*np.pi*3*delay))[0]))}
    # A realizable lossless counterexample with two symmetric receiver
    # boundary values and one even illumination. Positive contrasts only.
    theta = 3*np.pi/8
    index = np.array([2., brentq(lambda n:n*np.tan(theta*n)-2.,8./3+1e-6,3.9,
                                xtol=1e-14)])
    flux = index*np.tan(theta*index)
    outgoing = (1+1j*flux)/(1-1j*flux)
    total = 1+outgoing
    empty = 2/(1-1j*np.tan(theta))
    matching_error = []
    for n,closed in zip(index,outgoing):
        f = np.exp(1j*n*theta)
        b = f.conj()
        interface = np.array([[-1,0,b,f],[1j,0,1j*n*b,-1j*n*f],
                              [0,-1,f,b],[0,-1j,1j*n*f,-1j*n*b]])
        full = np.linalg.solve(interface,np.array([1.,1j,1.,-1j]))
        matching_error.append(float(np.max(abs(full[:2]-closed))))
    row["lossless_positive_slab_even_mode"] = {"thickness_in_vacuum_wavelengths":.375,
        "indices":index.tolist(),"contrasts":(index**2-1).tolist(),
        "normalized_admittances":flux.tolist(),"total_ports_real_imag":[[z.real,z.imag] for z in total],
        "empty_total_modulus":float(abs(empty)),
        "two_material_edge_difference":float(abs(np.diff(scalar_edge(total,total,ETA,"smooth_endpoints"))[0])),
        "two_material_log_envelope_difference":float(abs(np.diff(np.log(np.hypot(abs(total),ETA)))[0])),
        "per_receiver_original_scattered_difference":float(abs(outgoing[1]-outgoing[0])),
        "max_direct_four_interface_matching_difference":max(matching_error)}
    return row


def main():
    wall, cpu = perf_counter(), process_time()
    slab, slab_proof = slab_probe()
    material = np.array([3.7, 6.2])
    cylinder, cylinder_null, cylinder_proof = cylinder_probe(material)
    freq, freq_null, freq_proof = measured_frequency_probes(material)
    results = {}
    fixtures = (("slab_two_sides", slab), ("cylinder_angle", cylinder),
                ("cylinder_angle_shadow", cylinder_null), ("fresnel_frequency", freq),
                ("fresnel_frequency_shadow", freq_null))
    for name, model in fixtures:
        results[name] = check_fixture(model, material)
    assert cylinder_proof["scatter_parseval_gram_spectral"] < 1e-13
    assert freq_proof["training_scatter_difference"] < 1e-12
    for name in ("cylinder_angle_shadow", "fresnel_frequency_shadow"):
        assert results[name]["minimum_normalized_total"] < 1e-12
    freq_tiny, freq_tiny_null, tiny_proof = measured_frequency_probes(material, small=True)
    mp_checks = {"input":tiny_proof, "ordinary":mp_fullwave(freq_tiny,material),
                 "deep":mp_fullwave(freq_tiny_null,material)}
    output = {"purpose": "derivative audit; fixture weights/support do not define an inverse arm",
        "eta": ETA, "half_log_envelope_weight": ENVELOPE, "test_contrast": material.tolist(),
        "physics_and_data": {"slab": slab_proof, "cylinder": cylinder_proof, "Fresnel": freq_proof},
        "fullwave": results, "mpmath80_endpoint_only": high_precision(),
        "mpmath60_fullwave":mp_checks, "aliases": invariance_and_alias(),
        "runtime": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "mpmath": mp.__version__, "blas_threads": 1,
            "wall_s_including_inputs": perf_counter()-wall, "cpu_s": process_time()-cpu}}
    dest = HERE / "astra_check_phaseflow.json"
    dest.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({n: [v["minimum_normalized_total"], v["literal"]["best_FD_relative"],
                           v["smooth_endpoints"]["best_FD_relative"]]
                      for n, v in results.items()}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
