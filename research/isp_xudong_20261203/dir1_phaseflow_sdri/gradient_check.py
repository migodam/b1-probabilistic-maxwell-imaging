"""Double-precision Phase-Flow gate. Run once using single-thread CPU BLAS."""
import json
from math import factorial
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from phaseflow_metric import PhaseFlowMetric, RytovMetric, build_edges, consecutive_links, q, q_jvp

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "research/experiment_handbook").is_dir())
sys.path.insert(0, str(ROOT / ".artifacts/operator_fixedpoint_isp_20261202/basin"))
from analytic import collocation, internal_green, slab_reference
from methods import Green

ETA = .05
ENVELOPE = .08
SLOPES = np.array([0., .40, .68, .94, .985, .995, .999])
FREQUENCIES = np.array([1., 1.11])
WAVENUMBERS = 2 * np.pi * FREQUENCIES
LAYERS = np.array([0., .73, 1.21])
DARK_POINT = np.array([7., 9.])
SMOOTH_POINT = np.array([.02, .04])
FD_STEPS = 10. ** (-np.arange(2, 8, dtype=float))
ADJOINT_GATE = 1e-12
FD_GATE = 1e-7
FIXED_FD_STEP = 1e-4
HIGH_ORDERS = (8, 10, 12)
HIGH_FD_STEPS = (5e-3, 2.5e-3, 1.25e-3, 6.25e-4, 3.125e-4, 1.5625e-4)
STRICT_FD_GATE = 1e-11
STRICT_REPLAY_ORDER = 10
STRICT_REPLAY_STEPS = {"smooth_lossless": 3.125e-4, "deep_lossless_node": 5e-3}


def norm(x):
    return float(np.linalg.norm(x))


def error(actual, expected):
    absolute = norm(np.asarray(actual) - expected)
    scale = max(norm(actual), norm(expected), 1e-300)
    return dict(absolute=absolute, relative=absolute / scale, scale=scale)


def fd5(function, h):
    return ((function(-2*h) - function(2*h)) + 8 * (function(h) - function(-h))) / (12*h)


def fd_central(function, h, order):
    radius = order // 2
    m2 = factorial(radius) ** 2
    terms = [((-1)**(k+1) * m2 / (k * factorial(radius-k) * factorial(radius+k)))
             * (function(k*h)-function(-k*h)) for k in range(1, radius+1)]
    return np.sum(terms, axis=0, dtype=np.float64) / h


def slab_operators(size=26):
    x, w, segments = collocation(LAYERS, size, radial=False)
    weight = np.sqrt(w)
    operators = []
    for k in WAVENUMBERS:
        green, receive, incident = [], [], []
        for slope in SLOPES:
            kk = k * np.sqrt(1 - slope ** 2)
            strength = 1j * k**2 / (2 * kk)
            g = internal_green(x, segments, lambda a, b: strength * np.exp(1j * kk * abs(a - b)))
            direction = np.exp(1j * kk * x)
            green.append(g * weight[:, None] / weight)
            receive.append(strength * np.stack((direction, direction.conj())) * weight)
            incident.append(np.stack((direction, direction.conj()), axis=-1) * weight[:, None])
        labels = np.tile(np.repeat(np.arange(2), size), (len(SLOPES), 1))
        operators.append(Green(np.array(green), np.array(receive), np.array(incident),
                               labels, np.array([10., 10.])))
    return operators


def total_geometry():
    # For the first band and the largest transverse sine, locate one upstream
    # node of the coherent incident/reflected field using the independent slab formula.
    reflection = slab_reference(DARK_POINT, WAVENUMBERS[0], SLOPES, LAYERS)[-1, 0, 0]
    first_kx = WAVENUMBERS[0] * np.sqrt(1 - SLOPES[-1]**2)
    x_left = ((np.angle(reflection) + np.pi) % (2*np.pi) - 2*np.pi) / (2*first_kx)
    x_right = LAYERS[-1] + .47
    kx = WAVENUMBERS[:, None] * np.sqrt(1 - SLOPES[None, :]**2)
    reference = np.exp(1j * kx[..., None, None]
                       * np.array([x_left, x_right])[None, None, :, None]
                       * np.array([1., -1.])[None, None, None, :])
    radiation = np.stack((np.exp(-1j * kx * x_left), np.exp(1j * kx * x_right)), axis=-1)
    return x_left, x_right, reference, radiation


def physical_checks():
    ops = slab_operators()
    x_left, x_right, reference, radiating = total_geometry()
    shape = (len(ops), len(SLOPES), 4)
    mask = np.ones(shape, dtype=bool)
    mask[0, 2, 1] = False
    mask[1, 3, 0] = False
    links = consecutive_links(range(len(SLOPES)))

    def from_scatter(scattered):
        return (reference + radiating[..., None] * scattered).reshape(shape)

    def independent(p):
        scattered = np.stack([slab_reference(p, k, SLOPES, LAYERS) for k in WAVENUMBERS])
        return from_scatter(scattered)

    def base(p):
        return from_scatter(np.stack([op.forward(p)[0] for op in ops]))

    def tangent(p):
        applied = [op.forward(p, tangent=True) for op in ops]
        scattered = np.stack([value[0] for value in applied])
        jac = np.stack([value[2] for value in applied]) * radiating[..., None, None]
        return from_scatter(scattered), jac.reshape(*shape, 2)

    rng = np.random.default_rng(20261203)
    rows = []
    directions = np.array([[1., 0.], [0., 1.], [.6, -.8], [-.8, -.6]])
    for name, point, offset in (("smooth_lossless", SMOOTH_POINT, [.01, -.01]),
                                ("deep_lossless_node", DARK_POINT, [.023, -.017])):
        value, jacobian = tangent(point)
        observed = independent(point + offset)
        fullwave = error(value[mask], independent(point)[mask])
        summary = dict(name=name, material=point.tolist(), observed_material=(point + offset).tolist(),
                       min_total=float(abs(value[mask]).min()), median_total=float(np.median(abs(value[mask]))),
                       shadow_witness_amplitudes=abs(value[:, -1, 0]).tolist(),
                       count_below_eta=int(np.count_nonzero(abs(value[mask]) < ETA)),
                       fullwave_vs_continuous=fullwave)
        for family in ("angle", "frequency"):
            edges = build_edges(mask, receiver_links=links if family == "angle" else (),
                                frequency_links=() if family == "angle" else None)
            metric = PhaseFlowMetric(observed, mask, edges, ETA, envelope_weight=ENVELOPE)
            residual = metric.residual(value)
            port_test = (rng.normal(size=shape) + 1j*rng.normal(size=shape)) / np.sqrt(2)
            residual_test = rng.normal(size=len(residual))
            jvp = metric.residual_jvp(value, port_test)
            vjp = metric.residual_vjp(value, residual_test)
            # The normalized duality gap uses a stable bilinear norm scale.
            lhs, rhs = float(np.dot(residual_test, jvp)), float(np.vdot(vjp, port_test).real)
            adjoint_gap = abs(lhs - rhs) / max(norm(residual_test)*norm(jvp),
                                             norm(vjp)*norm(port_test), 1e-300)
            material_test = np.array([.6, -.8])
            material_jvp = metric.residual_jvp(value, jacobian @ material_test)
            material_vjp = np.array([np.vdot(vjp, jacobian[..., d]).real
                                     for d in range(jacobian.shape[-1])])
            material_lhs = float(np.dot(residual_test, material_jvp))
            material_rhs = float(np.dot(material_vjp, material_test))
            material_adjoint_gap = abs(material_lhs - material_rhs) / max(
                norm(residual_test)*norm(material_jvp), norm(material_vjp)*norm(material_test),
                1e-300)
            objective, grad_port = metric.loss_gradient(value)
            chain_grad = np.array([np.vdot(grad_port, jacobian[..., d]).real
                                   for d in range(jacobian.shape[-1])])
            known_jvp = np.stack([metric.residual_jvp(value, jacobian @ d) for d in directions])
            known_grad = directions @ chain_grad
            by_h = []
            for h in FD_STEPS:
                fd_jvp = np.stack([fd5(lambda t: metric.residual(base(point + t*d)), h)
                                   for d in directions])
                fd_grad = np.array([fd5(lambda t: metric.loss_gradient(base(point + t*d))[0], h)
                                    for d in directions])
                by_h.append(dict(step=float(h), material_residual=error(fd_jvp, known_jvp),
                                 objective_gradient=error(fd_grad, known_grad),
                                 objective_directions=fd_grad.tolist()))
            fixed = next(row for row in by_h if np.isclose(row["step"], FIXED_FD_STEP, atol=0))
            high_order = []
            for order in HIGH_ORDERS:
                for h in HIGH_FD_STEPS:
                    fd_jvp = []
                    fd_grad = []
                    for d in directions:
                        def features_and_objective(t):
                            residual_at_t = metric.residual(base(point + t*d))
                            return np.concatenate((residual_at_t, [.5 * residual_at_t @ residual_at_t]))

                        derivative = fd_central(features_and_objective, h, order)
                        fd_jvp.append(derivative[:-1])
                        fd_grad.append(derivative[-1])
                    jvp_error = error(fd_jvp, known_jvp)
                    objective_error = error(fd_grad, known_grad)
                    high_order.append(dict(
                        order=order, step=h, material_residual=jvp_error,
                        objective_gradient=objective_error, objective_directions=fd_grad,
                        both_pass_strict=jvp_error["relative"] < STRICT_FD_GATE
                        and objective_error["relative"] < STRICT_FD_GATE))
            rows.append(dict(summary, family=family, edges=len(edges.all), observed_ports=int(mask.sum()),
                             metric_value=objective, objective_from_residual=float(.5*residual@residual),
                             masked_vjp_max=float(np.max(abs(vjp[~mask]))),
                             duality=dict(lhs=lhs, rhs=rhs, normalized_gap=float(adjoint_gap)),
                             material_duality=dict(lhs=material_lhs, rhs=material_rhs,
                                                   normalized_gap=float(material_adjoint_gap)),
                             material_gradient=chain_grad.tolist(),
                             fixed_fd=fixed, finite_difference_sweep=by_h, high_order_fd=high_order,
                             strict_replay=next(row for row in high_order
                                                if row["order"] == STRICT_REPLAY_ORDER
                                                and row["step"] == STRICT_REPLAY_STEPS[name]),
                             passed=max(adjoint_gap, material_adjoint_gap) <= ADJOINT_GATE
                             and fullwave["relative"] < 2e-8
                             and fixed["objective_gradient"]["relative"] <= FD_GATE
                             and fixed["material_residual"]["relative"] <= FD_GATE))
    return dict(read_left=float(x_left), read_right=x_right,
                source_transverse_sine=SLOPES.tolist(), nondimensional_frequency=FREQUENCIES.tolist(),
                loss_tangent=0., layers=LAYERS.tolist(), assays=rows)


def point_checks():
    """Use a higher-order comparison for the smooth formula and show the original cusp."""
    eta, b, direction = .01, .9 + .4j, .6 - .8j
    old = lambda a: a.conjugate() * b / (abs(a) * abs(b) + eta**2)
    new = lambda a: q(a, b, eta)
    cases = []
    for endpoint in (0j, 1e-12*(1+1j), 1e-6*(1-1j), .03+0j):
        stable_jvp = q_jvp(endpoint, b, direction, 0j, eta)
        checks = [dict(step=h, stable_abs_error=abs(fd5(lambda t: new(endpoint+t*direction), h)
                                                        - stable_jvp))
                  for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)]
        cases.append(dict(a=[endpoint.real, endpoint.imag], stable_jvp=[stable_jvp.real, stable_jvp.imag],
                          finite_differences=checks))
    original_jvp = direction.conjugate() * b / eta**2
    stable_jvp = q_jvp(0j, b, direction, 0j, eta)
    witnesses = []
    for h in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
        # The positive and negative quadratic remainders distinguish C¹ from C².
        report = dict(step=h)
        for name, function, derivative in (("original", old, original_jvp),
                                            ("stable", new, stable_jvp)):
            pos = (function(h*direction) - h*derivative) / h**2
            neg = (function(-h*direction) + h*derivative) / h**2
            report[name] = dict(positive=[pos.real, pos.imag], negative=[neg.real, neg.imag],
                                signed_quadratic_gap=abs(pos-neg),
                                central_first_relative_error=abs(
                                    (function(h*direction) - function(-h*direction))/(2*h) - derivative)
                                / abs(derivative))
        witnesses.append(report)
    return dict(eta=eta, b=[b.real, b.imag], direction=[direction.real, direction.imag],
                original_zero_gain=abs(original_jvp), stable_zero_gain=abs(stable_jvp),
                stable_upper_bound=1/eta, quadratic_remainders=witnesses, near_zero=cases)


def edge_checks():
    """Probe reordered frequency channels and held-out intervening physical ports."""
    mask = np.ones((2, 4, 2), bool)
    mask[0, 1, 0] = False
    ids = np.array([[0, 1, 3, 4], [4, 3, 1, 0]])
    tx = np.array([[10, 11], [11, 10]])
    edges = build_edges(mask, receiver_ids=ids, source_ids=tx,
                        receiver_links=consecutive_links(range(5)))
    frequency_pairs = np.array(np.unravel_index(edges.frequency, mask.shape)).transpose(1, 2, 0)
    angular_pairs = np.array(np.unravel_index(edges.angular, mask.shape)).transpose(1, 2, 0)
    for i, j in frequency_pairs:
        assert ids[i[0], i[1]] == ids[j[0], j[1]]
        assert tx[i[0], i[2]] == tx[j[0], j[2]]
    for i, j in angular_pairs:
        assert i[0] == j[0] and i[2] == j[2]
        assert ids[j[0], j[1]] - ids[i[0], i[1]] == 1
        assert mask[tuple(i)] and mask[tuple(j)]
    assert len(edges.angular) == 7 and len(edges.frequency) == 7
    return dict(angular=edges.angular.tolist(), frequency=edges.frequency.tolist(),
                checked_no_mask_joins=True, checked_no_gap_bridging=True, checked_reordered_identity=True)


def direct_rytov_check():
    # Construct a point away from the branch cut and a pair straddling it.
    mask = np.ones((1, 1, 2), bool)
    reference = np.exp(1j*np.array([[[.2, -.4]]]))
    observed = reference * np.exp(1j*np.array([[[.5, np.pi-.01]]]))
    predicted = reference * np.exp(1j*np.array([[[-.3, -np.pi+.01]]]))
    delta = np.array([[[.07+.03j, .4-.17j]]])
    metric = RytovMetric(observed, mask, reference, ETA, envelope_weight=ENVELOPE)
    value, grad = metric.loss_gradient(predicted)
    fd = fd5(lambda t: metric.loss_gradient(predicted + t*delta)[0], FIXED_FD_STEP)
    return dict(loss=value, angles_residual=metric.residual(predicted)[:2].tolist(),
                gradient_fd=error(fd, np.vdot(grad, delta).real))


def measured_layout_check():
    gate_dir = ROOT / ".artifacts/operator_fixedpoint_isp_20261202/gate1"
    sys.path.insert(0, str(gate_dir))
    from exact import Ports
    from prepare import load

    case = "fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01"
    band_files = [gate_dir / "data/online" / f"{case}--{band}.npz" for band in ("2", "4")]
    bands = [load(path) for path in band_files]
    previous = gate_dir / "fresnel_low_upper_runs" / case / "dbim_tv.npz"
    point = load(previous)["selected_m"]
    ports = [Ports(band) for band in bands]
    mask = np.stack([op.mask for op in ports])
    observed = np.stack([op.Y for op in ports])
    scales = np.stack([[np.median(abs(op.Y[op.mask[:, s], s]))
                        for s in range(op.Y.shape[1])] for op in ports])[:, None, :]
    observed = observed / scales
    rx_ids = np.stack([band["receiver_ids"] for band in bands])
    tx_ids = np.stack([band["source_ids"] for band in bands])
    edges = build_edges(mask, receiver_ids=rx_ids, source_ids=tx_ids,
                        receiver_links=consecutive_links(range(360), periodic=True),
                        source_links=consecutive_links(range(8), periodic=True))
    metric = PhaseFlowMetric(observed, mask, edges, ETA, envelope_weight=ENVELOPE)
    rng = np.random.default_rng(20261204)
    direction = np.where(point > .05, rng.standard_normal(point.shape), 0.)
    direction /= norm(direction)
    value, tangent, residual = [], [], []
    for op in ports:
        j, e, receive, state_residual = op.forward(point, tangent=True)
        value.append(op.receive(j))
        tangent.append(np.where(op.mask, receive @ (op.z * e * direction[:, None]), 0))
        residual.append(state_residual)
    value = np.stack(value) / scales
    tangent = np.stack(tangent) / scales
    expected = metric.residual_jvp(value, tangent)
    expected_obj = np.vdot(metric.loss_gradient(value)[1], tangent).real

    def evaluate(t, objective):
        predicted = np.stack([op.receive(op.forward(point+t*direction)[0]) for op in ports]) / scales
        if objective:
            return metric.loss_gradient(predicted)[0]
        return metric.residual(predicted)

    numerical = fd5(lambda t: evaluate(t, False), FIXED_FD_STEP)
    numerical_obj = fd5(lambda t: evaluate(t, True), FIXED_FD_STEP)
    return dict(case=case, training_port_counts=mask.sum(axis=(1, 2)).tolist(),
                frozen_files=[str(path.relative_to(ROOT)) for path in [*band_files, previous]],
                angular_edges=len(edges.angular), frequency_edges=len(edges.frequency),
                inverse_state_residual=residual, scale_range=[float(scales.min()), float(scales.max())],
                material_residual=error(numerical, expected),
                objective_gradient=error(numerical_obj, expected_obj))


def main():
    wall, cpu = perf_counter(), process_time()
    with threadpool_limits(limits=1, user_api="blas"):
        result = dict(machine=platform.platform(), python=platform.python_version(),
                      numpy=np.__version__, blas=threadpool_info(),
                      fixed_eta_for_slab=ETA, envelope_weight=ENVELOPE, seed=20261203,
                      adjoint_gate=ADJOINT_GATE, fd_gate=FD_GATE, fixed_fd_step=FIXED_FD_STEP,
                      strict_fd_gate=STRICT_FD_GATE, high_fd_steps=HIGH_FD_STEPS,
                      high_fd_orders=HIGH_ORDERS,
                      slab=physical_checks(), point=point_checks(), legal_edges=edge_checks(),
                      direct_rytov=direct_rytov_check(), archived_measured_layout=measured_layout_check())
    result["elapsed_wall_s"] = perf_counter() - wall
    result["elapsed_cpu_s"] = process_time() - cpu
    path = HERE / "gradient_check_results.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for row in result["slab"]["assays"]:
        print(row["name"], row["family"], "min total", row["min_total"], "adjoint",
              row["duality"]["normalized_gap"], "fixed FD Jv and objective",
              row["fixed_fd"]["material_residual"]["relative"],
              row["fixed_fd"]["objective_gradient"]["relative"], "passed", row["passed"])
    if not all(row["passed"] and row["strict_replay"]["both_pass_strict"]
               for row in result["slab"]["assays"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
