"""Audit forward equations, tangent maps, and shared TE/RT0 normal traces."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import hankel1

from coarse import Coarse, _relative


def geometry():
    theta = 2 * np.pi * np.arange(18) / 18
    angles = 2 * np.pi * np.arange(36) / 36
    rx_xy = 2.3 * np.stack((np.cos(angles), np.sin(angles)), axis=1)
    rx_pol = np.stack((-np.sin(angles), np.cos(angles)), axis=1)
    return theta, rx_xy, rx_pol


def audit_case(pol, n, method):
    theta, rx_xy, rx_pol = geometry()
    tx = np.arange(18) % 3 != 2
    rx = np.arange(36) % 3 != 2
    rng = np.random.default_rng(389 + n)
    start, cpu_start = perf_counter(), process_time()
    model = Coarse(pol, n, 2, 2 * np.pi, theta[tx], rx_xy[rx], rx_pol[rx], method)
    setup = perf_counter() - start
    setup_cpu = process_time() - cpu_start
    m = rng.uniform(.2, 2.5, n * n)
    start, cpu_start = perf_counter(), process_time()
    sol = model.forward(m, jac=True)
    data = {"polarization": pol, "method": method, "n": n,
            "n_tx": model.nt, "n_rx": model.nr,
            "operator_setup_wall_s": setup, "operator_setup_cpu_s": setup_cpu,
            "forward_with_jacobian_wall_s": perf_counter() - start,
            "forward_with_jacobian_cpu_s": process_time() - cpu_start}
    assert sol.y.shape == (24, 12) and sol.jac.shape == (24, 12, n**2)
    assert sol.u.shape == sol.p.shape == (model.pstate, 12)
    dm = rng.normal(size=n * n)
    dm /= np.linalg.norm(dm)
    step = 1e-4
    fd = (model.forward(m + step * dm).y - model.forward(m - step * dm).y) / (2 * step)
    p, f = (rng.normal(size=sol.p.shape) + 1j * rng.normal(size=sol.p.shape) for _ in range(2))
    dot = np.vdot(f, model.green(p))
    adjoint_dot = np.vdot(model.green(f, adjoint=True), p)
    air = model.forward(np.zeros(n * n), jac=True)
    data.update(
        solve_residual=sol.residual,
        state_defect=_relative(sol.u - model.B - model.green(sol.p), model.B),
        constitutive_defect=_relative(sol.p - model.law(m)[:, None] * sol.u, sol.p),
        material_jacobian_fd_relative=_relative(sol.jac @ dm - fd, fd),
        green_adjoint_relative=float(abs(dot - adjoint_dot) / abs(dot)),
        air_scattered_port_max=float(np.max(abs(air.y))),
        air_state_defect=_relative(air.u - model.B, model.B),
    )
    full = Coarse(pol, n, 2, 2 * np.pi, theta, rx_xy, rx_pol, method)
    full_y = full.forward(m).y
    data["full_port_subset_relative"] = _relative(full_y[rx][:, tx] - sol.y, sol.y)
    if method == "rt0":
        data.update(audit_charge(model))
        assert data["rt0_internal_normal_jump_max"] < 1e-14
        assert data["rt0_cell_net_flux_relative"] < 1e-14
        assert data["rt0_interface_e_jump_relative"] > .5
        assert data["rt0_aligned_sample_normal_jump_relative"] < 1e-10
    assert data["solve_residual"] < 1e-11
    assert data["state_defect"] < 1e-11
    assert data["constitutive_defect"] < 1e-11
    assert data["material_jacobian_fd_relative"] < 2e-7
    assert data["green_adjoint_relative"] < 1e-11
    assert data["full_port_subset_relative"] < 1e-11
    assert data["air_scattered_port_max"] == data["air_state_defect"] == 0
    return data


def audit_charge(model):
    n, h = model.n, model.h
    m = np.broadcast_to(4 * (model.axis >= 0)[None, :], (n, n)).copy()
    sol = model.forward(m)
    d = sol.u.reshape(n, n, 4, -1)
    dx = d[:, :-1, 1] - d[:, 1:, 0]
    dy = d[:-1, :, 3] - d[1:, :, 2]
    div_d = (d[:, :, 1] - d[:, :, 0] + d[:, :, 3] - d[:, :, 2]) * h
    e = d / (1 + m[..., None, None])
    mid = n // 2
    e_interface = e[:, mid - 1, 1] - e[:, mid, 0]
    points = np.column_stack((np.zeros(n), model.axis))
    _, d_left = model.sample(m, sol, points - [1e-13, 0])
    _, d_right = model.sample(m, sol, points)
    return {
        "rt0_internal_normal_jump_max": float(max(np.max(abs(dx)), np.max(abs(dy)))),
        "rt0_cell_net_flux_relative": _relative(div_d, h * d),
        "rt0_interface_e_jump_relative": _relative(e_interface, d[:, mid, 0]),
        "rt0_aligned_sample_normal_jump_relative": _relative(d_left[:, 0] - d_right[:, 0],
                                                            d_right[:, 0]),
    }


def audit_separated_face():
    """Compare weak-curl face response to direct dyadic integration, at separation."""
    n, k = 8, 2 * np.pi
    theta, rx_xy, rx_pol = geometry()
    rt0 = Coarse("TE", n, 2, k, theta[:1], rx_xy[:1], rx_pol[:1], "rt0")
    h = rt0.h
    coeff = np.array([1 + .2j, .7, -.3j, .35 + .5j])
    p = np.zeros(rt0.pstate, dtype=np.complex128)
    p[:4] = coeff
    face_y, face_x = n // 2, n - 1
    face = (face_y * n + face_x) * 4 + 1
    stokes = rt0.green(p)[face]
    nodes, weights = np.polynomial.legendre.leggauss(16)
    t, w = (nodes + 1) / 2, weights / 2
    source_x, source_y, observation_y = np.meshgrid(t, t, t, indexing="ij")
    dx = h * (face_x + 1 - source_x)
    dy = h * (face_y + observation_y - source_y)
    radius = np.hypot(dx, dy)
    g = .25j * hankel1(0, k * radius)
    gp = -.25j * k * hankel1(1, k * radius)
    gxx = k**2 * g + gp / radius - (k**2 * g + 2 * gp / radius) * (dx / radius)**2
    gxy = -(k**2 * g + 2 * gp / radius) * dx * dy / radius**2
    px = coeff[0] * (1 - source_x) + coeff[1] * source_x
    py = coeff[2] * (1 - source_y) + coeff[3] * source_y
    direct = h**2 * np.einsum("i,j,k,ijk->", w, w, w, gxx * px + gxy * py)
    error = abs(stokes - direct) / abs(direct)
    assert error < 5e-12
    return float(error)


def audit_touching_curl():
    """Check singular cell-corner K entries against volume Duffy quadrature."""
    n, k = 8, 2 * np.pi
    theta, rx_xy, rx_pol = geometry()
    rt0 = Coarse("TE", n, 2, k, theta[:1], rx_xy[:1], rx_pol[:1], "rt0")
    h = rt0.h
    coeff = np.array([1 + .2j, .7, -.3j, .35 + .5j])
    nodes, weights = np.polynomial.legendre.leggauss(48)
    t, w = (nodes + 1) / 2, weights / 2
    u, v = np.meshgrid(t, t, indexing="ij")
    mass = h**2 * u * w[:, None] * w[None, :]
    errors = []
    for cx, cy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        direct = 0j
        for sx, sy in ((u, u * v), (u * v, u)):
            x = cx + (1 - 2 * cx) * sx
            y = cy + (1 - 2 * cy) * sy
            dx, dy = h * (cx - x), h * (cy - y)
            radius = np.hypot(dx, dy)
            radial = -.25j * k * hankel1(1, k * radius) / radius
            px = coeff[0] * (1 - x) + coeff[1] * x
            py = coeff[2] * (1 - y) + coeff[3] * y
            direct += np.sum(mass * radial * (dx * py - dy * px))
        weak = rt0.K[cy * (n + 1) + cx, :4] @ coeff
        errors.append(abs(direct - weak) / abs(direct))
    error = max(errors)
    assert error < 5e-10
    return float(error)


def audit_pulse_quadrature():
    theta, rx_xy, rx_pol = geometry()
    results = {}
    for rule in ("square", "disk"):
        args = (8, 2, 2 * np.pi, theta[:1], rx_xy[:1], rx_pol[:1])
        tm = Coarse("TM", *args, quadrature=rule)
        te = Coarse("TE", *args, quadrature=rule)
        defect = abs(tm.self_term - (1 + 2 * te.self_term))
        assert defect < 1e-14
        results[rule] = float(defect)
    args = (8, 2, 2 * np.pi, theta[:1], rx_xy, rx_pol)
    pulse = Coarse("TE", *args)
    rt0 = Coarse("TE", *args, method="rt0")
    summed = rt0.S.reshape(36, -1, 2, 2).sum(axis=-1).reshape(36, -1)
    defect = _relative(summed - pulse.S, pulse.S)
    assert defect < 1e-14
    return results, defect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    trace_defect, constant_defect = audit_pulse_quadrature()
    results = {
        "cases": [audit_case(pol, n, method) for n in (24, 32)
                  for pol, method in (("TM", "pulse"), ("TE", "pulse"), ("TE", "rt0"))],
        "plane_wave_and_receivers": "18 and 36 full ring, 12 and 24 training, radius 2.3",
        "pulse_dyadic_self_trace_defect": trace_defect,
        "rt0_receivers_constant_density_vs_square_pulse_relative": constant_defect,
        "rt0_stokes_vs_direct_separated_face_relative": audit_separated_face(),
        "rt0_corner_weak_curl_vs_volume_duffy_relative_max": audit_touching_curl(),
    }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"Verified {len(results['cases'])} operator configurations in {args.output}.")


if __name__ == "__main__":
    main()
