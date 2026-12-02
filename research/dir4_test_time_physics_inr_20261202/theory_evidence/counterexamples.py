"""Three independent float64 examples for the Physics-INR theory. No benchmark inputs."""
import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from scipy.special import expit, logit


def norm(value):
    return float(np.linalg.norm(value))


def relative(first, second):
    return norm(first - second) / norm(second)


def find_project(given):
    if given is not None:
        return given.resolve()
    for parent in (Path.cwd(), *Path(__file__).resolve().parents):
        if (parent / "research/base_polarization_20261202/analytic_audit.py").is_file():
            return parent
    raise FileNotFoundError("Use --repo-root with the Inv_SLAM project root")


def disk_charts(disk_ports, output):
    theta = np.arange(8) * (2 * np.pi / 8)
    phi = np.linspace(-np.pi / 2, np.pi / 2, 17)
    rx = 2.5 * np.stack((np.cos(phi), np.sin(phi)), axis=1)
    radius, eps_true, k = .45, 6.4, 2 * np.pi

    def ports(eps, order=24):
        return disk_ports("TM", k, rx, theta, radius, eps, max_order=order)

    observed = ports(eps_true)

    def loss(eps):
        return .5 * relative(ports(eps), observed) ** 2

    mesh = np.linspace(1., 8., 701)
    losses = np.array([loss(e) for e in mesh])
    marks = []
    for sign, label in [(1., "minimum"), (-1., "maximum")]:
        for i in find_peaks(-sign * losses)[0]:
            lo, hi = mesh[[i - 1, i + 1]]
            opt = minimize_scalar(lambda e: sign * loss(e), bounds=(lo, hi),
                                  method="bounded", options={"xatol": 1e-13})
            zlo, zhi = logit((np.array([lo, hi]) - 1) / 7)
            inner = minimize_scalar(lambda z: sign * loss(1 + 7 * expit(z)),
                                    bounds=(zlo, zhi), method="bounded",
                                    options={"xatol": 1e-13})
            e = float(opt.x)
            z_as_e = 1 + 7 * float(expit(inner.x))
            h = 1e-4
            marks.append(dict(kind=label, epsilon=e, sigmoid_as_epsilon=z_as_e,
                              rel_ports=float(np.sqrt(2 * loss(e))),
                              curvature=(loss(e + h) - 2 * loss(e) + loss(e - h)) / h**2))
    marks.sort(key=lambda m: m["epsilon"])
    probe = np.array([1.25, 2., 3.5, 4.8, 6.2, 6.75, 7.5])
    h = 1e-5
    z = logit((probe - 1) / 7)
    de_dz = 7 * expit(z) * expit(-z)
    g_e = np.array([(loss(e + h) - loss(e - h)) / (2 * h) for e in probe])
    g_z = np.array([(loss(1 + 7 * expit(v + h)) - loss(1 + 7 * expit(v - h))) /
                    (2 * h) for v in z])
    np.savez_compressed(output / "cylinder_objective.npz", eps=mesh, loss=losses,
                        theta=theta, receiver_xy=rx, observed=observed,
                        probe=probe, gradient_epsilon=g_e, gradient_sigmoid=g_z)
    return dict(wavelength=1., radius=radius, true_epsilon=eps_true, antennas=[8, 17],
                receiver_aperture_deg=180, receiver_radius=2.5, order=24, scan_step=.01,
                extra_orders_port_rel=relative(ports(eps_true, 30), observed),
                sampled_stationary_points=marks,
                max_chart_disagreement=max(abs(m["epsilon"] - m["sigmoid_as_epsilon"])
                                           for m in marks),
                derivative_chain_rel=relative(g_z, g_e * de_dz))


def disk_subcell(disk_ports, output):
    h, chi, k = 2 / 32, 4., 2 * np.pi
    radius = .2 * h
    theta = np.arange(8) * (2 * np.pi / 8)
    angles = np.arange(32) * (2 * np.pi / 32)
    rx = 2.5 * np.stack((np.cos(angles), np.sin(angles)), axis=1)
    rows, arrays = [], {"receiver_xy": rx, "theta": theta}
    for label, shift in [("near", .05 * h), ("far", .22 * h)]:
        def ports(s, order=18):
            return disk_ports("TM", k, rx, theta, radius, 1 + chi,
                              center=(s, 0), max_order=order)
        first, second = ports(-shift), ports(shift)
        # Both truth objects are fully contained in the same coarse cell.
        delta = 2 * shift
        v = min(1., delta / (2 * radius))
        common = 2 / np.pi * (np.arccos(v) - v * np.sqrt(1 - v**2))
        material_rel = float(np.sqrt(2 * (1 - common)))
        midpoint = (first + second) / 2
        fractions = {}
        for q in [1, 2, 4, 8, 16, 32, 64, 128]:
            axis = ((np.arange(q) + .5) / q - .5) * h
            xx, yy = np.meshgrid(axis, axis)
            fractions[q] = [float(np.mean((xx - s)**2 + yy**2 <= radius**2))
                            for s in [-shift, shift]]
        arrays[f"{label}_minus"] = first
        arrays[f"{label}_plus"] = second
        rows.append(dict(label=label, signed_center_offset_in_cells=shift / h,
                         separation_in_cells=delta / h, exact_cell_fraction=np.pi*(radius/h)**2,
                         exact_coarse_contrast=np.pi*(radius/h)**2*chi,
                         same_pixel_model_port_difference=0., material_rel=material_rel,
                         min_worst_material_rel=material_rel / 2,
                         signal_norm=norm(first), port_distance=norm(first-second),
                         port_distance_over_first=relative(second, first),
                         midpoint_budget_first=relative(midpoint, first),
                         midpoint_budget_second=relative(midpoint, second),
                         meets_two_five_percent_balls=max(relative(midpoint, first),
                                                          relative(midpoint, second)) <= .05,
                         orders_18_vs_24=relative(ports(-shift, 24), first),
                         quadrature_fractions=fractions))
    np.savez_compressed(output / "subcell_ports.npz", **arrays)
    return dict(wavelength=1., coarse_cell_width=h, disk_radius=radius, disk_epsilon=1+chi,
                scattered_port_elements=len(rx) * len(theta), receiver_radius=2.5,
                relative_adversarial_noise_radius=.05, pairs=rows)


def tangent_audit(Coarse, disk_ports, output):
    rng = np.random.default_rng(4217)
    n, width, cap = 24, 80, 7.
    grid = (np.arange(n) + .5) / n
    x, y = np.meshgrid(grid, grid)
    xy = np.stack((x.ravel(), y.ravel()), axis=1)
    modes = np.array([(i, j) for i in range(3) for j in range(-2, 3)
                      if i > 0 or (i == 0 and j > 0)])
    phase = 2 * np.pi * xy @ modes.T
    X = np.hstack((np.cos(phase), np.sin(phase)))
    d = X.shape[1]
    theta = np.r_[rng.normal(size=(d, width)).ravel(), rng.normal(size=width)*.25,
                  rng.normal(size=width), -1.]
    inv_d, inv_width = 1 / np.sqrt(d), 1 / np.sqrt(width)

    def chart(z, jac=False):
        weights = z[:d*width].reshape(d, width)
        bias = z[d*width:(d+1)*width]
        outer = z[(d+1)*width:-1]
        hidden = np.tanh(X @ weights * inv_d + bias)
        prob = expit(z[-1] + hidden @ outer * inv_width)
        material = cap * prob
        if not jac:
            return material
        out_slope = (cap * prob * (1 - prob))[:, None]
        hidden_grad = (1 - hidden**2) * outer[None, :] * inv_width
        weights_grad = np.einsum("nd,nw->ndw", X * inv_d, hidden_grad).reshape(len(xy), -1)
        tangent = out_slope * np.hstack((weights_grad, hidden_grad, hidden*inv_width,
                                          np.ones((len(xy), 1))))
        return material, tangent

    tx = np.arange(8) * (2 * np.pi / 8)
    phi = np.linspace(-np.pi / 2, np.pi / 2, 17)
    rx = 2.5 * np.stack((np.cos(phi), np.sin(phi)), axis=1)
    wave = Coarse("TM", n, 2., 2 * np.pi, tx, rx, None, quadrature="square")
    target = disk_ports("TM", 2*np.pi, rx, tx, .26, 3.4,
                        center=(-.1, .08), max_order=24)
    m, B = chart(theta, True)
    wave_state = wave.forward(m, jac=True)
    J = wave_state.jac.reshape(-1, n*n)
    residual = (wave_state.y - target).ravel()
    grad_m = (J.conj().T @ residual).real / norm(target)**2
    grad_theta = B.T @ grad_m
    direction = -grad_theta / norm(grad_theta)
    pred_step = B @ direction
    kernel = B @ B.T
    parameter_replay = -(kernel @ grad_m) / norm(grad_theta)

    def objective(z):
        return .5 * relative(wave.forward(chart(z)).y, target)**2

    h = 1e-5
    numerical = (objective(theta + h * direction) - objective(theta - h * direction)) / (2*h)
    analytic = float(grad_theta @ direction)
    linearization = []
    for size in [.025, .05, .1, .2, .4]:
        new_m, new_B = chart(theta + size * direction, True)
        linearization.append(dict(step=size, finite_step_vs_tangent=relative(new_m - m, size*pred_step),
                                  relative_change_K=relative(new_B @ new_B.T, kernel)))
    # Parseval energies after removing DC; the Fourier features themselves use |k|_inf <= 2.
    freq = np.rint(np.fft.fftfreq(n)*n)
    kx, ky = np.meshgrid(freq, freq)
    mask = (abs(kx) > 2) | (abs(ky) > 2)
    nonzero = (kx != 0) | (ky != 0)
    def off_band(z):
        power = np.abs(np.fft.fft2(z.reshape(n, n, -1), axes=(0,1)))**2
        return float(power[mask].sum()/power[nonzero].sum())
    applied = np.stack((m, pred_step, grad_m))
    np.savez_compressed(output/"tangent_fields.npz", fields=applied, modes=modes,
                        init_theta=theta, direction=direction, target=target,
                        predicted=wave_state.y, public_xy=xy)
    return dict(grid=n, width=width, trainable=theta.size, example_seed=4217,
                input_feature_modes=modes.tolist(), wavelength=1., side=2., material_upper=cap,
                data="Constructed off-center analytic cylinder; coordinate tangent diagnostic only",
                target_radius=.26,target_center=[-.1,.08],target_epsilon=3.4,
                array="8 incident plane waves, 17 receivers on a 180-degree arc at radius 2.5",
                state_residual=float(wave_state.residual), port_residual=relative(wave_state.y,target),
                original_loss_directional_derivative=float(analytic),
                central_derivative=float(numerical), central_rel=abs(numerical-analytic)/abs(analytic),
                explicit_K_first_step_rel=relative(pred_step,parameter_replay),
                off_input_band_energy_fraction_material=off_band(m),
                off_input_band_energy_fraction_tangent_columns=off_band(B),
                off_input_band_energy_fraction_first_material_update=off_band(pred_step),
                finite_steps=linearization)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    project = find_project(args.repo_root)
    sys.path.insert(0, str(project / "research/base_polarization_20261202"))
    from analytic_audit import disk_ports
    from coarse import Coarse
    wall, cpu = perf_counter(), process_time()
    results = {"scope": "constructed mathematical counterexamples, no benchmark label use",
               "device": platform.machine(), "python": platform.python_version(),
               "float_dtype": "float64/complex128"}
    for name, fn, params in [("one_coordinate", disk_charts, [disk_ports]),
                             ("two_subcell_disks", disk_subcell, [disk_ports]),
                             ("coordinate_tangent", tangent_audit, [Coarse,disk_ports])]:
        start = perf_counter()
        results[name] = fn(*params, args.out)
        results[name]["wall_seconds"] = perf_counter()-start
    results["total_wall_seconds"] = perf_counter()-wall
    results["total_cpu_seconds"] = process_time()-cpu
    (args.out/"theory_checks.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps({k:round(results[k]["wall_seconds"],3) for k in
                      ("one_coordinate","two_subcell_disks","coordinate_tangent")}, indent=2))


if __name__ == "__main__":
    main()
