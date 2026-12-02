"""Construct the frozen Austria and independently generated strong TM observations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

from common_dir5 import HERE, WORKSPACE, limit_threads, relerr, save_npz, write_csv, write_json

limit_threads()

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.special import hankel1, j1

sys.path.insert(0, str(WORKSPACE / "research/mimo_invfree_cie_20261201"))
from fine_forward import pair_kernel, points, radial_green, square_point_green
sys.path.pop(0)

AUSTRIA = (
    "austria_eps3p5_400MHz_limited180", "austria_eps4_400MHz",
    "austria_eps4_400MHz_sparse8tx", "austria_eps5p5_400MHz",
    "austria_eps7_400MHz", "austria_eps3p5_600MHz",
)
FAMILIES = ("eccentric_core", "graded_islands", "notched_bridge", "interrupted_shell")
SEED = 202612020501
WAVENUMBER = 2 * np.pi
WIDTH = 4.8
FINE = 88
COARSE = 32
NOISE = 0.10
TWO_A, TWO_C = 0.85, 2.2


def circle_points(radius, angles):
    return radius * np.column_stack((np.cos(angles), np.sin(angles)))


def plane(points_xy, angles, k, h=0.0, sign=-1):
    directions = circle_points(1.0, angles)
    factor = np.prod(np.sinc(k * h * directions / (2 * np.pi)), axis=1)
    return np.exp(sign * 1j * k * (points_xy @ directions.T)) * factor


def disk_operators(n, width, k, receiver):
    grid = points(n, width)
    h = width / n
    ka = k * h / np.sqrt(np.pi)
    factor = 0.5j * np.pi * ka * j1(ka)
    ports = factor * hankel1(0, k * np.linalg.norm(receiver[:, None] - grid, axis=2))
    lags = np.arange(1 - n, n)
    y, x = np.meshgrid(lags, lags, indexing="ij")
    distance = h * np.hypot(x, y)
    distance[n - 1, n - 1] = h
    kernel = factor * hankel1(0, k * distance)
    kernel[n - 1, n - 1] = 0.5j * np.pi * ka * hankel1(1, ka) - 1
    return grid, ports, kernel


def noise_direction(rng, shape):
    draw = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return draw / np.linalg.norm(draw)


def material_parameters(index):
    rng = np.random.default_rng(SEED + index)
    return dict(family=FAMILIES[index // 4], index=index, rotation=rng.uniform(-np.pi, np.pi),
                shift=rng.uniform(-0.25, 0.25, 2), diameter=rng.uniform(2.18, 3.80),
                strength=rng.uniform(3.2, 6.7), a=rng.uniform(0.76, 1.24, 8))


def ellipse(x, y, cx, cy, a, b):
    return ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2


def unit_material(p, q):
    x, y = q.T
    a = p["a"]
    profile = 0.86 + 0.14 * np.cos(2.8 * x - 1.9 * y + a[7])
    if p["family"] == "eccentric_core":
        host = ellipse(x, y, 0, 0, .82 * a[0], .53 * a[1]) < 1
        core = ellipse(x, y, .28 * a[2], -.07 * a[3], .30 * a[4], .32) < 1
        cut = ellipse(x, y, -.53, .26, .22, .19 * a[5]) < 1
        return host * ~cut * profile * np.where(core, 1.0, .46 + .12 * a[6])
    if p["family"] == "graded_islands":
        d1 = ellipse(x, y, -.55 * a[0], -.13, .30, .29 * a[1])
        d2 = ellipse(x, y, .40 * a[2], .23, .35 * a[3], .25)
        d3 = ellipse(x, y, .11, -.40 * a[4], .20, .24 * a[5])
        weights = (.80 * (d1 < 1) * (1 - .24 * np.minimum(d1, 1)),
                   1.00 * (d2 < 1) * (1 - .21 * np.minimum(d2, 1)),
                   .68 * (d3 < 1) * (1 - .13 * np.minimum(d3, 1)))
        return np.maximum.reduce(weights) * profile
    if p["family"] == "notched_bridge":
        left = ellipse(x, y, -.44 * a[0], -.12, .34 * a[1], .36) < 1
        right = ellipse(x, y, .46 * a[2], .08, .32, .39 * a[3]) < 1
        bridge = (abs(x) < .58) & (abs(y - .18 * np.sin(4 * x) - .03) < .11 * a[4])
        notch = ellipse(x, y, -.48, .17, .20 * a[5], .24) < 1
        return (left | right | bridge) * ~notch * profile * np.where(right, 1.0, .72)
    radius = np.sqrt(ellipse(x, y, 0, 0, .84 * a[0], .67 * a[1]))
    angle = np.arctan2(y, x)
    shell = (radius < 1) & (radius > .58 + .09 * np.cos(3 * angle + a[3]))
    gap = np.cos(angle - .41 * a[2]) > .90
    inclusion = ellipse(x, y, -.13, .18 * a[4], .27 * a[5], .23) < 1
    return np.maximum(.81 * (shell & ~gap), inclusion) * profile


def diameter(coords):
    return float(pdist(coords[ConvexHull(coords).vertices]).max())


def material_map(p):
    axis = np.linspace(-1.35, 1.35, 401)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    q = np.column_stack((x.ravel(), y.ravel()))
    scale = p["diameter"] / diameter(q[unit_material(p, q) > 0])
    theta = p["rotation"]
    rotate = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    def contrast(coords):
        return p["strength"] * unit_material(p, (coords - p["shift"]) @ rotate / scale)

    return contrast


def subcell_mean(fn, centers, h, count):
    axis = (np.arange(count) + .5) / count - .5
    y, x = np.meshgrid(axis, axis, indexing="ij")
    offsets = h * np.column_stack((x.ravel(), y.ravel()))
    tiled = centers[:, None, :] + offsets
    return fn(tiled.reshape(-1, 2)).reshape(len(centers), -1).mean(axis=1)


def reference_powers(clean, incoming, rng, fraction, signal_norm):
    """Fixed incident-phase receive LO; independent read noise per shot, equal total dwell."""
    axis = incoming / abs(incoming)
    r = np.stack((axis, 1j * axis))
    no_reference = abs(clean + np.sqrt(3) * fraction * signal_norm * noise_direction(rng, clean.shape)) ** 2
    switched = np.stack([abs(clean + ref + np.sqrt(3) * fraction * signal_norm
                             * noise_direction(rng, clean.shape)) ** 2 for ref in r])
    polarizations = tuple(axis * (sign * TWO_A + 1j * TWO_C) for sign in (1, -1))
    pair = np.stack([abs(clean + ref + np.sqrt(2) * fraction * signal_norm
                         * noise_direction(rng, clean.shape)) ** 2 for ref in polarizations])
    return no_reference, switched, r, pair, axis


def pack_views(out, case, group, k, n, width, incident, ports, kernel, e_rx, clean, observed,
               tx_fit, rx_fit, material, meta, rng):
    """Arrays in angle order internally; measurement arrays in Tx,Rx order on disk."""
    tx_hold = ~tx_fit
    rx_hold = ~rx_fit
    fit = np.ix_(rx_fit, tx_fit)
    training = dict(f0_k=k, f0_n=n, f0_side=width, f0_incident=incident[:, tx_fit],
                    f0_G_sensor=ports[rx_fit], f0_kernel=kernel,
                    f0_train=np.ones_like(clean[fit].T, dtype=bool))
    signal_norm = np.linalg.norm(clean)
    ref_metrics = []
    for mode in ("total", "scattered"):
        offset = e_rx if mode == "total" else np.zeros_like(e_rx)
        z, z_clean = observed + offset, clean + offset
        inputs = dict(training, f0_offset=offset[fit].T, f0_power=abs(z[fit].T) ** 2)
        save_npz(out / "public_synth" / mode / f"{case}.npz", **inputs)
        if mode == "total":
            save_npz(out / "public_synth/coherent" / f"{case}.npz", **inputs, f0_coherent=z[fit].T)
        no_ref, sw, ref, pair, axis = reference_powers(z_clean, e_rx, rng, NOISE, signal_norm)
        ref_inputs = dict(f0_ref_base_power=no_ref[fit].T,
                          f0_ref_power=np.stack([p[fit].T for p in sw]),
                          f0_ref_field=np.stack([p[fit].T for p in ref]))
        save_npz(out / "public_synth" / f"reference_{mode}" / f"{case}.npz", **inputs, **ref_inputs)
        ref_two = dict(f0_ref_two_power=np.stack([p[fit].T for p in pair]),
                       f0_ref_two_axis=axis[fit].T, f0_ref_two_a=TWO_A, f0_ref_two_c=TWO_C)
        save_npz(out / "public_synth" / f"reference2_{mode}" / f"{case}.npz", **inputs, **ref_two)
        estimate = ((sw[0] - no_ref - 1) + 1j * (sw[1] - no_ref - 1)) * axis / 2
        x = (pair[0] - pair[1]) / (4 * TWO_A)
        radicand = pair.mean(axis=0) - TWO_A**2 - x**2
        recovered_two = axis * (x + 1j * (-TWO_C + np.sqrt(np.maximum(radicand, 0))))
        reference_frame_field = z_clean / axis
        baseline = abs(z_clean) ** 2
        noiseless_q = ((abs(z_clean + ref[0])**2 - baseline - 1)
                       + 1j * (abs(z_clean + ref[1])**2 - baseline - 1)) * axis / 2
        ref_metrics.append(dict(case=case, group=group, mode=mode,
                                noisy_coherent_scatter=relerr(observed[fit], clean[fit]),
                                three_power_scatter=relerr(estimate[fit] - offset[fit], clean[fit]),
                                two_power_scatter=relerr(recovered_two[fit] - offset[fit], clean[fit]),
                                three_power_clean_relative_error=relerr(noiseless_q[fit], z_clean[fit]),
                                two_min_fold_margin=float((TWO_C + reference_frame_field[fit].imag).min()),
                                two_disk_max_abs=float(abs(z_clean[fit]).max()),
                                two_negative_radicands=int(np.count_nonzero(radicand[fit] < 0))))
    save_npz(out / "offline_synth" / f"{case}.npz", group=group, material=material.reshape(n, n),
             k=k, n=n, width=width, incident=incident, ports=ports, kernel=kernel, e_rx=e_rx,
             scatter_clean=clean, scatter_observed=observed, tx_train=tx_fit, rx_train=rx_fit,
             source_holdout=np.outer(rx_fit, tx_hold), receiver_holdout=np.outer(rx_hold, tx_fit))
    return dict(meta, case=case, group=group, tx_fit=int(tx_fit.sum()), rx_fit=int(rx_fit.sum()),
                tx_held=int(tx_hold.sum()), rx_held=int(rx_hold.sum()),
                fit_power_count=int(np.prod(clean[fit].shape))), ref_metrics


def restore_austria(out, src, case, index):
    with np.load(src / f"{case}.npz", allow_pickle=False) as z:
        observed, incident, ports = z["Y"], z["E"], z["S"]
        k, delta = z["k"].item(), z["delta"].item()
        meta = json.loads(z["case_json"].item())
    noise = delta * noise_direction(np.random.default_rng(meta["noise_seed"]), observed.shape)
    clean = observed - noise
    if not np.isclose(np.linalg.norm(noise), NOISE * np.linalg.norm(clean), rtol=1e-12):
        raise RuntimeError(f"Archived Austria noise mismatch {case}")
    n, width = meta["side"], meta["width"]
    angles = 2 * np.pi * np.asarray(meta["tx"]) / 20
    receivers = circle_points(3.75, 2 * np.pi * np.asarray(meta["rx"]) / 40)
    coords, expected, kernel = disk_operators(n, width, k, receivers)
    if relerr(ports, expected) > 1e-13 or relerr(incident, plane(coords, angles, k, sign=+1)) > 1e-13:
        raise RuntimeError(f"Archived Austria geometry mismatch {case}")
    e_rx = plane(receivers, angles, k, sign=+1)

    def austria(xy):
        x, y = xy.T
        radius2 = x**2 + (y + .2)**2
        disks = ((x + .3)**2 + (y - .6)**2 < .2**2) | ((x - .3)**2 + (y - .6)**2 < .2**2)
        return (meta["eps"] - 1.0) * (disks | ((radius2 <= .6**2) & (radius2 >= .3**2)))

    m = subcell_mean(austria, coords, width / n, 8)
    tx_fit = np.arange(len(angles)) % 5 != 1
    rx_fit = np.arange(len(ports)) % 5 != 2
    meta.update(frozen_parent=case, units="m", source_archive=str(src / f"{case}.npz"),
                full_array_scatter_noise=relerr(observed, clean))
    return pack_views(out, case, "austria", k, n, width, incident, ports, kernel, e_rx, clean, observed,
                      tx_fit, rx_fit, m, meta, np.random.default_rng(SEED + 1000 + index))


def point_reference_stress(case, clean, active_g, ref_b, sensor, ref_s, j, response, k2h2):
    """Exact coupled point scatterer in two possible fixture positions."""
    rows = []
    strengths = (.55 + .15j, .05 + .55j)
    for ii in range(ref_b.shape[1]):
        direct = ref_s[:, ii]
        green_return = k2h2 * (active_g[:, ii] @ response[:, ii])
        illuminated = ref_b[:, ii] + k2h2 * (active_g[:, ii] @ j)
        emit = direct + sensor @ response[:, ii]
        actual, known = [], []
        for alpha in strengths:
            actual.append(emit[:, None] * (alpha * illuminated / (1 - alpha * green_return)))
            known.append(direct[:, None] * (alpha * ref_b[:, ii]))
        r1, r2 = known
        determinant = r1.real * r2.imag - r2.real * r1.imag
        y1, y2 = [(abs(clean + dr)**2 - abs(clean)**2 - abs(r)**2) / 2
                  for dr, r in zip(actual, known, strict=True)]
        recovered = ((y1 * r2.imag - y2 * r1.imag) + 1j * (r1.real * y2 - r2.real * y1)) / determinant
        rows.append(dict(case=case, fixture="near" if ii == 0 else "far",
                         fixture_radius_wavelengths=(3.25, 5.6)[ii],
                         reference_field_change=relerr(np.asarray(actual), np.asarray(known)),
                         local_schur_abs=float(abs(green_return)),
                         assumed_additive_complex_error=relerr(recovered, clean),
                         minimum_reference_sine=float((abs(determinant) / abs(r1 * r2)).min())))
    return rows


def create_fresh(spec):
    index, out, fine_k, all_coords, sensor_green, ref_points, receive, angles = spec
    case = f"dir5_pw_{index:02d}"
    wall, cpu = perf_counter(), process_time()
    k = WAVENUMBER
    h = WIDTH / FINE
    k2h2 = (k * h)**2
    geom = material_parameters(index)
    contrast = material_map(geom)
    material = subcell_mean(contrast, all_coords, h, 5)
    active = np.flatnonzero(material > 0)
    electrical_diameter = diameter(all_coords[active])
    if not 2 <= electrical_diameter <= 4:
        raise RuntimeError(f"{case} diameter {electrical_diameter} outside the design")
    tx_fine = plane(all_coords[active], angles, k, h)
    auxiliary = sensor_green[active, len(receive):]
    drive = np.concatenate((tx_fine, auxiliary), axis=1)
    iy, ix = np.unravel_index(active, (FINE, FINE))
    g = k2h2 * fine_k[np.abs(iy[:, None] - iy), np.abs(ix[:, None] - ix)]
    a = np.asfortranarray(-material[active, None] * g)
    a.flat[::len(a) + 1] += 1
    rhs = material[active, None] * drive
    factor = lu_factor(a, overwrite_a=True, check_finite=False)
    currents = lu_solve(factor, rhs, check_finite=False)
    defect = relerr(currents - material[active, None] * (g @ currents), rhs)
    if defect > 2e-11:
        raise RuntimeError(f"Unqualified fine field {case}: {defect}")
    j, ref_j = currents[:, :len(angles)], currents[:, len(angles):]
    ports_fine = k2h2 * sensor_green[active, :len(receive)].T.copy()
    clean = ports_fine @ j
    rng = np.random.default_rng(SEED + 10000 + index)
    observed = clean + NOISE * np.linalg.norm(clean) * noise_direction(rng, clean.shape)
    coords, ports, kernel = disk_operators(COARSE, WIDTH, k, receive)
    incident = plane(coords, angles, k)
    e_rx = plane(receive, angles, k)
    m = subcell_mean(contrast, coords, WIDTH / COARSE, 8)
    tx_fit = np.arange(len(angles)) % 4 != 2
    rx_fit = np.arange(len(receive)) % 6 != 4
    point_rows = point_reference_stress(
        case, clean, auxiliary, plane(ref_points, angles, k).T, ports_fine,
        radial_green(k, np.linalg.norm(receive[:, None] - ref_points, axis=2)), j, ref_j, k2h2,
    )
    meta = dict(units="lambda", family=geom["family"], seed=SEED + index, fine_n=FINE,
                designed_diameter_lambda=geom["diameter"], occupied_diameter_lambda=electrical_diameter,
                max_contrast=float(material.max()), forward_active=len(active), fine_LU=1,
                fine_complex_rhs=drive.shape[1], fine_state_defect=defect,
                born_scatter_relative_error=relerr(ports_fine @ rhs[:, :len(angles)], clean),
                full_array_scatter_noise=relerr(observed, clean), fine_wall_s=perf_counter() - wall,
                fine_cpu_s=process_time() - cpu)
    row, ref_rows = pack_views(out, case, "fresh16", k, COARSE, WIDTH, incident, ports, kernel,
                               e_rx, clean, observed, tx_fit, rx_fit, m, meta, rng)
    save_npz(out / "offline_synth/forward" / f"{case}.npz", fine_chi=material.reshape(FINE, FINE),
             fine_current=j, active=active, theta_tx=angles, xy_rx=receive,
             point_reference_positions=ref_points, point_reference_current=ref_j)
    print(f"{case} d/λ={electrical_diameter:.2f} χ={material.max():.2f} "
          f"state={defect:.3g} {meta['fine_wall_s']:.2f}s", flush=True)
    return row, ref_rows, point_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--austria", type=Path, default=WORKSPACE / "research/top_venue_killtest_20261120/.runs/public")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows, refs, points_audit = [], [], []
    wall = perf_counter()
    for index, case in enumerate(AUSTRIA):
        row, ref_rows = restore_austria(args.out, args.austria, case, index)
        rows.append(row)
        refs.extend(ref_rows)
    fine = pair_kernel(WAVENUMBER, FINE, WIDTH / FINE)
    coords = points(FINE, WIDTH)
    receive = circle_points(6.0, np.linspace(-np.pi / 2, np.pi / 2, 48))
    angles = 2 * np.pi * (np.arange(16) + .24) / 16
    ref_points = circle_points(np.asarray([3.25, 5.6])[:, None], np.asarray([1.12, 1.12]))
    sensor_green = square_point_green(WAVENUMBER, coords, np.concatenate((receive, ref_points)), WIDTH / FINE)
    specs = ((i, args.out, fine, coords, sensor_green, ref_points, receive, angles) for i in range(16))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row, ref_rows, point_rows in pool.map(create_fresh, specs):
            rows.append(row)
            refs.extend(ref_rows)
            points_audit.extend(point_rows)
    write_json(args.out / "SYNTH_MANIFEST.json", dict(observations=rows, wall_s=perf_counter() - wall))
    write_csv(args.out / "synthetic_results/reference_power.csv", refs)
    write_csv(args.out / "synthetic_results/point_reference.csv", points_audit)


if __name__ == "__main__":
    main()
