"""Generate and separately seal held-out truth and matched blind 2D array measurements."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
TRACK4 = WORKSPACE / ".artifacts/hc_cie_parallel_20261129/track4_array_wavefront"
sys.path[:0] = [str(TRACK4 / "synthetic"), str(HERE.parent)]
from physics import (SIDE, WIDTH, cosine_modes, forward, holdout_coordinates, material,
                     operators, save_json, save_npz)
from hardware_metrics import ewald_metrics, realified_spectrum, unordered_channels
import numpy as np

LAYOUTS = ("continuous", "interleaved", "coprime", "asymmetric", "random")
RADIUS_CONTROL = "asymmetric_continuous"
NOISE_PERCENT = (5, 10, 20, 30)
LONG_OBJECTS = ("s2d_003", "s2d_007", "s2d_010", "austria")
CALIBRATION_SEED = 20261130
N_TX = 8
COEFFICIENT = 1 / np.sqrt(N_TX)
PHYSICAL_SCALE = 1 / 15


def cartesian(grid_index, grid_width, radius=3.75):
    theta = np.pi * np.asarray(grid_index, dtype=float) / grid_width
    return radius * np.column_stack((np.cos(theta), np.sin(theta)))


def geometries(random_index=0):
    j = np.arange(8)
    sites = cartesian(np.arange(16), 15)
    draw = np.random.default_rng([CALIBRATION_SEED, random_index]).choice(16, 8, replace=False)
    random_tx = np.sort(draw)
    random_rx = np.setdiff1d(np.arange(16), random_tx)
    return {
        "continuous": (sites[:8], sites[8:]),
        "interleaved": (sites[::2], sites[1::2]),
        "coprime": (cartesian(4.5 + 3*j, 28), cartesian(4*j, 28)),
        "asymmetric": (.84 * sites[::2], 1.16 * sites[1::2]),
        "random": (sites[random_tx], sites[random_rx]),
        RADIUS_CONTROL: (.84 * sites[:8], 1.16 * sites[8:]),
    }


def object_conditions():
    return [(f"s2d_{i:03d}", strength, f"s2d_{i:03d}")
            for i in range(1, 13) for strength in ("2p5", "3", "6")] + [
        ("austria", "2p5", "austria_eps3p5"), ("austria", "3", "austria_eps4"),
        ("austria", "6", "austria_eps7"),
    ]


def complex_noise(shape, *seed):
    r = np.random.default_rng([CALIBRATION_SEED, *seed])
    return (r.standard_normal(shape) + 1j*r.standard_normal(shape)) / np.sqrt(2.)


@lru_cache(maxsize=1)
def calibration_rms():
    tx, rx = geometries()["interleaved"]
    op = operators(SIDE, 6, tx, rx)
    disk = 2. * (np.linalg.norm(op["centers"], axis=1) <= .35)
    return float(np.sqrt(np.mean(abs(op["S"] @ (disk[:, None] * op["E"] * COEFFICIENT))**2)))


def table_of(coordinates):
    return {tuple(point.round(11)): point for point in np.concatenate(coordinates, axis=0)}


def coords_keys(array):
    return list(map(tuple, array.round(11)))


def geometry_row(name, tx, rx, band):
    op = operators(SIDE, band, tx, rx)
    _, _, directed, edges = unordered_channels(coords_keys(tx), coords_keys(rx), np.ones((8, 8), bool))
    if len(set(edges)) != 64 or len(set(coords_keys(np.r_[tx, rx]))) != 16:
        raise ValueError(f"{name} violates the port contract")
    if any(a == b for a, b in directed):
        raise ValueError(f"{name} includes self edges")
    q = ewald_metrics(tx, rx, op["k"] / PHYSICAL_SCALE, WIDTH * PHYSICAL_SCALE)
    phi = cosine_modes(SIDE, 5)
    products = op["E"].T[:, None, :] * op["S"][None, :, :] * COEFFICIENT
    rows = products.reshape(64, -1) @ phi
    sigma = .10 * calibration_rms()
    sv = realified_spectrum(rows, sigma)
    reversed_rows = (products.transpose(1, 0, 2).reshape(64, -1) @ phi)[::-1]
    reverse_spectrum = realified_spectrum(reversed_rows, sigma)
    permute_relative_error = float(np.linalg.norm(sv-reverse_spectrum)/np.linalg.norm(sv))
    rx_sv = np.linalg.svd(op["S"]/sigma, compute_uv=False)
    joint = np.linalg.norm(products.reshape(64, -1), axis=0) / sigma
    distance = np.linalg.norm(np.r_[tx, rx][:, None] - np.r_[tx, rx][None, :], axis=-1)
    return dict(layout=name, frequency_ghz=band, tx_m=tx*PHYSICAL_SCALE, rx_m=rx*PHYSICAL_SCALE,
                M=len(set(edges)), duplicate_orientations=len(edges)-len(set(edges)), pulses=N_TX,
                per_pulse_energy=COEFFICIENT**2, power=COEFFICIENT**2*N_TX, absolute_sigma=sigma,
                min_port_separation_m=float(distance[distance > 0].min() * PHYSICAL_SCALE),
                born_singular_values=sv, minimum_singular=float(sv[-1]), receiver_singular_values=rx_sv,
                joint_visibility_min=float(joint.min()), full_budget_row_permutation_error=permute_relative_error,
                **q)


def jsonify(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonify(v) for v in value]
    return value


def write_geometry(out):
    start, cpu = time.perf_counter(), time.process_time()
    bands = {str(f): {name: geometry_row(name, *coordinates, f)
                       for name, coordinates in geometries().items()} for f in (4, 6, 8)}
    random = [geometry_row(f"random_{i:02d}", *geometries(i)["random"], 6) for i in range(32)]
    selected = {f: sorted(LAYOUTS, key=lambda key: (rows[key]["minimum_singular"],
                                                   rows[key]["occupied_measure"]), reverse=True)
                for f, rows in bands.items()}
    save_json(out / "GEOMETRY.json", jsonify(dict(bands=bands, ranking=selected, random=random,
              calibration_rms=calibration_rms(), cpu_s=time.process_time()-cpu, wall_s=time.perf_counter()-start)))


def generate(out, parent, strength, material_id):
    name = f"{parent}__chi{strength}"
    done = out / "generation" / f"{name}.json"
    if done.exists():
        return json.loads(done.read_text())
    start, cpu_start = time.perf_counter(), time.process_time()
    topo = geometries()
    is_radius_control = parent in LONG_OBJECTS and strength == "3"
    if not is_radius_control:
        del topo[RADIUS_CONTROL]
    extra_tx, extra_rx = holdout_coordinates()
    tx_table = table_of([tx for tx, _ in topo.values()] + [extra_tx])
    rx_table = table_of([rx for _, rx in topo.values()] + [extra_rx])
    tx_index = {key:i for i, key in enumerate(tx_table)}
    rx_index = {key:i for i, key in enumerate(rx_table)}
    tx, rx = map(lambda x: np.stack(list(x.values())), (tx_table, rx_table))
    training = [v for v in topo.values()]
    held_ports = set(coords_keys(np.r_[extra_tx, extra_rx]))
    if len(held_ports) != 10:
        raise ValueError("Expected ten different holdout positions")
    if set(coords_keys(np.concatenate([x for pair in training for x in pair]))).intersection(held_ports):
        raise ValueError("Training uses a physical holdout port")
    fine, micro, coarse, lineage = material(material_id)
    if parent != "austria":
        factor = float(strength.replace("p", ".")) / micro.max()
        micro, coarse = factor * micro, factor * coarse
    else:
        factor = 1.
    lineage.update(contrast_scale=factor, fine_peak=float(micro.max()), coarse_peak=float(coarse.max()),
                   parent_material_id=material_id, exposure="historical material; new array and noise")
    fine_op = operators(fine, 6, tx, rx)
    failed = None
    attempt_wall, attempt_cpu = time.perf_counter(), time.process_time()
    try:
        clean, costs = forward(fine_op, micro)
        costs["fine_solver"] = "equal area Green GMRES"
    except RuntimeError as error:
        failed = dict(error=str(error), wall_s=time.perf_counter()-attempt_wall, cpu_s=time.process_time()-attempt_cpu)
        save_json(out / "generation" / f"{name}.gmres_failure.json", failed)
        clean, costs = forward(fine_op, micro, dense_active=True)
    common = sorted(set(tx_index) & set(rx_index))
    square = clean[np.ix_([rx_index[key] for key in common], [tx_index[key] for key in common])]
    reciprocity = float(np.linalg.norm(square-square.T) / np.linalg.norm(square))
    if reciprocity > 1e-6 or costs["fine_state_residual"] > 1e-7:
        raise ValueError(f"{name}: physical state or reciprocal mismatch")
    clean *= COEFFICIENT
    held = clean[np.ix_([rx_index[key] for key in coords_keys(extra_rx)], [tx_index[key] for key in coords_keys(extra_tx)])]
    seed_index = int(parent[-3:]) if parent != "austria" else 0
    train_z = complex_noise((8, 8), 0, seed_index)
    held_z = complex_noise((5, 5), 1, seed_index)
    fields = dict(m=coarse, fine=fine, Y_clean_held=held, tx_held=extra_tx, rx_held=extra_rx,
                  lineage_json=np.array(json.dumps(lineage)))
    reference = calibration_rms()
    for p in NOISE_PERCENT:
        fields[f"Y_held_{p:02d}"] = held + reference * p/100 * held_z
    save_npz(out / "offline" / f"{name}.npz", **fields)
    output = []
    for layout, (tx_pos, rx_pos) in topo.items():
        op = operators(SIDE, 6, tx_pos, rx_pos)
        raw = clean[np.ix_([rx_index[key] for key in coords_keys(rx_pos)], [tx_index[key] for key in coords_keys(tx_pos)])]
        for p in ((10,) if layout == RADIUS_CONTROL else NOISE_PERCENT):
            uid = f"{name}__{layout}__n{p:02d}"
            sigma = reference * p/100
            noise = sigma * train_z
            safe_meta = dict(case=uid, side=SIDE, width=WIDTH, band_ghz=6, sigma=sigma,
                             layout=layout, physical_pulses=N_TX, readouts=64, energy=1.)
            save_npz(out / "source_arrays/data/public" / f"{uid}.npz", E=op["E"]*COEFFICIENT,
                     S=op["S"], centers=op["centers"], k=op["k"], radius=op["radius"],
                     Y=raw+noise, case_json=np.array(json.dumps(safe_meta)))
            output.append(dict(id=uid, layout=layout, nominal_noise_pct=p, absolute_sigma=sigma,
                               actual_noise_rel=float(np.linalg.norm(noise)/np.linalg.norm(raw))))
    record = dict(name=name, object=parent, condition=strength, lineage=lineage,
                  fine_grid=fine, coarse_grid=SIDE, frequency_ghz=6, M=64, sum_coefficient_energy=1.,
                  generation=costs, reciprocity_relative_error=reciprocity, failed_first_attempt=failed,
                  cpu_s=time.process_time()-cpu_start, wall_s=time.perf_counter()-start, observations=output)
    save_json(done, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    write_geometry(args.output)
    if args.geometry_only:
        return
    jobs = object_conditions()
    rows, failures = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate, args.output, *case): case for case in jobs}
        for future in as_completed(futures):
            case = futures[future]
            try:
                result = future.result()
                rows.append(result)
                print(f"{len(rows)}/{len(jobs)} {result['name']} generated, CPU {result['cpu_s']:.2f}s", flush=True)
            except Exception:
                failures[str(case)] = traceback.format_exc()
                print(f"FAILED {case}\n{failures[str(case)]}", flush=True)
                save_json(args.output / "GENERATION_FAILURES.json", failures)
    if failures:
        raise SystemExit(1)
    rows.sort(key=lambda x: x["name"])
    save_json(args.output / "MANIFEST.json", dict(rows=rows, separate_offline_truth=True,
                                             layouts=list(LAYOUTS), nominal_noise_pcts=list(NOISE_PERCENT)))


if __name__ == "__main__":
    main()
