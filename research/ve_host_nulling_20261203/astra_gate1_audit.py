"""Re-read final materials, reconstruct original-port evidence and compare both DBIM controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import hankel1, j1


def relative(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def field_solve(material, incident, receivers, green):
    ids = np.flatnonzero(material)
    if not ids.size:
        return np.zeros((len(receivers), incident.shape[1]), complex)
    active = material[ids]
    # Solve for total field. In the Fresnel implementation the unknown is current.
    system = np.eye(ids.size) - green(ids) * active[None, :]
    field = np.linalg.solve(system, incident[ids])
    return receivers[:, ids] @ (active[:, None] * field)


def audit_single(base):
    folder = base / "gate1_single"
    reference = json.loads((folder / "scores.json").read_text())
    with np.load(base / "raw/strong_weak__half.npz") as pos:
        def coarse(v):
            return v.reshape(32, 3, 32, 3).mean(axis=(1, 3)).ravel()
        weak = coarse(pos["weak_weight"]) >= 0.5
        host = coarse(pos["host_weight"]) >= 0.5
        scale = coarse(pos["true_chi"])[weak].mean()
        y = pos["blind_y"]
        x = pos["blind_x"]
        xy = np.column_stack((x, y))
        angles = pos["source_angles"]
        k = 2 * np.pi
        ka = k * .1 / np.sqrt(np.pi)
        factor = .5j * np.pi * ka * j1(ka)
        e = np.exp(-1j * k * (x[:, None] * np.cos(angles) + y[:, None] * np.sin(angles)))
        s = factor * hankel1(0, k * np.linalg.norm(pos["receivers_xy"][:, None] - xy, axis=2))
        def green(ids):
            pts = xy[ids]
            d = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
            np.fill_diagonal(d, 1.)
            matrix = factor * hankel1(0, k * d)
            np.fill_diagonal(matrix, .5j * np.pi * ka * hankel1(1, ka) - 1)
            return matrix
    results = {}
    for case, arms in reference.items():
        negative = "_null" in case
        results[case] = {}
        with np.load(base / f"raw/{case}.npz") as data:
            htx, hrx, tx = data["held_tx"], data["held_rx"], data["train_tx"]
            truth = data["host_port" if negative else "positive_port"][0]
            truth_material = coarse(data["true_chi"] * data["host_weight"]) if negative else coarse(data["true_chi"])
            for arm, report in arms.items():
                with np.load(folder / f"{case}__{arm}.npz") as archive:
                    m = archive["chi"]
                pred = field_solve(m, e, s, green)
                marked = (m >= 0.5 * scale) & ~host
                metrics = dict(
                    weak_amplitude_fraction=float(m[weak].mean() / scale),
                    weak_iou=float((marked & weak).sum() / (marked | weak).sum()),
                    host_interior_rel_l2=relative(m[host], truth_material[host]),
                    held_source_all_receivers_nrmse=relative(pred[:, htx], truth[:, htx]),
                    held_receiver_train_sources_nrmse=relative(pred[np.ix_(hrx, tx)], truth[np.ix_(hrx, tx)]),
                )
                np.testing.assert_allclose(list(metrics.values()), [report[k] for k in metrics],
                                           rtol=1e-9, atol=1e-11)
                results[case][arm] = metrics
    return results


def audit_fresnel(base):
    root = base / "gate1_fresnel"
    with (root / "held_port_scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    subsets = ("source_only", "receiver_only", "double")
    checks = {s: {"vs_dbim_tv": {k: 0 for k in subsets}, "vs_background_dbim": {k: 0 for k in subsets}}
              for s in ("FoamDielIntTM", "FoamTwinDielTM")}
    values = {}
    for row in rows:
        specimen, fold, band, arm = (row[k] for k in ("specimen", "fold", "frequency_GHz", "arm"))
        name = f"{specimen}__fold{fold}"
        filename = f"{name}__{band}.npz"
        with np.load(root / "predictions" / name / f"{arm}.npz") as archive, \
             np.load(root / "offline" / filename) as data, np.load(root / "online" / filename) as train:
            mat = (1 + 1j * train["loss"]) * archive["selected"]
            kernel = train["kernel0"]
            nx = train["shape"][1]
            def green(ids):
                yp, xp = np.divmod(ids, nx)
                return kernel[(yp[:, None] - yp) % kernel.shape[0], (xp[:, None] - xp) % kernel.shape[1]]
            pred = field_solve(mat, data["B"], data["S"], green)
            measured = data["Y"]
            masks = [data[k] for k in ("train_mask", *subsets)]
            phys = data["source_degrees"]
            edges = []
            for mask in masks:
                ir, it = np.nonzero(mask)
                pairs = {tuple(sorted((int(r), int(phys[t])))) for r, t in zip(ir, it, strict=True)}
                if any(pairs & e for e in edges):
                    raise AssertionError(f"Reciprocal port leakage in {filename}")
                edges.append(pairs)
            block = {k: relative(pred[data[k]], measured[data[k]]) for k in subsets}
            for key, score in block.items():
                np.testing.assert_allclose(score, float(row[key]), rtol=5e-7, atol=1e-10)
            values[(specimen, fold, band, arm)] = block
    for specimen, cmp_results in checks.items():
        for key, split in cmp_results.items():
            control = key.removeprefix("vs_")
            for fold in ("0", "1", "2"):
                for band in ("2", "4"):
                    alternative = values[specimen, fold, band, "ve"]
                    baseline = values[specimen, fold, band, control]
                    for subset in subsets:
                        split[subset] += int(alternative[subset] <= baseline[subset])
    return {"verified_measured_readouts": len(values), "nondegradation_count_of_six": checks}


def audit_five(base):
    out = base / "gate1_multiband"
    ref = json.loads((out / "SCORES.json").read_text())["observations"]
    records = {}
    for case, arms in ref.items():
        records[case] = {}
        negative = "_null_" in case
        with np.load(base / f"output/raw/{case}.npz") as raw:
            weak = raw["weak_weight"]
            weak_amp = np.max((raw["positive_chi"][0] - raw["host_chi"][0]).real)
            fine_x, fine_y = raw["fine_x"], raw["fine_y"]
            cavity = ((fine_x + .014)**2 + (fine_y - .002)**2 <= .058**2)
            actual = weak >= .5
            truth = raw["host_port" if negative else "positive_port"]
            for arm, report in arms.items():
                with np.load(out / f"{case}__{arm}.npz") as archive:
                    points = archive["xy"]
                    gx, gy = map(np.unique, points.T)
                    values = archive["fit_chi"][0].reshape(len(gy), len(gx))
                    vx = np.clip(fine_x, gx[0], gx[-1])
                    vy = np.clip(fine_y, gy[0], gy[-1])
                    ix = np.clip(np.searchsorted(gx, vx) - 1, 0, len(gx) - 2)
                    iy = np.clip(np.searchsorted(gy, vy) - 1, 0, len(gy) - 2)
                    bx, by = (vx-gx[ix])/(gx[ix+1]-gx[ix]), (vy-gy[iy])/(gy[iy+1]-gy[iy])
                    m = ((1-bx)*(1-by)*values[iy, ix] + bx*(1-by)*values[iy, ix+1]
                         + (1-bx)*by*values[iy+1, ix] + bx*by*values[iy+1, ix+1])
                    marked = cavity & (m.real >= .5 * weak_amp)
                    host_error = np.sqrt(np.average(np.abs(m - raw["true_chi"])**2, weights=raw["host_weight"]))
                    metrics = {"weak_amplitude_fraction": float(np.average(m.real, weights=weak) / weak_amp),
                               "host_interior_complex_rms": float(host_error)}
                    np.testing.assert_allclose(float(host_error), report["host_interior_complex_rms"])
                    if negative:
                        metrics["negative_absolute_fraction"] = float(np.average(abs(m), weights=weak) / weak_amp)
                        np.testing.assert_allclose(metrics["negative_absolute_fraction"], report["weak_negative_ratio"])
                    else:
                        metrics["iou"] = float(np.count_nonzero(marked & actual) / np.count_nonzero(marked | actual))
                        np.testing.assert_allclose(metrics["iou"], report["weak_cavity_iou"])
                    predicted = archive["all_ports"]
                    for k, rk, tk in (("held_source", "train_rx", "held_tx"), ("held_receiver", "held_rx", "train_tx"),
                                      ("double_holdout", "held_rx", "held_tx")):
                        sel = np.ix_(np.arange(len(truth)), raw[rk], raw[tk])
                        metrics[k] = relative(predicted[sel], truth[sel])
                        np.testing.assert_allclose(metrics[k], report[k]["clean_rel"])
                    records[case][arm] = metrics
    return records


def formal_tests(arms, pos_name, neg_name, ve, controls, host_key, held_keys, iou, null_ratio):
    p, n = arms[pos_name], arms[neg_name]
    return {
        "weak_amplitude_error_beats_both_dbim": all(abs(p[ve]["weak_amplitude_fraction"]-1)
                                                     < abs(p[c]["weak_amplitude_fraction"]-1) for c in controls),
        "positive_iou_beats_both_dbim": all(p[ve][iou] > p[c][iou] for c in controls),
        "matched_negative_below_25_percent": abs(n[ve][null_ratio]) < .25,
        "host_nondegradation_positive_and_negative_vs_both_dbim":
            all(group[ve][host_key] <= group[c][host_key] for group in (p, n) for c in controls),
        "held_ports_nondegradation_positive_and_negative_vs_both_dbim":
            all(group[ve][k] <= group[c][k] for group in (p, n) for c in controls for k in held_keys),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--parts", nargs="+", choices=("single", "fresnel", "five"),
                        default=["single", "fresnel", "five"])
    args = parser.parse_args()
    routines = {"single": audit_single, "fresnel": audit_fresnel, "five": audit_five}
    output = {key: routines[key](args.base) for key in args.parts}
    tests = {}
    if "single" in output:
        tests["half_aperture_columns"] = formal_tests(
            output["single"], "strong_weak__half", "strong_weak_null__half", "ve_host_nulling",
            ("dbim_tv", "two_stage_dbim"), "host_interior_rel_l2",
            ("held_source_all_receivers_nrmse", "held_receiver_train_sources_nrmse"), "weak_iou", "weak_amplitude_fraction")
    if "five" in output:
        for arm in ("ve_rank1", "ve_blended_rank1"):
            if arm in output["five"]["ld26_shell_A_5f"]:
                tests[arm] = formal_tests(
                    output["five"], "ld26_shell_A_5f", "ld26_shell_A_null_5f", arm,
                    ("dbim_tv", "stage2_bg_dbim"), "host_interior_complex_rms",
                    ("held_source", "held_receiver", "double_holdout"), "iou", "negative_absolute_fraction")
    output["formal_synthetic_tests"] = tests
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))
