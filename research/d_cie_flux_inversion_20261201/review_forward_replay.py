"""Re-solve audited 2D inverse candidates without using online/scoring routines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes
from te_replay import coarse_prediction, fine_prediction

ROOT = Path(__file__).resolve().parent
CASES = [(oid, ap) for oid in (1, 4, 5) for ap in ("full", "half")]
METHODS = ("e_cie1_soft", "d_pullback_soft", "d_flux_soft")


def read_npz(path):
    with np.load(path, allow_pickle=False) as contents:
        return {key: contents[key] for key in contents.files}


def relative_norm(value, scale):
    return float(np.linalg.norm(value) / np.linalg.norm(scale))


def fit_loss(y, observed, chi):
    mean_source_residual = np.mean(np.sum(abs(y - observed)**2, axis=0) / np.sum(abs(observed)**2, axis=0))
    prior = 0.
    for diffs in (chi[1:, :] - chi[:-1, :], chi[:, 1:] - chi[:, :-1]):
        prior += 1.e-4 * np.mean(diffs**2 + np.hypot(diffs, .01) - .01)
    return float(.5 * mean_source_residual + prior)


def similarity(a, b):
    return float(np.sum(a & b) / np.sum(a | b))


def spatial_metrics(chi, ref):
    truth = ref["truth"] - 1
    residual = chi - truth
    material = ref["material_fraction"] >= .5
    # A cell is in the report interface band if either it or a face
    # neighbor lies on each side. Outside-grid cells count as background.
    m = np.pad(material, 1)
    neighbors = np.stack((material, m[:-2, 1:-1], m[2:, 1:-1], m[1:-1, :-2], m[1:-1, 2:]))
    interface = neighbors.any(axis=0) & ~neighbors.all(axis=0)
    recovered = (chi >= .5 * chi.max()) & (chi > 0)
    target = (truth >= .5 * truth.max()) & (truth > 0)
    geometric_cavity = (ref["cavity_fraction"] >= .5) & ~material
    recovered_cavity = binary_fill_holes(recovered, structure=np.ones((3, 3))) & ~recovered
    wall = binary_dilation(geometric_cavity, iterations=2) & ref["material_strict"]
    wall_eps = np.median(truth[wall]) if wall.any() else truth.max()
    cavity = ref["void_strict"]
    return {
        "l2": relative_norm(residual, truth),
        "interior_l2": relative_norm(residual[material], truth[material]),
        "background_l2": relative_norm(residual[~material], truth),
        "interface_l2": relative_norm(residual[interface], truth[interface]),
        "cavity_l2": relative_norm(residual[cavity], np.full(np.sum(cavity), wall_eps)),
        "iou": similarity(recovered, target),
        "iou_fixed": similarity(chi >= .5 * truth.max(), target),
        "cavity_iou": similarity(recovered_cavity, geometric_cavity),
    }


def replay(cohort, results, use_fine):
    rows = []
    for number, aperture in CASES:
        if use_fine and number == 5:
            continue
        oid = f"dfi26-{number:03d}"
        observation = f"{oid}__{aperture}__n10"
        fit_path = cohort / "train" / f"{observation}.npz"
        fit = read_npz(fit_path)
        fit_hash = hashlib.sha256(fit_path.read_bytes()).hexdigest()
        ref = read_npz(cohort / "offline" / f"{oid}.npz")
        fit_inputs = tuple(fit[key] for key in ("theta", "rx_xy", "rx_pol"))
        hold_inputs = tuple(ref[key] for key in ("theta_hold", "rx_xy_hold", "rx_pol_hold"))
        common = dict(side=float(fit["side"]), k=float(fit["k"]))
        assert not np.intersect1d(fit["tx_idx"], ref["tx_idx_hold"]).size
        assert not np.intersect1d(fit["rx_idx"], ref["rx_idx_hold"]).size
        assert np.array_equal(ref["obs_hold_clean"], ref["obs_clean"][np.ix_(ref["rx_idx_hold"], ref["tx_idx_hold"])])
        hold_truth = ref["obs_hold_clean"]
        cache = {}
        methods = (METHODS[0], METHODS[-1]) if use_fine else METHODS
        for method in methods:
            start, cpu = perf_counter(), process_time()
            paths = results / observation / method / "constant"
            receipt = json.loads((paths / "receipt.json").read_text())
            snapshots = read_npz(paths / "snapshots.npz")
            assert receipt["observation_sha256"] == fit_hash
            assert receipt["obs_id"] == observation and receipt["method"] == method
            if use_fine:
                chi = snapshots["selected_chi"]
                pred, diagnostic = fine_prediction(1 + chi, *hold_inputs, **common)
                evaluated = {
                    "observation": observation, "family": str(ref["family"]), "method": method,
                    "selected_step": receipt["selected_step"],
                    "fine_hold_l2": relative_norm(pred - hold_truth, hold_truth),
                    "max_fine_residual": max(diagnostic["relative_residuals"]),
                    "fine_process_seconds": process_time() - cpu, "fine_wall_seconds": perf_counter() - start,
                }
                print(evaluated, flush=True)
                rows.append(evaluated)
                continue
            candidates = []
            for audit_idx, event in enumerate(receipt["audits"]):
                assert snapshots["step"][audit_idx] == event["step"]
                if event["ended_wall"] > receipt["wall_budget_seconds"]:
                    continue
                chi = snapshots["chi"][audit_idx]
                assert np.isfinite(chi).all() and 0 <= chi.min() <= chi.max() <= 7
                key = chi.tobytes()
                if key not in cache:
                    cache[key] = coarse_prediction(1 + chi, *fit_inputs, **common)
                predicted, diagnostics = cache[key]
                score = fit_loss(predicted, fit["obs"], chi)
                old_diff = predicted - snapshots["pred_fit"][audit_idx]
                delta = relative_norm(old_diff, fit["obs"])
                candidates.append((score, audit_idx, delta, diagnostics))
            selected = min(candidates, key=lambda row: (row[0], row[1]))
            audit_idx = selected[1]
            assert audit_idx == receipt["selected_index"], (observation, method, selected, receipt["selected_index"])
            chi = snapshots["chi"][audit_idx]
            assert np.array_equal(chi, snapshots["selected_chi"])
            pred_fit = cache[chi.tobytes()][0]
            pred_hold, diagnostics = coarse_prediction(1 + chi, *hold_inputs, **common)
            evaluated = {
                "observation": observation, "family": str(ref["family"]), "method": method,
                "selected_step": int(snapshots["step"][audit_idx]), "eligible_audits": len(candidates),
                "max_objective_deviation": max(abs(row[0] - receipt["audits"][row[1]]["physical_score"])
                                               for row in candidates),
                "max_fit_prediction_deviation": max(row[2] for row in candidates),
                "max_state_residual": max(row["relative_residual"] for row in diagnostics),
                "train_l2": relative_norm(pred_fit - fit["obs"], fit["obs"]),
                "hold_l2": relative_norm(pred_hold - hold_truth, hold_truth),
                "train_objective": selected[0], "process_seconds": process_time() - cpu,
                "wall_seconds": perf_counter() - start, **spatial_metrics(chi, ref),
            }
            print({key: evaluated[key] for key in ("observation", "method", "selected_step", "hold_l2")}, flush=True)
            rows.append(evaluated)
    return rows


def write_csv(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "online")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fine", action="store_true")
    args = parser.parse_args()
    write_csv(args.output, replay(args.data, args.results, args.fine))
