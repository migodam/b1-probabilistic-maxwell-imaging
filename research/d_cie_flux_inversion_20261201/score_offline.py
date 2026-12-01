"""Score sealed predictions, replay original-frequency ports, and pair by object."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import linalg, ndimage, optimize

from te_operator import TEOperator


ROOT = Path(__file__).resolve().parent
CORE = ("e_cie1_soft", "d_pullback_soft", "d_flux_soft")
REFERENCES = ("e_cie1_staged_soft", "e_nie_soft", "som", "csi", "dbim")
METHODS = CORE + REFERENCES
DOUBLE = np.ones((3, 3), dtype=bool)
CROSS = ndimage.generate_binary_structure(2, 1)
METRICS = ("l2", "interior_l2", "background_l2", "interface_l2", "cavity_l2",
           "iou", "iou_fixed", "cavity_iou", "hold_l2", "train_l2")
HIGHER_IS_BETTER = {"iou", "iou_fixed", "cavity_iou"}
BOUND = 7.0


def read_npz(path, fields=None):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in (archive.files if fields is None else fields)}


def norm(value):
    return float(np.linalg.norm(value.ravel()))


def ratio(numerator, denominator):
    scale = norm(denominator)
    return norm(numerator) / scale if scale else None


def symmetric_relative_difference(a, b):
    scale = max(norm(a), norm(b))
    return norm(a - b) / scale if scale else 0.0


def iou(mask, target):
    union = np.count_nonzero(mask | target)
    return float(np.count_nonzero(mask & target) / union) if union else None


def half_peak(image):
    peak = image.max()
    return (image >= peak / 2) & (image > 0)


def holes(support):
    labels, count = ndimage.label(~support, DOUBLE)
    touching_edges = np.unique(np.concatenate(
        (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1], [0])
    ))
    hole_labels = np.setdiff1d(np.arange(1, count + 1), touching_edges)
    return [labels == value for value in hole_labels]


def image_measures(chi, ref):
    truth = ref["truth"] - 1
    support = ref["material_fraction"] >= 0.5
    boundary = ndimage.binary_dilation(support, structure=CROSS) & ~ndimage.binary_erosion(support, structure=CROSS)
    difference = chi - truth
    recovered = half_peak(chi)
    target = half_peak(truth)
    pred_voids = holes(recovered)
    pred_void_union = np.logical_or.reduce(pred_voids) if pred_voids else np.zeros_like(target)
    target_voids = (ref["cavity_fraction"] >= 0.5) & ~support
    cavity_iou = iou(pred_void_union, target_voids) if target_voids.any() else None
    target_labels, n_targets = ndimage.label(target_voids, DOUBLE)
    target_components = [target_labels == number for number in range(1, n_targets + 1)]
    matched = 0
    if pred_voids and target_components:
        match = np.array([[iou(pred, true) for true in target_components] for pred in pred_voids])
        pred_indices, target_indices = optimize.linear_sum_assignment((match >= 0.5).astype(int), maximize=True)
        matched = int(np.count_nonzero(match[pred_indices, target_indices] >= 0.5))
    weights = np.asarray(ref["void_strict"], dtype=float)
    cavity_rule = "strict"
    if not np.any(weights):
        weights = ref["cavity_fraction"]
        cavity_rule = "fractional"
    wall_samples = ref["material_strict"] & ndimage.binary_dilation(
        target_voids, structure=CROSS, iterations=2
    )
    wall_chi = float(np.median(truth[wall_samples])) if wall_samples.any() else float(truth.max())
    cavity_l2 = ratio(np.sqrt(weights) * difference, np.sqrt(weights) * wall_chi)
    return {
        "l2": ratio(difference, truth),
        "interior_l2": ratio(difference[support], truth[support]),
        "background_l2": ratio(difference[~support], truth),
        "pure_air_l2": ratio(difference[ref["background_strict"]], truth),
        "interface_l2": ratio(difference[boundary], truth[boundary]),
        "iou": iou(recovered, target),
        "iou_fixed": iou(chi >= truth.max() / 2, target),
        "cavity_l2": cavity_l2,
        "cavity_rule": cavity_rule if cavity_l2 is not None else None,
        "cavity_iou": cavity_iou,
        "cavity_targets": n_targets,
        "cavity_predicted": len(pred_voids),
        "cavity_matched": matched,
        "cavity_wall_chi": wall_chi,
        "interface_pixels": int(boundary.sum()),
        "material_peak": float(chi.max()),
        "target_peak": float(truth.max()),
    }


@lru_cache(maxsize=2)
def original_operator(n, side, k):
    op = TEOperator(n, side, k, "disk")
    # Direct spatial assembly is independent of the online FFT impulse matrix.
    yy, xx = np.indices((n, n))
    yy, xx = yy.ravel(), xx.ravel()
    kernel = op.kernel[yy[:, None] - yy[None, :] + n - 1, xx[:, None] - xx[None, :] + n - 1]
    matrix = np.empty((n * n, 2, n * n, 2), dtype=complex)
    matrix[:, 0, :, 0] = kernel[:, :, 0]
    matrix[:, 0, :, 1] = kernel[:, :, 1]
    matrix[:, 1, :, 0] = kernel[:, :, 1]
    matrix[:, 1, :, 1] = kernel[:, :, 2]
    return op, matrix.reshape(2 * n * n, 2 * n * n)


@lru_cache(maxsize=8)
def ports(n, side, k, theta, receiver_xy, receiver_pol):
    op, green = original_operator(n, side, k)
    fields = op.incident(theta).reshape(2 * n * n, -1)
    receiver = op.receivers(np.array(receiver_xy).reshape(-1, 2), np.array(receiver_pol).reshape(-1, 2))
    return fields, receiver, green


def material_chi_system(chi, green):
    material = np.repeat(chi.ravel(), 2)
    system = np.array(-green * material, dtype=complex, order="F")
    system.flat[::system.shape[0] + 1] += 1
    return system, material


def original_fields(chi, fit, reference):
    n, side, k = int(fit["n"]), float(fit["side"]), float(fit["k"])
    fit_theta = tuple(fit["theta"])
    both_theta = (*fit_theta, *reference["theta_hold"])
    xy = np.concatenate((fit["rx_xy"], reference["rx_xy_hold"])).ravel()
    pol = np.concatenate((fit["rx_pol"], reference["rx_pol_hold"])).ravel()
    incident, receiver, green = ports(n, side, k, both_theta, tuple(xy), tuple(pol))
    system, material = material_chi_system(chi, green)
    field = linalg.solve(system, incident, assume_a="gen", check_finite=False)
    residual = ratio(system @ field - incident, incident)
    scattered = receiver @ (material[:, None] * field)
    output_fit = scattered[:len(fit["rx_xy"]), :len(fit_theta)]
    output_hold = scattered[len(fit["rx_xy"]):, len(fit_theta):]
    return output_fit, output_hold, residual


def prior_value(chi):
    value = 0.0
    for axis in (0, 1):
        step = np.diff(chi, axis=axis)
        value += 1e-4 * np.mean(step * step)
        value += 1e-4 * np.mean(np.sqrt(step * step + 0.01**2) - 0.01)
    return float(value)


def objective(prediction, observed, chi):
    norm_source2 = np.sum(abs(observed)**2, axis=0)
    residual_source2 = np.sum(abs(prediction - observed)**2, axis=0)
    return float(0.5 * np.mean(residual_source2 / norm_source2) + prior_value(chi))


def checkpoints(contents, upper_step=None, wall=True):
    return [
        index
        for index, audit in enumerate(contents["audits"])
        if (not wall or audit["ended_wall"] <= contents["wall_budget_seconds"])
        and (upper_step is None or audit["step"] <= upper_step)
    ]


def read_run(online, observation, method, init, fit_hash):
    path = online / observation / method / init
    receipt = json.loads((path / "receipt.json").read_text())
    if (receipt["obs_id"], receipt["method"], receipt["init"]) != (observation, method, init):
        raise ValueError(f"Invalid receipt identity {path}")
    if receipt["observation_sha256"] != fit_hash:
        raise ValueError(f"Receipt refers to a different fit array {path}")
    mats = read_npz(path / "snapshots.npz")
    expected_steps = [row["step"] for row in receipt["audits"]]
    if mats["step"].tolist() != expected_steps:
        raise ValueError(f"Audit step mismatch {path}")
    eligible = checkpoints(receipt)
    if not eligible:
        raise ValueError(f"No on-time original-frequency audit {path}")
    selected = min(eligible, key=lambda i: receipt["audits"][i]["physical_score"])
    if selected != receipt["selected_index"] or not np.array_equal(mats["chi"][selected], mats["selected_chi"]):
        raise ValueError(f"Online choice differs from independent replay {path}")
    expected = mats["chi"].shape
    if expected[0] != len(receipt["audits"]) or not np.isfinite(mats["chi"]).all() or not np.isfinite(mats["raw_chi"]).all():
        raise ValueError(f"Missing finite image {path}")
    if (min(mats["chi"].min(), mats["raw_chi"].min()) < -1e-10
            or max(mats["chi"].max(), mats["raw_chi"].max()) > BOUND + 1e-10):
        raise ValueError(f"Invalid material range {path}")
    return receipt, mats


def score_observation(task):
    data, online, observation, init, methods = task
    started, cpu_started = perf_counter(), process_time()
    obs_id = observation["case_id"]
    object_id = observation["object_id"]
    fit_path = data / "train" / f"{obs_id}.npz"
    fit_hash = sha256(fit_path.read_bytes()).hexdigest()
    fit = read_npz(fit_path)
    keys = ("truth", "material_fraction", "cavity_fraction", "void_strict", "material_strict",
            "background_strict", "family", "theta_hold", "rx_xy_hold", "rx_pol_hold",
            "obs_hold_clean", "tx_idx_hold", "rx_idx_hold", "obs_clean")
    ref = read_npz(data / "offline" / f"{object_id}.npz", keys)
    tx, rx = fit["tx_idx"], fit["rx_idx"]
    if np.intersect1d(tx, ref["tx_idx_hold"]).size or np.intersect1d(rx, ref["rx_idx_hold"]).size:
        raise ValueError(f"Leak in held-out ports {obs_id}")
    clean_fit = ref["obs_clean"][np.ix_(rx, tx)]
    realized_noise = ratio(fit["obs"] - clean_fit, clean_fit)
    if not np.isclose(realized_noise, float(observation["noise_level_realized"]), rtol=1e-9):
        raise ValueError(f"Noise back-check mismatch {obs_id}")
    oracle_fit, oracle_hold, oracle_residual = original_fields(ref["truth"] - 1, fit, ref)
    oracle_train_floor = ratio(oracle_fit - clean_fit, clean_fit)
    oracle_hold_floor = ratio(oracle_hold - ref["obs_hold_clean"], ref["obs_hold_clean"])
    saved = {method: read_run(online, obs_id, method, init, fit_hash) for method in methods}
    wall_budgets = {receipt["wall_budget_seconds"] for receipt, _ in saved.values()}
    if len(wall_budgets) != 1:
        raise ValueError(f"Wall budgets differ {obs_id}")
    caps = {
        "steps_core": min(saved[method][0]["audits"][checkpoints(saved[method][0])[-1]]["step"]
                          for method in methods if method in CORE),
        "steps_all": min(receipt["audits"][checkpoints(receipt)[-1]]["step"] for receipt, _ in saved.values()),
    }
    predictions = {}
    for method, (receipt, arrays) in saved.items():
        predictions[method] = [
            ("wall", receipt["selected_index"], arrays["selected_chi"]),
            ("raw", receipt["raw_audit_index"], arrays["raw_chi"]),
        ]
        for axis, cap in caps.items():
            if axis == "steps_core" and method not in CORE:
                continue
            eligible = checkpoints(receipt, upper_step=cap)
            index = min(eligible, key=lambda choice: receipt["audits"][choice]["physical_score"])
            predictions[method].append((axis, index, arrays["chi"][index]))
    rows, checked_pred = [], {}
    for method, snapshots in predictions.items():
        receipt, arrays = saved[method]
        for budget, index, image in snapshots:
            key = image.tobytes()
            if key not in checked_pred:
                checked_pred[key] = original_fields(image, fit, ref)
            port_fit, port_hold, phys_error = checked_pred[key]
            online_row = receipt["audits"][index] if index is not None else {}
            train_obj = objective(port_fit, fit["obs"], image)
            replay_delta = abs(train_obj - online_row["physical_score"]) if online_row else None
            fit_delta = ratio(port_fit - arrays["pred_fit"][index], port_fit) if online_row else None
            rows.append({
                "observation": obs_id, "object": object_id, "family": str(ref["family"]),
                "aperture": observation["aperture"], "noise": float(observation["noise_level_nominal"]),
                "init": init, "method": method, "budget": budget,
                "common_outer_cap": caps.get(budget), "wall_budget": next(iter(wall_budgets)),
                "online_step": (receipt["raw_step"] if budget == "raw" else online_row["step"]),
                "online_audit_wall": online_row.get("ended_wall"),
                "online_end_wall": receipt["end_to_end_wall"], "online_end_cpu": receipt["end_to_end_cpu"],
                "online_steps_completed": receipt["steps_completed"], "status": receipt["status"],
                "train_l2": ratio(port_fit - fit["obs"], fit["obs"]),
                "hold_l2": ratio(port_hold - ref["obs_hold_clean"], ref["obs_hold_clean"]),
                "train_objective": train_obj, "original_residual": phys_error,
                "online_objective_replay_abs_error": replay_delta, "online_plot_replay_l2": fit_delta,
                "oracle_train_mismatch": oracle_train_floor, "oracle_hold_mismatch": oracle_hold_floor,
                "oracle_original_residual": oracle_residual, "noise_realized": realized_noise,
                **image_measures(image, ref),
            })
    identity = {}
    if all(method in saved for method in CORE[:2]):
        a, b = [saved[method][1] for method in CORE[:2]]
        astep, bstep = a["step"].tolist(), b["step"].tolist()
        common = sorted(set(astep) & set(bstep))
        identity = {
            "observation": obs_id, "init": init, "matched_audit_steps": common,
            "peak_abs_material_delta": max(
                float(np.max(abs(a["chi"][astep.index(step)] - b["chi"][bstep.index(step)])))
                for step in common
            ),
            "peak_relative_port_delta": max(
                symmetric_relative_difference(a["pred_fit"][astep.index(step)], b["pred_fit"][bstep.index(step)])
                for step in common
            ),
        }
    return rows, identity, {
        "observation": obs_id, "init": init, "independent_solves": len(checked_pred) + 1,
        "elapsed_wall": perf_counter() - started, "process_cpu": process_time() - cpu_started,
    }


def percentile_interval(group, seed=1201, draws=20000):
    families = defaultdict(list)
    for record in group:
        families[record["family"]].append(record["gain"])
    if not any(len(values) > 1 for values in families.values()):
        return None
    rng = np.random.default_rng(seed)
    samples = np.concatenate([
        rng.choice(values, size=(draws, len(values)), replace=True)
        for _, values in sorted(families.items())
    ], axis=1)
    estimates = samples.mean(axis=1)
    return [float(i) for i in np.quantile(estimates, (.025, .975))]


def summary_record(group):
    if not group:
        return None
    gains = np.array([r["gain"] for r in group])
    family_set = sorted({r["family"] for r in group})
    return {
        "n_objects": len(group), "mean": float(gains.mean()), "median": float(np.median(gains)),
        "ci95": percentile_interval(group),
        "object_range": [float(gains.min()), float(gains.max())],
        "wins": int(np.count_nonzero(gains > 1e-10)),
        "ties": int(np.count_nonzero(np.abs(gains) <= 1e-10)),
        "losses": int(np.count_nonzero(gains < -1e-10)),
        "e_mean": float(np.mean([r["control_mean"] for r in group])),
        "d_mean": float(np.mean([r["candidate_mean"] for r in group])),
        "leave_family_out": {
            family: float(np.mean([r["gain"] for r in group if r["family"] != family]))
            for family in family_set
        } if len(family_set) > 1 else {},
    }


def summarize_pairs(rows):
    summary = {}
    objects = []
    comparisons = ("e_cie1_soft", *REFERENCES)
    for init, budget in sorted({(r["init"], r["budget"]) for r in rows}):
        selected = [r for r in rows if r["init"] == init and r["budget"] == budget]
        d_states = {r["observation"]: r for r in selected if r["method"] == "d_flux_soft"}
        for control in comparisons:
            peers = {r["observation"]: r for r in selected if r["method"] == control}
            if not peers:
                continue
            if d_states.keys() != peers.keys():
                raise ValueError(f"Incomplete paired conditions for {init}, {budget}, {control}")
            ap_scopes = {"all": set(peers)}
            for aperture in ("full", "half"):
                ap_scopes[aperture] = {key for key, r in peers.items() if r["aperture"] == aperture}
                for noise in (.05, .10, .20):
                    ap_scopes[f"{aperture}_{int(noise * 100):02d}"] = {
                        key for key, r in peers.items() if r["aperture"] == aperture and r["noise"] == noise
                    }
            for scope, keys in ap_scopes.items():
                if not keys:
                    continue
                per_metric = {}
                for metric in METRICS:
                    sign = -1 if metric in HIGHER_IS_BETTER else 1
                    clusters = defaultdict(list)
                    for key in sorted(keys):
                        p, d = peers[key], d_states[key]
                        if p[metric] is not None and d[metric] is not None:
                            clusters[p["object"]].append((p["family"], p[metric], d[metric]))
                    group = []
                    for object_id, conditions in sorted(clusters.items()):
                        family = conditions[0][0]
                        control_mean = float(np.mean([p for _, p, _ in conditions]))
                        candidate_mean = float(np.mean([d for _, _, d in conditions]))
                        group.append({
                            "object": object_id, "family": family, "conditions": len(conditions),
                            "gain": sign * (control_mean - candidate_mean),
                            "control_mean": control_mean, "candidate_mean": candidate_mean,
                        })
                    per_metric[metric] = summary_record(group)
                    objects.extend(
                        dict(record, init=init, budget=budget, control=control, scope=scope, metric=metric)
                        for record in group
                    )
                summary.setdefault(init, {}).setdefault(budget, {}).setdefault(control, {})[scope] = per_metric
    return summary, objects


def write_table(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def save_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def score_jobs(jobs, workers):
    if workers == 1:
        return list(map(score_observation, jobs))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(score_observation, jobs))


def refined_ledger(data, base_data):
    with (data / "reused_observations.csv").open(newline="") as stream:
        selected = {r["case_id"] for r in csv.DictReader(stream)}
    with (base_data / "observations.csv").open(newline="") as stream:
        ledger = [view for view in csv.DictReader(stream) if view["case_id"] in selected]
    if len(ledger) != 8:
        raise ValueError("Grid sensitivity requires the eight prespecified high-contrast views")
    return ledger


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--online", type=Path, default=ROOT / "results" / "online")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--with-born", action="store_true")
    parser.add_argument("--refined", type=Path, help="score only n=36 replays using the main ledger")
    args = parser.parse_args()
    wall_start = perf_counter()
    if args.refined is not None:
        ledger = refined_ledger(args.refined, args.data)
        methods = ("e_cie1_soft", "d_flux_soft")
        jobs = [(args.refined, args.online, view, "constant", methods) for view in ledger]
    else:
        with (args.data / "observations.csv").open(newline="") as stream:
            ledger = list(csv.DictReader(stream))
        if len(ledger) != 96 or len({r["object_id"] for r in ledger}) != 16:
            raise ValueError("Frozen confirmation cohort requires 16 objects and 96 paired views")
        jobs = [(args.data, args.online, view, "constant", METHODS) for view in ledger]
        if args.with_born:
            jobs.extend(
                (args.data, args.online, view, "born", CORE)
                for view in ledger
                if view["object_id"] in ("dfi26-001", "dfi26-005", "dfi26-009", "dfi26-013")
                and float(view["noise_level_nominal"]) == .10
            )
    outputs = score_jobs(jobs, args.jobs)
    rows = [item for group, _, _ in outputs for item in group]
    identity = [item for _, item, _ in outputs if item]
    summary, objects = summarize_pairs(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "metrics.csv", rows)
    write_table(args.output / "object_pairs.csv", objects)
    save_json(args.output / "paired_summary.json", summary)
    save_json(args.output / "coordinate_identity.json", identity)
    save_json(args.output / "replay.json", {
        "rows": len(rows), "observations": len(ledger), "score_tasks": len(jobs),
        "worker_processes": args.jobs,
        "max_online_objective_abs_error": max(r["online_objective_replay_abs_error"]
                                               for r in rows if r["online_objective_replay_abs_error"] is not None),
        "max_online_complex_relative_error": max(r["online_plot_replay_l2"]
                                                  for r in rows if r["online_plot_replay_l2"] is not None),
        "max_original_state_residual": max(r["original_residual"] for r in rows),
        "wall_seconds": perf_counter() - wall_start,
        "summed_worker_process_seconds": sum(cost["process_cpu"] for _, _, cost in outputs),
        "cost": [cost for _, _, cost in outputs],
    })
    print(f"{len(rows)} scored material/port endpoints for {len(jobs)} observation/initialization pairs")


if __name__ == "__main__":
    main()
