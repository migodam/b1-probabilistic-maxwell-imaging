"""After the whole prediction matrix is sealed, score target and independent complex fields."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import time

from acquire import HERE, LAYOUTS, N_TX, RADIUS_CONTROL
from invert import METHODS, endpoint_path, jobs, manifest_rows, use_long_case
from baselines import corrected, one_mechanism
from physics import legacy, operators, save_json, save_npz
from score import shared_green, summarize_field
import numpy as np
from scipy.stats import binomtest, spearmanr

METRICS = ("l2", "inside", "background", "iou", "heldout", "heldout_clean")


def score_condition(out, row, obs, cap):
    t0, c0 = time.perf_counter(), time.process_time()
    case_id = obs["id"]
    one_mechanism.ROOT = out
    with np.load(out / "offline" / f"{row['name']}.npz", allow_pickle=False) as stored:
        truth = {k:stored[k] for k in ("m", "Y_clean_held", "tx_held", "rx_held")}
        truth["Y_held"] = stored[f"Y_held_{obs['nominal_noise_pct']:02d}"]
    public, case = one_mechanism.load(case_id)
    held_ops = operators(case["side"], case["band_ghz"], truth["tx_held"], truth["rx_held"])
    held_ops["E"] /= np.sqrt(N_TX)
    model = legacy.PaperModel(public, case, legacy.Clock(1e8))
    held = legacy.PaperModel(held_ops, case, legacy.Clock(1e8))
    model._G = held._G = shared_green(case["side"], float(public["k"]), float(public["radius"]))
    rows = []
    for method in METHODS:
        endpoint = endpoint_path(out, case_id, method, cap)
        with np.load(endpoint, allow_pickle=False) as data:
            raw = data["material"]
        receipt = json.loads(endpoint.with_suffix(".json").read_text())
        common = dict(id=case_id, shape_case=row["name"], object=row["object"], contrast=row["condition"],
                      layout=obs["layout"], noise_pct=obs["nominal_noise_pct"], absolute_sigma=obs["absolute_sigma"],
                      actual_noise_rel=obs["actual_noise_rel"], cap=cap, method=method)
        if method == "soft":
            stages = receipt["trace"]
            selected_updates = stages[receipt["winner_checkpoint"]]["step"]
            terminal_updates = stages[-1]["step"]
        else:
            selected_updates = terminal_updates = len(receipt["history"])
        metrics, train, field = summarize_field(model, public, raw, truth, held)
        rows.append(dict(**common, version="raw", selected_updates=selected_updates, terminal_updates=terminal_updates,
                         fit_cpu_s=receipt["elapsed_cpu"], fit_wall_s=receipt["elapsed_wall"],
                         correction_cpu_s=0., correction_wall_s=0., **metrics))
        fields = dict(raw_train=train, raw_held=field)
        if cap == 500:
            light, correction = corrected(model, public["Y"], raw)
            metrics, train, field = summarize_field(model, public, light, truth, held)
            rows.append(dict(**common, version="light", selected_updates=selected_updates,
                             terminal_updates=terminal_updates, fit_cpu_s=receipt["elapsed_cpu"],
                             fit_wall_s=receipt["elapsed_wall"], correction_cpu_s=correction["cpu"],
                             correction_wall_s=correction["wall"], **metrics))
            fields.update(light_material=light, light_train=train, light_held=field)
            save_json(out / "corrector" / method / f"{case_id}.json", correction)
        save_npz(out / f"fields_{cap}" / method / f"{case_id}.npz", **fields)
    work = dict(id=case_id, cap=cap, cpu_s=time.process_time()-c0, wall_s=time.perf_counter()-t0,
                original_state=dict(model.clock.counts), held_state=dict(held.clock.counts))
    return rows, work


def matched_statistics(values):
    x = np.asarray(list(values), dtype=float)
    wins, losses = int((x > 1e-10).sum()), int((x < -1e-10).sum())
    p = float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.
    sample = np.random.default_rng(2026113002).choice(x, (10000, len(x)))
    return dict(n=len(x), wins=wins, losses=losses, ties=int(len(x)-wins-losses),
                median=float(np.median(x)), mean=float(x.mean()), sign_p_two_sided=p,
                median_ci95=np.quantile(np.median(sample, axis=1), [.025, .975]).tolist())


def summarize(rows, geometry):
    matched = {}
    for row in rows:
        key = (row['shape_case'], row['noise_pct'], row['method'], row['cap'], row['version'])
        matched.setdefault(key, {})[row["layout"]] = row
    groups = {}
    for (case, noise, method, cap, version), arms in matched.items():
        base = arms["continuous"]
        family = "austria" if base["object"] == "austria" else "srap"
        bands = ("all", f"noise_{noise}", f"chi_{base['contrast']}", f"chi_{base['contrast']}_noise_{noise}")
        pairs = [(arm, "continuous") for arm in arms if arm != "continuous"]
        pairs += [(arm, "interleaved") for arm in arms if arm not in {"continuous", "interleaved"}]
        if RADIUS_CONTROL in arms:
            pairs += [("asymmetric", RADIUS_CONTROL)]
        for active, control in pairs:
            a, b = arms[active], arms[control]
            for metric in METRICS:
                sign = -1. if metric == "iou" else 1.
                delta = sign * (b[metric]-a[metric])
                rel = delta/max(abs(b[metric]), 1e-12) if metric != "iou" else delta
                for band in bands:
                    group = (family, str(cap), version, method, f"{active}_vs_{control}", band, metric)
                    groups.setdefault(group, {}).setdefault(base["object"], []).append((delta, rel))
    stats_rows = []
    for g, values in sorted(groups.items()):
        per_object = {obj:np.median(v, axis=0) for obj,v in values.items()}
        stats_rows.append(dict(family=g[0], cap=int(g[1]), version=g[2], method=g[3], pair=g[4], subset=g[5],
                               metric=g[6], independent=len(values), conditions=sum(map(len, values.values())),
                               absolute=matched_statistics(v[0] for v in per_object.values()),
                               relative=matched_statistics(v[1] for v in per_object.values()),
                               per_object={obj:v.tolist() for obj,v in per_object.items()}))
    ordering = []
    data = geometry["bands"]["6"]
    for key, arms in matched.items():
        case, pct, method, cap, _ = key
        if cap != 100:
            continue
        sv = [data[layout]["minimum_singular"] for layout in LAYOUTS]
        cov = [data[layout]["occupied"] for layout in LAYOUTS]
        for metric in ("l2", "inside", "heldout_clean"):
            vals = [-arms[layout][metric] for layout in LAYOUTS]
            resolved = len(set(vals)) > 1
            ordering.append(dict(case=case, noise=pct, method=method, metric=metric,
                                 rho_spectrum=float(spearmanr(sv, vals).statistic) if resolved else None,
                                 rho_occupied=float(spearmanr(cov, vals).statistic) if resolved else None,
                                 minimum_error_layout=LAYOUTS[int(np.argmax(vals))]))
    return stats_rows, ordering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "run")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    job_list = list(jobs(out))
    assert len(job_list) == 1616
    missing = [p for a in job_list if not (p := endpoint_path(*a)).is_file() or not p.with_suffix(".json").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} endpoints missing before opening the scoring data ({missing[0]})")
    save_json(out/"PREDICTIONS_SEALED.json", dict(files=len(job_list), methods=list(METHODS), truth_reads_before_seal=0))
    conditions = [(out, row, obs, cap) for row in manifest_rows(out) for obs in row["observations"]
                  for cap in (100, 500) if cap == 100 or use_long_case(row, obs)]
    rows, costs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(score_condition, *job) for job in conditions]
        for i, task in enumerate(as_completed(tasks), 1):
            value, receipt = task.result()
            rows.extend(value)
            costs.append(receipt)
            if i % 40 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} conditions scored", flush=True)
    rows.sort(key=lambda x: (x['id'], x['method'], x['cap'], x['version']))
    with (out/"METRICS.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pairs, ordering = summarize(rows, json.loads((out/"GEOMETRY.json").read_text()))
    save_json(out/"PAIRED.json", pairs)
    save_json(out/"GEOMETRY_TO_IMAGES.json", ordering)
    save_json(out/"SCORING_COSTS.json", costs)


if __name__ == "__main__":
    main()
