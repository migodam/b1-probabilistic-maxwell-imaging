"""Post-hoc paired eta sensitivity and phase information checks on the archived cases."""

import csv
import json
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from basin_run import ETA, PRIOR, ROOT, PortView, load_observation, phase_metric, run_transformed
from basin_score import MATERIAL_LIMIT, ORIGINAL_LIMIT, continuous


PROBES = (.02, .15)


def main():
    output = ROOT / "basin" / "diagnostic"
    output.mkdir(exist_ok=True)
    start, cpu = perf_counter(), process_time()
    summaries = {}
    with threadpool_limits(limits=1):
        for label in ("slab", "cylinder"):
            op, observed = load_observation(label)
            view = PortView(label, observed)
            metric = phase_metric(view)
            gap = -2 * view.total_data
            target = view.total_data / view.scale
            gauge = dict(angle_rad=float(np.pi),
                         flow_vector_norm=float(np.linalg.norm(metric.residual(-target))),
                         original_scatter_relative=float(
                             np.linalg.norm(gap) / np.linalg.norm(view.scattered(observed))))
            scores = ROOT / "basin" / label / "200ms" / "metrics.csv"
            with scores.open() as f:
                logged = list(csv.DictReader(f))
            finished = {(int(row["i"]), int(row["j"])): row["success"] == "True"
                        for row in logged if row["method"] == "phase_flow"}
            with np.load(PRIOR / label / "observation.npz", allow_pickle=False) as f:
                truth, volume = f["truth"], np.sqrt(f["volume"])
            successes = {str(eta): [] for eta in PROBES}
            rows = []
            for i, x in enumerate(np.linspace(0., op.upper[0], 13)):
                for j, y in enumerate(np.linspace(0., op.upper[1], 13)):
                    seed = np.array([x, y])
                    initial, _ = op.forward(seed)
                    amplitude = abs(view.total(initial) / view.scale)
                    rows.append(dict(i=i, j=j, eta=ETA, dark_nodes=int(np.sum(amplitude < ETA)),
                                     min_to_source_median=float(amplitude.min()),
                                     success=finished[i, j]))
                    order = PROBES if (i+j) % 2 else PROBES[::-1]
                    for eta in order:
                        history, cost = run_transformed(op, observed, view, seed,
                                                        "phase_flow", .20, 200, eta)
                        paid = history[history[:, 0] <= .20]
                        if not len(paid):
                            trial = np.full(5, np.nan)
                        else:
                            trial = paid[np.argmin(paid[:, 2])]
                        point = trial[3:5]
                        e_m = np.linalg.norm((point-truth)*volume) / np.linalg.norm(truth*volume)
                        scatter_err = (np.linalg.norm(continuous(label, point)-observed)
                                       / np.linalg.norm(observed) if len(paid) else np.nan)
                        ok = bool(e_m <= MATERIAL_LIMIT and max(trial[2], scatter_err) <= ORIGINAL_LIMIT)
                        if ok:
                            successes[str(eta)].append((i, j))
                        rows.append(dict(i=i, j=j, eta=eta, dark_nodes=int(np.sum(amplitude < eta)),
                                         min_to_source_median=float(amplitude.min()), success=ok,
                                         selected_x=point[0], selected_y=point[1], material_l2=e_m,
                                         original_fit=scatter_err, wall_s=cost["wall"], cpu_s=cost["cpu"],
                                         forward_solves=cost["forward_solves"], line_trials=cost["line_trials"],
                                         tangent_solves=cost["tangent_solves"]))
            dark = [row for row in rows if row["eta"] == ETA and row["dark_nodes"]]
            clear = [row for row in rows if row["eta"] == ETA and not row["dark_nodes"]]
            seen = abs(target)
            main_wins = {idx for idx, ok in finished.items() if ok}
            alt = {eta: dict(strict=len(loc), gained=len(set(loc)-main_wins),
                             lost=len(main_wins-set(loc))) for eta, loc in successes.items()}
            summaries[label] = dict(
                observed_min_normalized=float(seen.min()),
                observed_dark_nodes=int(np.sum(seen < ETA)), observed_nodes=int(seen.size),
                original_main_success=sum(finished.values()), alternate_eta=alt, phase_invariance=gauge,
                starts_with_dark_node=dict(total=len(dark), strict=sum(r["success"] for r in dark)),
                starts_without_dark_node=dict(total=len(clear), strict=sum(r["success"] for r in clear)),
                active_sensitivity_cpu_s=sum(r.get("cpu_s", 0.) for r in rows),
                active_sensitivity_wall_s=sum(r.get("wall_s", 0.) for r in rows),
                active_sensitivity_forward=sum(r.get("forward_solves", 0) for r in rows),
                active_sensitivity_tangent=sum(r.get("tangent_solves", 0) for r in rows))
            fields = list(dict.fromkeys(key for r in rows for key in r))
            with (output / f"{label}.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            print(label, summaries[label], flush=True)
    (output / "summary.json").write_text(json.dumps(dict(
        cases=summaries, elapsed_wall_s=perf_counter()-start, elapsed_cpu_s=process_time()-cpu),
        indent=2) + "\n")


if __name__ == "__main__":
    main()
