"""Independent continuous-port scoring of sealed original VIE candidates."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from basin_run import ARMS, BUDGETS, PRIOR, ROOT
from analytic import cylinder_reference, slab_reference


MATERIAL_LIMIT = 1e-5
ORIGINAL_LIMIT = 1e-7
TITLES = ("DBIM", "Direct Rytov", "Phase-Flow → DBIM")
COLORS = ("#dcdfe3", "#195c79", "#e69f46", "#b15e73")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def continuous(label, point):
    if label == "slab":
        return slab_reference(point, 2 * np.pi, [0., .40, .68], [0., .73, 1.21])
    return cylinder_reference(point, 2 * np.pi, [0., .42, .70], 1.42, np.arange(15))


def score(label, budget, source, observations):
    start, cpu_start = perf_counter(), process_time()
    ledger = json.loads((source / "costs.json").read_text())
    err_norm = np.linalg.norm(observations["data"])
    truth = observations["truth"]
    volume = observations["volume"]
    scale = np.sqrt(volume)
    target_norm = np.linalg.norm(truth * scale)
    np.testing.assert_array_equal(continuous(label, truth), observations["data"])
    indexed = {}
    with np.load(source / "audits.npz", allow_pickle=False) as traces:
        for raw in ledger["rows"]:
            idx = raw["i"], raw["j"]
            arm = raw["method"]
            trace = traces[raw["key"]]
            assert np.all(np.diff(trace[:, :2], axis=0) >= 0)
            within = trace[trace[:, 0] <= ledger["cap"]]
            if not len(within):
                indexed[arm, *idx] = dict(i=idx[0], j=idx[1], method=arm,
                                           seed_x=raw["seed"][0], seed_y=raw["seed"][1],
                                           outcome=0, success=False, native_success=False)
                continue
            row = within[np.argmin(within[:, 2])]
            point = row[3:5]
            material = np.linalg.norm((point - truth) * scale) / target_norm
            continuous_error = np.linalg.norm(continuous(label, point) - observations["data"]) / err_norm
            raw_terminal = np.array(raw["terminal"])
            terminal_error = float(np.linalg.norm((raw_terminal - truth) * scale) / target_norm)
            native = bool(material <= MATERIAL_LIMIT and row[2] <= ORIGINAL_LIMIT)
            success = bool(native and continuous_error <= ORIGINAL_LIMIT)
            outcome = 1 if success else 2 if row[2] <= ORIGINAL_LIMIT else 3
            indexed[arm, *idx] = dict(i=idx[0], j=idx[1], method=arm,
                seed_x=raw["seed"][0], seed_y=raw["seed"][1], selected_x=row[3], selected_y=row[4],
                paid_original_fit=row[2], continuum_original_fit=continuous_error,
                material_relative_l2=material,
                interior_rms=float(np.linalg.norm((point - truth) * scale) / np.sqrt(volume.sum())),
                selected_wall_s=row[0], selected_cpu_s=row[1], selected_stage=int(row[5]),
                raw_terminal_x=raw_terminal[0], raw_terminal_y=raw_terminal[1],
                raw_terminal_material_l2=terminal_error, terminal_stop=raw["stop"],
                n_audits_on_time=len(within), n_audits_late=len(trace) - len(within),
                native_success=native, success=success, outcome=outcome)
    assert len(indexed) == 3 * 169
    rows = list(indexed.values())
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (source / "metrics.csv").open("w") as out:
        table = csv.DictWriter(out, fieldnames=columns)
        table.writeheader()
        table.writerows(rows)

    result = dict(label=label, budget=budget, arm={}, effects={})
    for arm in ARMS:
        raw = [item for item in ledger["rows"] if item["method"] == arm]
        paid = [row for row in rows if row["method"] == arm and row["outcome"] != 0]
        stop_counts = {reason: sum(item["stop"] == reason for item in raw)
                       for reason in sorted({item["stop"] for item in raw})}
        values = lambda key: [row[key] for row in paid]
        result["arm"][arm] = dict(
            runs=len(raw), on_time_endpoints=len(paid), strict_success=sum(values("success")),
            native_success=sum(values("native_success")),
            native_pass_continuum_fail=sum(r["native_success"] and not r["success"] for r in paid),
            exact_seed_success=sum(row["success"] and np.array_equal(
                [row["seed_x"], row["seed_y"]], truth) for row in paid),
            median_material_relative_l2=float(np.median(values("material_relative_l2"))),
            median_original_fit=float(np.median(values("paid_original_fit"))),
            max_abs_native_continuum_error=float(np.max(np.abs(
                np.asarray(values("continuum_original_fit")) - values("paid_original_fit")))),
            median_wall_s=float(np.median([row["wall"] for row in raw])),
            median_cpu_s=float(np.median([row["cpu"] for row in raw])),
            wall_s=float(sum(row["wall"] for row in raw)),
            cpu_s=float(sum(row["cpu"] for row in raw)),
            forward_solves=sum(row["forward_solves"] for row in raw),
            tangent_solves=sum(row["tangent_solves"] for row in raw),
            line_trials=sum(row["line_trials"] for row in raw),
            late_audits=sum(values("n_audits_late")),
            rytov_floor_hits=sum(row.get("floor_hits", 0) for row in raw),
            stops=stop_counts,
            phaseflow_started_anneal=sum(row.get("stage_tried", {}).get("anneal", 0) > 0 for row in raw),
            phaseflow_started_polish=sum(row.get("stage_tried", {}).get("original", 0) > 0 for row in raw),
            success_by_audit_stage={stage: sum(r["success"] and r["selected_stage"] == stage
                                               for r in paid) for stage in range(4)},
        )
    for method in ("phase_flow", "rytov"):
        successes = {key[1:] for key, val in indexed.items() if key[0] == method and val["success"]}
        reference = {key[1:] for key, val in indexed.items() if key[0] == "dbim" and val["success"]}
        wins, losses = successes - reference, reference - successes
        p = binomtest(len(wins), len(wins) + len(losses)).pvalue if wins or losses else 1.
        result["effects"][method] = dict(net_gain=len(wins) - len(losses), gain=len(wins),
                                           loss=len(losses), paired_grid_p=float(p),
                                           gained_starts=sorted(wins), lost_starts=sorted(losses))
    result["scoring_cost"] = dict(cpu=process_time() - cpu_start, wall=perf_counter() - start)
    write_json(source / "summary.json", result)
    return indexed, result


def plot_basins(label, results, dataset, folder):
    upper = dataset["degrees"]
    truth = dataset["truth"]
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.1), sharex=True, sharey=True,
                             layout="constrained")
    for index, budget in enumerate(BUDGETS):
        scored = results[budget]
        for j, (title, arm) in enumerate(zip(TITLES, ARMS, strict=True)):
            ax = axes[index, j]
            values = np.array([[scored[arm, r, c]["outcome"] for c in range(13)]
                               for r in range(13)])
            half = upper / 24
            extent = (-half[0], upper[0] + half[0], -half[1], upper[1] + half[1])
            ax.imshow(values.T, origin="lower", extent=extent, interpolation="nearest",
                      cmap=ListedColormap(COLORS), vmin=-.5, vmax=3.5)
            ax.scatter([truth[0]], [truth[1]], s=48, marker="+", color="#161918", lw=1.55)
            ax.set_title(f"{title} · {(values == 1).sum()}/169")
            if j == 0:
                ax.set_ylabel(f"{budget}\nInitial χ₂")
            if index == 1:
                ax.set_xlabel("Initial χ₁")
    fig.suptitle(f"{label.capitalize()} · paired original-field and material basin", fontsize=15)
    axes[1, 1].legend(handles=[
        Patch(color=COLORS[i], label=name) for i, name in enumerate(
            ("No on-time audit", "Strict success", "Field only", "Failed"))],
        loc="upper center", bbox_to_anchor=(.5, -.29), ncols=4, frameon=False,
        fontsize="small",
    )
    fig.savefig(folder / "basin_wall.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def material_image(label, values):
    if label == "slab":
        x = np.linspace(-.2, 1.41, 230)
        arr = values[0] * ((x >= 0.) & (x < .73)) + values[1] * ((x >= .73) & (x < 1.21))
        return np.broadcast_to(arr, (130, x.size)), (-.2, 1.41, -.45, .45)
    x = np.linspace(-.82, .82, 193)
    rad = np.hypot(x[:, None], x)
    arr = values[0] * (rad < .42) + values[1] * ((rad >= .42) & (rad < .70))
    return arr, (-.82, .82, -.82, .82)


def plot_materials(label, scored, result, dataset, folder):
    effect = result["effects"]["phase_flow"]
    examples = [("Air", (0, 0))]
    for name, key in (("Flow gains", "gained_starts"), ("Flow loses", "lost_starts")):
        if effect[key]:
            examples.append((name, tuple(effect[key][0])))
    if len(examples) < 3:
        examples.append(("Far start", (9, 3)))
    fig, axes = plt.subplots(len(examples), 4, figsize=(10.5, 2.45 * len(examples)),
                             layout="constrained")
    for k, (name, idx) in enumerate(examples):
        base = scored["dbim", *idx]
        truth = dataset["truth"]
        columns = [("Reference", truth, "")] + [
            (title, [row.get("selected_x", np.nan), row.get("selected_y", np.nan)],
             f"χ L2 {row.get('material_relative_l2', np.nan):.3g} · field "
             f"{row.get('continuum_original_fit', np.nan):.3g}")
            for title, arm in zip(TITLES, ARMS, strict=True)
            for row in (scored[arm, *idx],)]
        for j, (title, values, label_detail) in enumerate(columns):
            ax = axes[k, j]
            arr, extent = material_image(label, values)
            im = ax.imshow(arr, origin="lower", extent=extent, cmap="viridis",
                           vmin=0, vmax=max(dataset["degrees"]), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0:
                ax.set_title(title, fontsize=11)
            ax.set_xlabel(label_detail, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{name}\n({base['seed_x']:.3g}, {base['seed_y']:.3g})", fontsize=9)
    fig.colorbar(im, ax=axes, label="Dielectric contrast χ = εᵣ − 1", fraction=.027)
    fig.suptitle(f"{label.capitalize()} · on-time selected materials at 900 ms", fontsize=14)
    fig.savefig(folder / "same_scale_materials.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "basin")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    report = {}
    with threadpool_limits(limits=1):
        for label in ("slab", "cylinder"):
            report[label] = {}
            path = args.source / label
            with np.load(PRIOR / label / "observation.npz", allow_pickle=False) as archive:
                dataset = {key: archive[key] for key in ("truth", "data", "volume", "degrees")}
            all_rows = {}
            for budget in BUDGETS:
                rows, result = score(label, budget, path / budget, dataset)
                all_rows[budget] = rows
                report[label][budget] = result
                print(label, budget, {a: result["arm"][a]["strict_success"] for a in ARMS}, flush=True)
            if not args.no_figures:
                start, cpu_start = perf_counter(), process_time()
                plot_basins(label, all_rows, dataset, path)
                plot_materials(label, all_rows["900ms"], report[label]["900ms"], dataset, path)
                report[label]["figure_cost"] = dict(cpu=process_time() - cpu_start,
                                                    wall=perf_counter() - start)
    effect = {case: [report[case][budget]["effects"]["phase_flow"] for budget in BUDGETS]
              for case in report}
    report["effect_gate_pass"] = (
        any(all(r["net_gain"] >= 9 and r["paired_grid_p"] <= .05 for r in pair)
            for pair in effect.values())
        and all(r["net_gain"] > -9 for pair in effect.values() for r in pair)
    )
    write_json(args.source / "SUMMARY.json", report)


if __name__ == "__main__":
    main()
