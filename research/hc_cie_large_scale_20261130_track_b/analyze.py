"""Summarize independent materials and render the sealed single-frequency results."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from run_inversion import PRIMARY, write_json
from score import metrics, csv_rows
from inputs import HERE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from scipy.spatial import ConvexHull, distance
from scipy.stats import binomtest
import numpy as np

LABELS = dict(soft="Soft-CIE", vl="Global VL-CIE", fbe="FBE-CIE",
              b1="B1 · DDM-VL-CIE", b2="B2 · VE-VL-CIE")
METHOD_COLORS = dict(soft="#433f84", vl="#265d85", fbe="#697582", b1="#a54922", b2="#167b70")
TIERS = (4, 6, 8)
FIELDS = ("rel_l2", "int_l2", "bg_l2", "iou", "train_res", "raw_clean_error", "held_tx_error",
          "held_tx_rx_error", "cpu_s", "wall_s", "fft_2d", "updates", "eligible_candidates",
          "selected_wall_s")


def read_metrics(path):
    with path.open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    numbers = set(FIELDS) | {"electrical", "side", "noise_level", "chi_peak", "phi",
                             "grid_gap", "coarse_truth_train_res", "peak_pred", "cap_wall_s"}
    for row in all_rows:
        for key in numbers & row.keys():
            if row[key]:
                row[key] = float(row[key])
        row["high_quality"] = row["high_quality"] == "True"
        if "held_state_qualified" in row:
            row["held_state_qualified"] = row["held_state_qualified"] == "True"
        if "qualified_third_phase" in row:
            row["qualified_third_phase"] = row["qualified_third_phase"] == "True"
    return all_rows


def groups_by_key(rows, fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[f] for f in fields)].append(row)
    return out


def summarize(rows):
    objects = groups_by_key(rows, ("object_id", "method"))
    obj = {}
    for key, obs in objects.items():
        if len(obs) != 2 or sorted(r["noise_level"] for r in obs) != [.05, .10]:
            raise ValueError(f"Paired object does not have both noise levels {key}")
        obj[key] = dict(method=key[1], object_id=key[0], electrical=obs[0]["electrical"],
                        chi_peak=obs[0]["chi_peak"], family=obs[0]["family"],
                        stable=all(r["high_quality"] for r in obs),
                        n05=next(r["high_quality"] for r in obs if r["noise_level"] == .05),
                        n10=next(r["high_quality"] for r in obs if r["noise_level"] == .10),
                        **{f: float(np.mean([r[f] for r in obs])) for f in FIELDS
                           if all(isinstance(r.get(f), (float, int)) for r in obs)})
    summaries, comparisons = [], []
    for tier in (*TIERS, "all"):
        selection = [v for v in obj.values() if tier == "all" or v["electrical"] == tier]
        for method in PRIMARY:
            group = [s for s in selection if s["method"] == method]
            n = len(group)
            total = sum(p["stable"] for p in group)
            if not n:
                continue
            summaries.append(dict(electrical=tier, method=method, n=n, stable=total,
                                  n05=sum(r["n05"] for r in group), n10=sum(r["n10"] for r in group),
                                  exact_one_sided95_hi=float(
                                      binomtest(total, n, alternative="less").proportion_ci(.95).high),
                                  **{f"median_{p}": float(np.median([r[p] for r in group]))
                                     for p in FIELDS if all(p in r for r in group)}))
        baselines = {arm: [r for r in selection if r["method"] == arm] for arm in PRIMARY[:3]}
        if not all(baselines.values()):
            continue
        strongest = min(baselines, key=lambda arm: np.median([r["rel_l2"] for r in baselines[arm]]))
        for arm in ("b1", "b2"):
            arm_group = sorted([r for r in selection if r["method"] == arm], key=lambda r: r["object_id"])
            for reference in PRIMARY[:3]:
                lookup = {r["object_id"]: r for r in baselines[reference]}
                pairs = [(r, lookup[r["object_id"]]) for r in arm_group]
                delta = np.array([a["rel_l2"] - b["rel_l2"] for a, b in pairs])
                wins, losses = int(np.sum(delta < -1e-10)), int(np.sum(delta > 1e-10))
                p = binomtest(wins, wins + losses, alternative="two-sided").pvalue if wins + losses else 1.
                exclusive = [a["object_id"] for a, _ in pairs if a["stable"] and
                             not any(obj[a["object_id"], m]["stable"] for m in PRIMARY[:3])]
                joint = sum(a["int_l2"] < b["int_l2"] and a["bg_l2"] < b["bg_l2"] for a, b in pairs)
                med_delta = float(np.median(delta))
                comparisons.append(dict(electrical=tier, arm=arm, reference=reference,
                                        strongest_global=(reference == strongest), n=len(pairs),
                                        delta_l2=med_delta, wins=wins, losses=losses,
                                        int_bg_joint_wins=joint, p_exact_sign=float(p),
                                        exclusive_stable=exclusive,
                                        half_trigger=(tier != "all" and reference == strongest and
                                                      len(exclusive) >= 2 and med_delta <= -.10)))
    return obj, summaries, comparisons


def cpu_prefix(rows, runs, data):
    score_rows = []
    for _, obs in groups_by_key(rows, ("object_id", "noise_level")).items():
        cap = min(float(r["cpu_s"]) for r in obs)
        object_id = obs[0]["object_id"]
        with np.load(data / "truth" / f"{object_id}.npz", allow_pickle=False) as archive:
            true = archive["material"]
        for row in obs:
            stem = row["observation"] + "_" + row["method"]
            log = json.loads((runs / f"{stem}.json").read_text(encoding="utf8"))
            paid = [q for q in log["history"] if q["kind"] == "original_audit" and q["qualified"]
                    and q["cpu_s"] <= cap]
            chosen = min(paid, key=lambda q: q["phi"])
            with np.load(runs / f"{stem}.npz", allow_pickle=False) as archive:
                m = archive["candidates"][chosen["candidate"]]
            score_rows.append(dict(object_id=object_id, method=row["method"],
                                   electrical=row["electrical"], chi_peak=row["chi_peak"],
                                   family=row["family"], noise_level=row["noise_level"],
                                   CPU_cap_s=cap, CPU_candidate_s=chosen["cpu_s"], phi=chosen["phi"],
                                   train_res=chosen["train_res"], **metrics(m, true)))
    return score_rows


def get_extents(obj, data):
    extents = []
    for row in obj.values():
        if row["method"] != PRIMARY[0]:
            continue
        object_id, s = row["object_id"], row["electrical"]
        with np.load(data / "truth" / f"{object_id}.npz", allow_pickle=False) as d:
            truth = d["material"]
        n = int(round(len(truth)**.5))
        cells = np.argwhere(truth.reshape(n, n) > .5 * np.max(truth))
        hull = cells[ConvexHull(cells).vertices]
        extents.append(dict(object_id=object_id, electrical=s, family=row["family"],
                            chi_peak=row["chi_peak"], support_halfpeak_fraction=len(cells) / n**2,
                            support_halfpeak_diameter_lambda=float(np.max(distance.pdist(hull)) * s/n)))
    return extents


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#192635",
                         "text.color": "#192635", "axes.titleweight": "bold",
                         "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def save_both(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.12)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=.12, dpi=210)
    plt.close(fig)


def phase_panel(objects, out):
    fig, axs = plt.subplots(1, 5, figsize=(12.9, 3.2), layout="constrained", sharey=True)
    cuts = (2.5, 3.35, 4.20, 5.01)
    heat_rows = []
    colors = plt.get_cmap("YlGnBu").copy()
    colors.set_bad("#eceef1")
    for ax, method in zip(axs, PRIMARY, strict=True):
        rates = np.full((3, 3), np.nan)
        for i, (lower, upper) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
            for j, tier in enumerate(TIERS):
                tests = [r for r in objects.values() if r["method"] == method
                         and r["electrical"] == tier and lower <= r["chi_peak"] < upper]
                n, ok = len(tests), sum(r["stable"] for r in tests)
                heat_rows.append(dict(method=method, electrical=tier, chi_lower=lower, chi_upper=upper,
                                      passing_both_noise_levels=ok, independent_materials=n))
                if n:
                    rates[i, j] = ok / n
                ax.text(j, i, f"{ok}/{n}" if n else "·", ha="center", va="center",
                        color="#ffffff" if n and rates[i, j] > .55 else "#192635", fontweight="bold")
        im = ax.imshow(rates, origin="lower", cmap=colors, vmin=0, vmax=1, interpolation="none")
        ax.set_title(LABELS[method], fontsize=10.1)
        ax.set_xticks(range(3), ["4", "6", "8"])
        ax.set_xlabel(r"ROI width $L/\lambda$")
        ax.set_yticks(range(3), ["2.5–3.34", "3.35–4.19", "4.20–5.0"])
        ax.grid(color="#ffffff", which="minor", linewidth=1)
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axs[0].set_ylabel(r"Peak contrast $\chi_{\max}$")
    fig.colorbar(im, ax=axs, shrink=.82, label="Stable success fraction", ticks=[0,.5,1])
    fig.suptitle("Single-frequency recovery at both noise levels (5% and 10%)", x=.04, ha="left",
                 fontsize=14, weight="bold")
    save_both(fig, out / "phase_boundary")
    return heat_rows


def performance_panel(summaries, out):
    _, axs = plt.subplots(1, 4, figsize=(12.8, 3.28), layout="constrained")
    specs = [("rel_l2", "Material relative L2"), ("iou", "Half-peak IoU"),
             ("train_res", "Original-port relative L2"), ("cpu_s", "Online CPU seconds")]
    for ax, (key, title) in zip(axs, specs, strict=True):
        for method in PRIMARY:
            values = [r for r in summaries if r["method"] == method and r["electrical"] in TIERS]
            ax.plot([r["electrical"] for r in values], [r[f"median_{key}"] for r in values],
                    "o-", label=LABELS[method], color=METHOD_COLORS[method], lw=1.8, ms=4)
        ax.set_title(title, fontsize=10.1)
        ax.set_xlabel(r"ROI width $L/\lambda$")
        ax.set_xticks(TIERS)
        ax.grid(True, alpha=.22, lw=.5)
    axs[0].axhline(.5, lw=.75, c="#9e9e9e", ls="--")
    axs[1].axhline(.7, lw=.75, c="#9e9e9e", ls="--")
    axs[1].set_ylim(-.02, 1)
    fig = axs[0].figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="outside upper center", fontsize=8.5, frameon=False)
    save_both(fig, out / "accuracy_and_cost")


def images(rows, runs, data, target, page_title):
    panel = groups_by_key(rows, ("object_id", "noise_level"))
    n_rows = len(panel)
    fig, axs = plt.subplots(n_rows, 6, squeeze=False, figsize=(12.5, 1.93*n_rows + .9),
                            layout="constrained")
    scale = Normalize(0, 6)
    for i, ((name, noise), entries) in enumerate(panel.items()):
        byarm = {r["method"]: r for r in entries}
        base = entries[0]
        width = base["electrical"] / 2
        side = int(base["side"])
        area = [-width, width, -width, width]
        with np.load(data / "truth" / f"{name}.npz", allow_pickle=False) as arch:
            truth = arch["material"].reshape(side, side)
        for j, method in enumerate(("truth", *PRIMARY)):
            ax = axs[i, j]
            if method == "truth":
                picture = truth
                xlabel = f"{name} · {2*width:.0f}λ · {noise:.0%} noise"
                title = "Truth"
            else:
                row = byarm[method]
                with np.load(runs / f'{row["observation"]}_{method}.npz', allow_pickle=False) as arch:
                    picture = arch["material"].reshape(side, side)
                xlabel = f'L2 {row["rel_l2"]:.3f}   IoU {row["iou"]:.3f}'
                title = LABELS[method]
            im = ax.imshow(picture, cmap="viridis", norm=scale, interpolation="nearest",
                           origin="lower", extent=area)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(xlabel, fontsize=8.3, labelpad=3)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10)
    bar = fig.colorbar(im, ax=axs, shrink=.89, ticks=[0, 2, 4, 6], pad=.014, aspect=28)
    bar.set_label(r"Contrast $\chi$")
    fig.suptitle(page_title, x=.02, ha="left", fontsize=14, weight="bold")
    if isinstance(target, PdfPages):
        target.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    else:
        save_both(fig, target)


def render(rows, runs, data, destination, obj, summaries):
    destination.mkdir(parents=True, exist_ok=True)
    style()
    heat = phase_panel(obj, destination)
    performance_panel(summaries, destination)
    names = sorted({r["object_id"] for r in rows})
    groups = groups_by_key(rows, ("object_id", "noise_level"))
    with PdfPages(destination / "material_atlas.pdf") as archive:
        for noise in (.05, .10):
            for i in range(0, len(names), 4):
                section = [r for name in names[i:i+4] for r in groups[name, noise]]
                images(section, runs, data, archive,
                       f"Single-frequency blind reconstructions · {noise:.0%} noise")
    basel = lambda a: min(obj[a, arm]["rel_l2"] for arm in PRIMARY[:3])
    best = min(names, key=lambda name: min(obj[name, m]["rel_l2"] for m in PRIMARY[3:]) - basel(name))
    ring = min((a for a in names if "annulus" in obj[a, "soft"]["family"] and a != best),
               key=lambda a: obj[a, "soft"]["rel_l2"], default=names[0])
    large = max((a for a in names if a not in (best, ring) and obj[a, "soft"]["electrical"] == 8),
                key=lambda a: obj[a, "soft"]["chi_peak"], default=names[-1])
    examples = [r for a, n in ((best, .05), (ring, .05), (large, .10)) for r in groups[a, n]]
    images(examples, runs, data, destination / "same_color_examples",
           "Same contrast scale · selected blind cases")
    csv_rows(destination / "phase_cells.csv", heat)
    return dict(best_paired_material_delta=best, annulus=ring, high_contrast_8lambda=large)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    rows = read_metrics(args.csv)
    obj, summaries, comparisons = summarize(rows)
    common_cpu = cpu_prefix(rows, args.runs, args.data)
    _, cpu_summaries, cpu_comparisons = summarize(common_cpu)
    args.output.mkdir(parents=True, exist_ok=True)
    extents = get_extents(obj, args.data)
    csv_rows(args.output / "object_scores.csv", list(obj.values()))
    csv_rows(args.output / "object_extents.csv", extents)
    csv_rows(args.output / "common_cpu_scores.csv", common_cpu)
    examples = render(rows, args.runs, args.data, args.figures, obj, summaries)
    costs = dict(total_cpu_s=sum(r["cpu_s"] for r in rows), sum_run_wall_s=sum(r["wall_s"] for r in rows),
                 total_fft_2d=int(sum(r["fft_2d"] for r in rows)),
                 held_state_qualified=sum(r.get("held_state_qualified", False) for r in rows),
                 arm_runs=len(rows), original_qualified_candidates=int(sum(r["eligible_candidates"] for r in rows)),
                 selected_zero=sum(int(r["candidate"]) == 0 for r in rows))
    result = dict(phase=summaries, comparisons=comparisons, common_cpu_phase=cpu_summaries,
                  common_cpu_comparisons=cpu_comparisons, examples=examples, costs=costs,
                  half_trigger=any(r["half_trigger"] for r in comparisons))
    write_json(args.output / "summary.json", result)
    print(json.dumps(costs), flush=True)


if __name__ == "__main__":
    main()
