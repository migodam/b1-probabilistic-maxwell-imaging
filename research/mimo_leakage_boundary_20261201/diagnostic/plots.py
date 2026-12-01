"""Render the phase diagram, ROC, and same-scale internal material controls."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

STUDY = Path(__file__).resolve().parents[1]
INK = "#23334a"
TEAL = "#007b79"
ORANGE = "#cf562e"
BG = "#f4f7fa"


def finish(fig, target):
    fig.savefig(target, dpi=195, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def phase(metrics, out):
    grade = metrics["grade"]
    hidden = sorted([r for r in grade if r["kind"] == "hidden"], key=lambda r: r["hidden"])
    shells = [r for r in grade if r["kind"] == "shell"]
    d = sorted({r["d_m"] for r in shells})
    chi = sorted({r["chi"] for r in shells})
    by_coordinate = {(r["d_m"], r["chi"]): r for r in shells}
    phase_value = np.array([[by_coordinate[t, x]["rho_p10_p50_p90"][1] for t in d] for x in chi])

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.1), layout="constrained", gridspec_kw={"width_ratios": [1, 1.48]})
    count = np.arange(len(hidden))
    lo, mid, hi = np.transpose([r["rho_p10_p50_p90"] for r in hidden])
    left.axhline(1, color=ORANGE, lw=1.5, ls=(0, (4, 3)), label="Contamination = target")
    left.fill_between(count, lo, hi, alpha=.15, color=TEAL, label="10th–90th percentiles")
    left.plot(count, mid, "o-", color=TEAL, linewidth=2.0, label="Median")
    for j, r in enumerate(hidden):
        total = r["tp"] + r["fn"]
        left.text(j, hi[j] + .073, f"{total}/36", color=INK, ha="center", fontsize=9)
    left.set(xlim=(-.32, 4.33), ylim=(-.07, 1.62), xticks=count,
             xlabel="Number of unobserved oscillators", ylabel="Contamination / target, ρ")
    left.set_title("Passive exterior oscillators", loc="left", fontweight="semibold")
    left.legend(loc="upper left", frameon=False, fontsize=8)
    left.grid(axis="y", alpha=.18)

    levels = np.log2(phase_value)
    norm = TwoSlopeNorm(vmin=-3.2, vcenter=0, vmax=2.8)
    cmap = plt.get_cmap("RdBu_r")
    img = right.imshow(levels, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    for row, x in enumerate(chi):
        for col, t in enumerate(d):
            r = by_coordinate[t, x]
            label = f"{phase_value[row,col]:.2f}\n{r['tp'] + r['fn']}/36"
            rgb = cmap(norm(levels[row, col]))[:3]
            gray = .2126*rgb[0] + .7152*rgb[1] + .0722*rgb[2]
            right.text(col, row, label, va="center", ha="center",
                       color="white" if gray < .53 else "#132235", fontsize=10.5, fontweight="semibold")
    right.set_xticks(np.arange(len(d)), [f"{1000*t:g}\n{k:.3g}" for t, k in
                                      [(t, by_coordinate[t, chi[0]]["k400d"]) for t in d]])
    right.set_yticks(np.arange(len(chi)), [str(x).removesuffix(".0") for x in chi])
    right.set(xlabel="Thickness d (mm)\nFree-space phase thickness k₄₀₀d", ylabel="Nominal shell contrast")
    right.set_title("Continuous dielectric annulus", loc="left", fontweight="semibold")
    bar = fig.colorbar(img, ax=right, fraction=.045, pad=.025)
    bar.set_ticks([-3,-2,-1,0,1,2], labels=["⅛","¼","½","1","2","4"])
    bar.set_label("Median ρ")
    right.text(0, -0.32, "Cells show median ρ and the number of assemblies with ρ ≥ 1.",
               transform=right.transAxes, fontsize=8.5, color=INK)
    finish(fig, out / "phase_boundary.png")


def roc(metrics, rows, roc_arrays, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, label, color in (
            ("score", "Cross-frequency off-diagonal", TEAL),
            ("raw_task", "Reserved-load task forecast", "#576b9c"),
            ("same_network", "Same-network reserved load", "#9a6c56")):
        auc = metrics["auc"] if key == "score" else metrics["baselines_auc"][key]
        xy = roc_arrays[key]
        ax.plot(*xy.T, color=color, lw=2.15, label=f"{label}  {auc:.3f}")
    ax.plot([0,1],[0,1], ls=":", lw=1, color="#8292a3")
    ax.scatter(1 - metrics["specificity"], metrics["sensitivity"], marker="D", s=36, color=ORANGE,
               zorder=5, label="Frozen cutoff")
    ax.set(xlim=(0,1), ylim=(0,1.02), xlabel="False-positive rate", ylabel="Sensitivity")
    ax.set_title("ROC on held-out assemblies", loc="left", fontweight="semibold")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(alpha=.17)
    cutoff = metrics["threshold"]
    for kind, label, color in (("hidden", "Oscillators and controls", TEAL), ("shell", "Continuous shells", "#675a97")):
        a = [r for r in rows if r["kind"] == kind]
        bx.scatter([float(r["rho"]) for r in a], [float(r["score"]) for r in a],
                   s=15, linewidths=0, alpha=.40, color=color, label=label)
    miss = max((r for r in rows if float(r["rho"])>=1 and float(r["score"])<cutoff),
               key=lambda r:float(r["rho"]))
    bx.scatter(float(miss["rho"]), float(miss["score"]), facecolor="none", edgecolor=ORANGE, s=70,
               linewidth=1.4, zorder=5, label="Largest missed ρ")
    bx.axvline(1, color="#8292a3", lw=1.1, ls=":")
    bx.axhline(cutoff, color=ORANGE, lw=1.3, ls=(0,(4,3)))
    bx.set(xscale="symlog", yscale="log", xlim=(0, None),
           xlabel="Offline physical ρ", ylabel="Online warning score")
    bx.set_title("Warning errors near the physical boundary", loc="left", fontweight="semibold")
    bx.legend(loc="upper left", fontsize=8, frameon=False)
    bx.grid(alpha=.15, which="major")
    finish(fig, out / "blind_roc.png")


def images(rows, data, out):
    figures = [
        next(r for r in rows if r["specimen"] == "13" and r["grade"] == "hidden_0"),
        next(r for r in rows if r["specimen"] == "13" and r["grade"] == "shell_d055_chi0.5"),
        next(r for r in rows if r["specimen"] == "13" and r["grade"] == "shell_d110_chi2"),
    ]
    titles = ("No exterior defect", "Weak shell, missed warning", "Thicker shell, warning")
    with np.load(data / "test_offline_arrays.npz") as case, np.load(data / "calibration.npz") as cal:
        mats = dict(zip(case["id"], case["target_material"]))
        templates = cal["material"]
    grid = (np.arange(32)+.5) * 2/32 - 1
    xx, yy = np.meshgrid(grid, grid)
    roi = xx**2 + yy**2 <= .52**2
    inside, outside, total = [], [], []
    for r in rows:
        actual, predicted = mats[r["id"]].reshape(32,32), templates[int(r["prototype"])].reshape(32,32)
        mask = actual > .05
        inside.append(np.sqrt(np.mean((predicted-actual)[mask]**2)))
        outside.append(np.sqrt(np.mean((predicted-actual)[roi & ~mask]**2)))
        total.append(np.linalg.norm(predicted-actual)/np.linalg.norm(actual))
    summary = {"truth_support_threshold": .05, "background_region_radius_m": .52, "grades": []}
    for grade in ("hidden_0", "hidden_1", "hidden_4", "shell_d010_chi0.5", "shell_d055_chi0.5", "shell_d110_chi2"):
        mask = [j for j,r in enumerate(rows) if r["grade"]==grade]
        summary["grades"].append(dict(grade=grade, n=len(mask),
                                      target_rmse_median=float(np.median(np.array(inside)[mask])),
                                      in_roi_background_rmse_median=float(np.median(np.array(outside)[mask])),
                                      relative_l2_median=float(np.median(np.array(total)[mask]))))
    (data / "task_material_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(3, 3, figsize=(8.1, 7.0), layout="constrained")
    labels = ("True target χ", "400 MHz fitted target χ", "Absolute error")
    for j, (sample, title) in enumerate(zip(figures, titles)):
        actual, predicted = mats[sample["id"]].reshape(32,32), templates[int(sample["prototype"])].reshape(32,32)
        for k, (z, ax) in enumerate(zip((actual, predicted, abs(actual-predicted)), axes[j])):
            im = ax.imshow(z, extent=(-1,1,-1,1), vmin=0, vmax=2.2, origin="lower", cmap="magma")
            ax.set(xlim=(-.54,.54), ylim=(-.54,.54), xticks=[], yticks=[])
            ax.plot(.52*np.cos(np.linspace(0,2*np.pi,240)), .52*np.sin(np.linspace(0,2*np.pi,240)),
                    c="white", ls=":", linewidth=.8, alpha=.5)
            if j == 0:
                ax.set_title(labels[k], fontsize=10)
            if k == 0:
                ax.set_ylabel(f"{title}\nρ={float(sample['rho']):.2f}, score={float(sample['score']):.2f}",
                              fontsize=8.5)
    fig.colorbar(im, ax=axes.flatten(), shrink=.8, label="Relative dielectric contrast")
    finish(fig, out / "material_controls.png")


def attack(path, out):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    hidden = [r for r in rows if r["grade"].startswith("hidden")]
    n = [int(r["grade"].split("_")[-1]) for r in hidden]
    ax.plot(n, [float(r["z_best_over_clean"]) for r in hidden], "o-", color=TEAL,
            label="Smallest found by refit")
    ax.plot(n, [float(r["q_lower_over_clean"]) for r in hidden], "s--", color="#8999bb",
            label="Directional lower bound")
    ax.set(xlabel="Unobserved oscillators", ylabel="Retained off-diagonal separation",
           xticks=n, ylim=(-.04,1.07))
    ax.set_title("Refit with passive oscillators", loc="left", fontweight="semibold")
    ax.legend(loc="center right", fontsize=8.5, frameon=False)
    ax.grid(alpha=.17)
    shells = [r for r in rows if r["grade"].startswith("shell")]
    for contrast, color in (("0.5", "#526ea8"), ("2", TEAL), ("4.5", "#8a5678")):
        subset = [r for r in shells if r["grade"].endswith("chi"+contrast)]
        d = [int(r["grade"].split("_")[1][1:]) for r in subset]
        ratio = [float(r["known_nominal_pair_distance_in_real_IF_sigma"]) for r in subset]
        bx.plot(d, ratio, "o-", color=color, label=f"Contrast cap {contrast}")
    bx.axhline(1, color=ORANGE, ls=(0,(4,3)), lw=1.3, label="One receiver σ")
    bx.set(yscale="log", xticks=(10, 25, 55, 110, 200),
           xlabel="Annular box thickness (mm)", ylabel="Raw pair distance / receiver σ")
    bx.set_title("Joint two-frequency power-wave refit", loc="left", fontweight="semibold")
    bx.legend(loc="lower left", frameon=False, fontsize=8.5)
    bx.grid(alpha=.17, which="major")
    finish(fig, out / "adversarial_boundary.png")


def main(data, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#8b9cab", "xtick.color": INK,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    metrics = json.loads((data / "test_metrics.json").read_text())
    with (data / "test_scored.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    out.mkdir(parents=True, exist_ok=True)
    phase(metrics, out)
    with np.load(data / "test_roc.npz") as arrays:
        roc(metrics, rows, arrays, out)
    images(rows, data, out)
    attack_summary = STUDY / "theory" / "attack_summary.csv"
    if attack_summary.exists():
        attack(attack_summary, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=STUDY/"results")
    parser.add_argument("--out", type=Path, default=STUDY/"figures")
    a = parser.parse_args()
    main(a.data, a.out)
