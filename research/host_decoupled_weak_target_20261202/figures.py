"""Render the frozen material, sign, specificity, and Debye evidence."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_replay import HERE, WORK


BLUE, BLACK, TEAL, PLUM, RED = "#1c6695", "#263447", "#258277", "#73569c", "#bb4b4a"
GRAY, GOLD, FAINT = "#808997", "#b0792d", "#dfE5ec"
COLORS = {"cie_hard": PLUM, "cie_soft": "#aa85b5", "dbim": BLACK, "joint_gn": GOLD,
          "csi": "#76888d", "tsom": "#adb4be", "host_identity": TEAL, "host_projected": RED}
LABELS = {"cie_hard": "Hard CIE", "cie_soft": "Soft CIE", "dbim": "DBIM", "joint_gn": "Joint GN",
          "csi": "CSI", "tsom": "FFT-TSOM", "host_identity": "Alternating · I",
          "host_projected": "Alternating · P⊥"}
NAMES = {"weak_dual": "Two weak disks", "austria": "High-contrast Austria", "strong_weak": "Separate weak disk",
         "closed_shell": "Shell and weak core", "open_cavity": "Resonant C wall", "graded_core": "Smooth + core",
         "strong_weak_null": "Strong disk only", "closed_shell_null": "Shell only"}
MULTI = {"joint_debye": (BLACK, "Joint Debye"), "identity_debye": (TEAL, "Alternating · I"),
         "projected_debye": (RED, "Projected · shared host"), "projected_free_host": (BLUE, "Projected · free host")}


def read_csv(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def init():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
                         "axes.labelsize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": BLACK, "axes.edgecolor": "#8592a2",
                         "xtick.color": BLACK, "ytick.color": BLACK, "text.color": BLACK,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def trajectories(rows, scores, null, dest):
    cases = ("strong_weak", "closed_shell")
    if null:
        cases = tuple(c + "_null" for c in cases)
    methods = ("cie_hard", "cie_soft", "dbim", "host_identity", "host_projected")
    lookup = {(v["case"], v["aperture"], v["method"], v["boundary"]): v for v in scores}
    fig, grid = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, constrained_layout=True)
    fig.suptitle("Deleted-target false contrast" if null else "Weak contrast over 200 attempts",
                 fontsize=21, fontweight="bold", x=.06, ha="left")
    for row, case in enumerate(cases):
        for col, aperture in enumerate(("full", "half")):
            ax = grid[row, col]
            ax.set_title(f"{NAMES[case]} · {aperture} ring", loc="left", pad=10)
            ax.axhline(.50, color=GRAY, ls="--", lw=1, alpha=.75)
            if not null:
                ax.axhline(.25, color=GRAY, ls=":", lw=1)
                ax.axhline(1., color=GRAY, ls="-", lw=.65, alpha=.35)
            ax.axvspan(0, 8, color=FAINT, alpha=.58, lw=0)
            for method in methods:
                event = lookup[case, aperture, method, "common_cpu"]
                matching = [r for r in rows if (r["case"], r["aperture"], r["method"]) == (case, aperture, method)]
                ordered = sorted((int(r["step"]), float(r["prominence"])) for r in matching)
                x, y = np.asarray(ordered).T
                end = int(event["stop_step"])
                color = COLORS[method]
                lw = 2.05 if method in ("host_projected", "host_identity") else 1.23
                linestyle = "--" if method == "host_identity" else "-"
                ax.plot(x[:end+1], y[:end+1], color=color, ls=linestyle, lw=lw, label=LABELS[method])
                if end < len(x)-1:
                    ax.plot(x[end:], y[end:], color=color, ls=linestyle, lw=lw, alpha=.34)
                ax.scatter([end], [y[end]], c=[color], s=24, edgecolors="white", linewidths=.5, zorder=5)
                if not null:
                    erasure = lookup[case, aperture, method, "step_max"].get("erasure")
                    if erasure:
                        i = int(erasure)
                        ax.scatter([i], [y[i]], c=[color], marker="x", s=32, zorder=6)
            ax.grid(axis="x", color=FAINT, lw=.65)
            ax.set_xlim(0, 200)
            if col == 0:
                ax.set_ylabel("Normalized local contrast")
            if row == 1:
                ax.set_xlabel("Completed attempt")
    grid[1, 1].legend(ncols=2, fontsize=8, loc="best", frameon=False)
    fig.savefig(dest, dpi=165)
    plt.close(fig)


def sign_figure(rows, dest):
    selected = (("strong_weak", "half", "dbim"), ("closed_shell", "full", "cie_hard"),
                ("closed_shell", "full", "cie_soft"))
    labels = ("Separate disk · half DBIM", "Closed shell · full Hard CIE", "Closed shell · full Soft CIE")
    fig, axes = plt.subplots(2, 3, figsize=(14.1, 7), constrained_layout=True,
                             gridspec_kw={"height_ratios": (1, .92)})
    fig.suptitle("Same material state, different residual directions", fontsize=20, fontweight="bold", x=.05, ha="left")
    for j, (obs, title) in enumerate(zip(selected, labels, strict=True)):
        subset = [r for r in rows if (r["case"], r["aperture"], r["method"]) == obs and r["direction"] == "weak_gain"]
        ax = axes[0, j]
        step = [int(r["state_step"]) for r in subset]
        ax.plot(step, [float(r["raw_total"]) for r in subset], color=BLACK, label="Raw", lw=1.1)
        ax.plot(step, [float(r["projected_total"]) for r in subset], color=RED, label="Projected", lw=1.2)
        ax.plot(step, [float(r["projected_allowed_total"]) for r in subset], color=BLUE, label="Projected, allowed cells", lw=1)
        ax.axhline(0, color=GRAY, lw=.9)
        ax.axvline(50, color=GRAY, ls="--", lw=.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Saved material step")
        if j == 0:
            ax.set_ylabel("Descent onto weak gain")
        if j == 2:
            ax.legend(frameon=False, fontsize=8, loc="best")
        r = next(r for r in subset if int(r["state_step"]) == 50)
        ax = axes[1, j]
        parts = ("strong", "weak_air", "background", "noise", "total")
        pos = np.arange(len(parts))
        ax.bar(pos-.17, [float(r[f"raw_{key}"]) for key in parts], width=.33, color=BLACK, alpha=.86)
        ax.bar(pos+.17, [float(r[f"projected_{key}"]) for key in parts], width=.33, color=RED, alpha=.91)
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set_xticks(pos, ("Host", "Weak / air", "Other", "Noise", "Sum"), fontsize=8)
        ax.set_title("Step 50 residual components", loc="left", fontsize=11.5)
        if j == 0:
            ax.set_ylabel("Signed contribution")
    fig.savefig(dest, dpi=175)
    plt.close(fig)


def montage(work, scores, aperture, dest):
    cases = tuple(NAMES)
    methods = ("tsom", "csi", "cie_hard", "cie_soft", "dbim", "host_identity", "host_projected")
    labels = ["Truth", "FFT-TSOM", "CSI", "Hard CIE", "Soft CIE", "DBIM", "Alternate I", "Projected", "Projected 200"]
    index = {(r["case"], r["method"], r["boundary"]): r for r in scores if r["aperture"] == aperture}
    fig, axes = plt.subplots(len(cases), len(labels), figsize=(15.1, 13.7), constrained_layout=True)
    fig.suptitle(f"{aperture.capitalize()} ring · same paid CPU cutoff per specimen", x=.055, ha="left",
                 fontsize=23, fontweight="bold")
    for i, case in enumerate(cases):
        with np.load(work / "single" / "data" / "private" / f"{case}.npz", allow_pickle=False) as truth:
            actual = truth["chi_true"].reshape(32, 32)
        mats = [actual]
        for method in methods:
            step = int(index[case, method, "common_cpu"]["stop_step"])
            with np.load(work / "single" / "runs" / f"{case}__{aperture}__{method}.npz", allow_pickle=False) as run:
                mats.append(run["chi"][step].reshape(32, 32))
                if method == "host_projected":
                    mats.append(run["chi"][-1].reshape(32, 32))
        for j, (ax, mat) in enumerate(zip(axes[i], mats, strict=True)):
            im = ax.imshow(mat, origin="lower", cmap="viridis", vmin=0, vmax=6, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title(labels[j], fontsize=10, pad=6)
            if j == 0:
                ax.set_ylabel(NAMES[case], fontsize=9.5)
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.74, pad=.013)
    bar.set_label("χ  (real contrast)")
    fig.savefig(dest, dpi=145)
    plt.close(fig)


def shell_detail(work, dest):
    fig, axes = plt.subplots(2, 7, figsize=(12.8, 4.6), constrained_layout=True)
    fig.suptitle("Closed shells · weak-core neighborhoods", x=.065, ha="left", fontsize=21, fontweight="bold")
    paths = work / "single"
    rows = (("closed_shell", "full", (6, 8, 9, 10, 17, 200), "Full ring · with core"),
            ("closed_shell_null", "half", (6, 9, 11, 27, 29, 200), "Half ring · no core"))
    sl = np.s_[7:25, 7:25]
    for axrow, (case, aperture, states, title) in zip(axes, rows, strict=True):
        with np.load(paths/"data"/"private"/f"{case}.npz", allow_pickle=False) as truth:
            true = truth["chi_true"].reshape(32, 32)[sl]
            feature = truth["feature_fraction"].reshape(32, 32)[sl]
        with np.load(paths/"runs"/f"{case}__{aperture}__host_projected.npz", allow_pickle=False) as run:
            mats = [true, *(run["chi"][i].reshape(32, 32)[sl] for i in states)]
        for ax, mat, state in zip(axrow, mats, ("True", *states), strict=True):
            im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=2.4, interpolation="nearest", origin="lower")
            ax.contour(feature, levels=[.45], colors="white", linewidths=.65, alpha=.8)
            ax.set_title(f"Step {state}" if isinstance(state, int) else state, fontsize=10, pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
        axrow[0].set_ylabel(title, fontsize=9.5)
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), pad=.015, shrink=.82, extend="max")
    bar.set_label("χ (detail scale)")
    fig.savefig(dest, dpi=185)
    plt.close(fig)


def multifrequency(data, dest):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), constrained_layout=True)
    fig.suptitle("Six frequencies · retained information and blind estimates", fontsize=21, fontweight="bold",
                 x=.05, ha="left")
    obs = data["observations"]
    pos = obs["closed_shell_debye__h50"]
    null = obs["closed_shell_debye_null__h50"]
    for j, (dataset, name) in enumerate(((pos, "Cross-grid closed shell with core"), (null, "Cross-grid null"))):
        ax = axes[0, j]
        for method, (color, text) in MULTI.items():
            history = dataset["fits"][method]["history_prominence_3ghz"]
            ax.plot(history, color=color, label=text, lw=1.6)
        ax.axhline(.5, color=GRAY, ls="--", lw=.8)
        ax.axhline(0, color=GRAY, lw=.65)
        ax.set_title(name, loc="left")
        ax.set_xlabel("Attempt index, ≤64 solves per frequency")
        ax.set_ylabel("Normalized local contrast · 3 GHz")
        if j == 1:
            ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    original = data["inherited_41_column_replay"]
    reference = original["unprojected"]["white_norm"]
    endpoint = max((r for r in pos["conditional"] if r["method"] == "joint_debye"), key=lambda r: r["index"])
    old = [original[k]["white_norm"] / reference for k in ("free_strong_pixels", "shared_strong_pixels")]
    free, shared = endpoint["exact"]["free_fraction"], endpoint["exact"]["shared_fraction"]
    positions = np.array([0, 1])
    ax.bar(positions-.17, [old[0], free], width=.33, color=BLUE, label="Free host")
    ax.bar(positions+.17, [old[1], shared], width=.33, color=RED, label="Shared host")
    ax.set_xticks(positions, ("Parent 41 host centers", "Same blind joint endpoint"))
    ax.set_ylim(0, 1.06)
    ax.set_title("Weak direction after full tangent removal", loc="left")
    ax.set_ylabel("Retained fraction")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    series = [pos["fits"][m]["matches"]["same_cpu"]["ports"] for m in MULTI]
    series = [[r["held_source"], r["held_receiver"]] for r in series]
    for i, ((color, _), values) in enumerate(zip(MULTI.values(), series, strict=True)):
        ax.bar(positions + .17*(i-1.5), values, width=.155, color=color)
    ax.set_xticks(positions, ("Held sources", "Held receivers"))
    ax.set_ylabel("Relative complex port error")
    ax.set_title("Blind cross-grid predictions · same CPU", loc="left")
    fig.savefig(dest, dpi=175)
    plt.close(fig)


def multifrequency_map(work, dest):
    fig, axes = plt.subplots(2, 5, figsize=(12.6, 4.8), constrained_layout=True)
    fig.suptitle("3 GHz · six-band material reconstruction", x=.055, ha="left", fontsize=21, fontweight="bold")
    methods = ("truth", "joint_debye", "identity_debye", "projected_free_host", "projected_debye")
    names = ("True", "Joint Debye", "Alternating · I", "Projected · free", "Projected · shared")
    for axrow, obs in zip(axes, ("closed_shell_debye__h50", "closed_shell_debye_null__h50"), strict=True):
        path = work/"multi"/"scores"/f"{obs}_maps.npz"
        with np.load(path, allow_pickle=False) as data:
            pos = data["positions"]
            ny, nx = (len(np.unique(pos[:, i])) for i in (1, 0))
            outline = data["weak_weights"].reshape(ny, nx)
            for ax, method, title in zip(axrow, methods, names, strict=True):
                key = method if method == "truth" else f"{method}_f64"
                mat = data[key][-1].real.reshape(ny, nx)
                im = ax.imshow(mat, origin="lower", cmap="viridis", vmin=0, vmax=6, interpolation="nearest")
                ax.contour(outline, levels=[.45], colors="white", linewidths=.55, alpha=.8)
                ax.set_title(title, fontsize=10, pad=5)
                ax.set_xticks([])
                ax.set_yticks([])
            axrow[0].set_ylabel("Removed core" if "_null" in obs else "Retained core", fontsize=9.5)
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), pad=.012, shrink=.82)
    bar.set_label("Re χ")
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--only", choices=("single", "signs", "multi"))
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True, parents=True)
    init()
    if args.only in (None, "single"):
        scores = read_csv(args.results / "single_scores.csv")
        trace = read_csv(args.results / "single_prominence.csv")
        trajectories(trace, scores, False, args.figures / "weak_trajectories.png")
        trajectories(trace, scores, True, args.figures / "negative_trajectories.png")
        for aperture in ("full", "half"):
            montage(args.work, scores, aperture, args.figures / f"materials_{aperture}.png")
        shell_detail(args.work, args.figures / "shell_detail.png")
    if args.only in (None, "signs"):
        sign_figure(read_csv(args.results / "matched_state_projection.csv"), args.figures / "matched_state_signs.png")
    if args.only in (None, "multi"):
        multifrequency(json.loads((args.results / "multifrequency.json").read_text()), args.figures / "six_frequency.png")
        multifrequency_map(args.work, args.figures / "six_frequency_maps.png")


if __name__ == "__main__":
    main()
