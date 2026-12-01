"""Generate article figures and the same-scale original-frequency image atlas."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np


ARMS = ("no_loss", "full_space", "free_complex", "selective", "multistart")
ARM_LABEL = dict(zip(ARMS, ("Original", "Full-space", "Free complex", "Selective", "Equal-cost restarts"),
                     strict=True))
METHOD_LABEL = {"cie_hard": "CIE-I Hard", "cie_soft": "CIE-I Soft", "dbim": "DBIM"}
PALETTE = ("#626d77", "#b2762b", "#7256a7", "#01877e", "#3674a4")
FAMILY = {
    "closed_shell": "Closed shell", "open_cavity": "Open cavity", "strong_weak": "Separated",
    "austria": "Austria", "multibody_3p5l": "3.5λ multibody",
    **{f"austria_eps{e}": f"Austria  εᵣ={e}" for e in (4, 5, 6, 7)},
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#69737e", "figure.facecolor": "white", "axes.facecolor": "white",
        "xtick.color": "#353f47", "ytick.color": "#353f47", "text.color": "#25323c",
        "mathtext.fontset": "dejavusans", "legend.frameon": False,
    })


def cavity(fig_dir, stage):
    directory = stage/"historical"
    meta = read_json(directory/"ld26_replay.json")
    specs = (("matched_conductive_0", "Lossless · own data", "conductive_0", "matched"),
             ("matched_conductive_0.6", "Conductivity · own data", "conductive_0.6", "matched"),
             ("matched_full_space_0.6", "Full-space · own data", "full_space_0.6", "matched"),
             ("matched_selective_0.6", "Selective · own data", "selective_0.6", "matched"),
             ("fixed_full_space_0.6", "Full-space · fixed Y₀", "full_space_0.6", "fixed"),
             ("fixed_selective_0.6", "Selective · fixed Y₀", "selective_0.6", "fixed"))
    fig, axes = plt.subplots(2, 6, figsize=(15.6, 6.0), layout="constrained", sharex=True, sharey=True)
    costs = []
    for row, case in enumerate(("closed_shell", "open_cavity")):
        with np.load(directory/f"ld26_{case}.npz", allow_pickle=False) as grid:
            items = [(grid[f"cost_{key}"], grid[f"matched_y_{stats}"] if mode == "matched"
                      else grid["fixed_y"]) for key, _, stats, mode in specs]
            surfaces = [
                data*(meta["td_reference_rms"]**2 * obs.size/np.linalg.norm(obs)**2)
                if key.startswith("matched_conductive") else data
                for (data, obs), (key, _, _, _) in zip(items, specs, strict=True)
            ]
            costs.append((grid["a"], grid["b"], surfaces))
    scale = LogNorm(vmin=min(np.quantile(v, .05) for _, _, arr in costs for v in arr),
                    vmax=max(np.quantile(v, .95) for _, _, arr in costs for v in arr))
    for row, case in enumerate(("closed_shell", "open_cavity")):
        a, b, surfaces = costs[row]
        for col, (_, label, name, view) in enumerate(specs):
            ax = axes[row, col]
            im = ax.pcolormesh(a, b, surfaces[col].T, cmap="magma_r", norm=scale, shading="auto")
            info = meta["cases"][case]["surfaces"][name][view]
            minimum = info["minima"][0]
            loc = minimum.get("x", [minimum.get("a"), minimum.get("b")])
            share = info["true_share"]
            ax.plot(1, 1, marker="+", markersize=10, mew=1.6, color="#3ee3dc")
            ax.scatter(*loc, s=30, marker="o", facecolors="none", edgecolors="white",
                       linewidths=2, clip_on=False)
            ax.scatter(*loc, s=29, marker="o", facecolors="none", edgecolors="#153e50",
                       linewidths=.8, clip_on=False)
            ax.set_xlim(0, 2)
            ax.set_ylim(0, 2)
            ax.set_xticks([0, 1, 2])
            ax.set_box_aspect(1)
            ax.text(.05, .96, f"basin {share:.0%}\nmin ({loc[0]:.2f}, {loc[1]:.2f})",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="square,pad=.22", facecolor="white", edgecolor="none", alpha=.88))
            if row == 0:
                ax.set_title(label, fontsize=9)
            else:
                ax.set_xlabel("Wall amplitude")
            if col == 0:
                ax.set_ylabel(f"{FAMILY[case]}\nWeak-core amplitude")
    fig.colorbar(im, ax=axes, shrink=.86, pad=.012, label="Relative squared port objective (log scale)")
    fig.suptitle("3 GHz cavity replay · identical geometry and archived noise direction", x=.02, ha="left",
                 fontsize=15, fontweight="bold")
    save(fig, fig_dir/"01-cavity-basin.png")


def vacuum(fig_dir, stage, review):
    with np.load(review/"parent_vacuum_derivatives.npz", allow_pickle=False) as data:
        g0, shift, g6 = (data[k] for k in ("g0", "g_gamma", "g0p60"))
    closed = read_json(stage/"microscope/closed_shell__full.json")
    doses = (0., .03, .075, .15, .60)
    spec = [closed["spectrum"]["original_0" if d == 0 else f"selective_{d:g}"] for d in doses]
    scan = np.linspace(0, .67, 201)
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7.5), layout="constrained")
    scale = TwoSlopeNorm(vcenter=0., vmin=-g0.max(), vmax=g0.max())
    for i, (title, g) in enumerate((("Original", g0), ("Selective γ=0.60", g6))):
        ax = axs[0, i]
        im = ax.imshow(g.reshape(32, 32), origin="lower", cmap="RdBu_r", norm=scale)
        with np.load(stage/"private/closed_shell.npz", allow_pickle=False) as geometry:
            for key in ("cavity_fraction", "feature_fraction"):
                ax.contour(geometry[key].reshape(32, 32), levels=[.5],
                           colors=["#55636d"], alpha=.70, linewidths=.6)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(.02, .02, f"{np.count_nonzero(g < 0)} / 1024 negative", transform=ax.transAxes,
                fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=.88))
        if np.any(g < 0):
            j, k = np.where(g.reshape(32, 32) < 0)
            ax.scatter(k, j, s=40, facecolors="none", edgecolors="#32265d", linewidth=.9)
    fig.colorbar(im, ax=axs[0, :2], shrink=.79, label="∂Φ/∂x at vacuum")
    ax = axs[0, 2]
    slopes = g0[:, None] + shift[:, None]*scan
    ax.fill_between(scan, slopes.min(0), np.median(slopes, axis=0), color="#bdded9")
    ax.plot(scan, slopes.min(0), "-", color=PALETTE[3], label="Minimum")
    ax.plot(scan, np.median(slopes, axis=0), "--", color="#35495c", label="Median")
    ax.axhline(0, linewidth=.9, color="#777777")
    ax.axvline(.584857299, linestyle=":", linewidth=1.4, color="#b2762b", label="First zero")
    ax.set(xlabel="Selective loss γ", ylabel="Vacuum derivative", title="Fixed lossless data")
    ax.legend(loc="upper right", fontsize=8)
    ax = axs[1, 0]
    for index, (key, label) in enumerate((("born", "Born"), ("cie_beta0p5", "CIE β=0.5"),
                                           ("cie_beta2", "CIE β=2"), ("cie_beta8", "CIE β=8"))):
        ax.plot(doses, [row[key]["radius"] for row in spec], "-o", color=PALETTE[index],
                label=label, markersize=4)
    ax.axhline(1., color="#777777", linestyle=":")
    ax.set(xlabel="Selective loss γ", ylabel="Spectral radius", title="Current iteration at truth")
    ax.legend(loc="center right", fontsize=8)
    ax = axs[1, 1]
    for index, (key, label) in enumerate((("born", "Born"), ("cie_beta0p5", "CIE β=0.5"),
                                           ("cie_beta2", "CIE β=2"), ("cie_beta8", "CIE β=8"))):
        ax.plot(doses, [row[key]["resolvent_2norm"] for row in spec], "-o", color=PALETTE[index],
                label=label, markersize=4)
    ax.set(xlabel="Selective loss γ", ylabel="‖(I − K)⁻¹‖₂", title="Material-support resolvent",
           yscale="log")
    ax = axs[1, 2]
    probes = [closed["probes"]["original_0" if d == 0 else f"selective_{d:g}"] for d in doses]
    for i, (key, label) in enumerate((("wall_intensity", "Wall |U|²"),
                                     ("weak_toggle_rms_over_sigma", "Weak-core toggle"),
                                     ("weak_tangent_conditional_rms_over_sigma", "Profiled tangent"))):
        p = np.asarray([x[key] for x in probes])
        ax.plot(doses, p/p[0], "-o", color=PALETTE[i+1], label=label, markersize=4)
    ax.axhline(.5, color="#777777", linestyle=":")
    ax.set(xlabel="Selective loss γ", ylabel="Relative to lossless", title="Field and weak-core response")
    ax.legend(fontsize=8)
    fig.suptitle("Closed shell · first descent at vacuum and finite-contrast damping",
                 x=.02, ha="left", fontsize=15, fontweight="bold")
    save(fig, fig_dir/"02-vacuum-and-spectrum.png")


def seeds(fig_dir, gate):
    hits = gate["microscopic_gate"]
    labels = list(dict.fromkeys(row["observation"].rsplit("__", 1)[0] for row in hits["detail"]))
    count = {row["observation"]: [row[item] for item in ARMS] for row in hits["detail"]}
    fig, axs = plt.subplots(1, 2, figsize=(12.1, 5.2), sharey=True, layout="constrained")
    for ax, view, label in zip(axs, ("full", "half"), ("Full ring", "180° half ring"), strict=True):
        observed = [count[f"{k}__{view}"] for k in labels]
        img = ax.imshow(observed, cmap="YlGnBu", aspect="auto", vmin=0, vmax=25)
        ax.set_xticks(np.arange(len(ARMS)), [
            "Equal LU/RHS restarts" if a == "multistart" else ARM_LABEL[a] for a in ARMS
        ],
                      rotation=27, ha="right")
        ax.set_yticks(np.arange(len(labels)), [FAMILY[k] for k in labels])
        ax.set_title(label, loc="left", fontweight="bold")
        for i, j in np.ndindex(np.asarray(observed).shape):
            ax.text(j, i, str(observed[i][j]), ha="center", va="center",
                    color="white" if observed[i][j] >= 16 else "#25323c", fontsize=10,
                    fontweight="bold" if ARMS[j] == "selective" else "normal")
        ax.spines[["bottom", "left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.colorbar(img, ax=axs, shrink=.84, pad=.02, label="Near-truth endpoints out of 25")
    fig.suptitle("Fixed lossless data · known-shape restarts audited at the original frequency",
                 x=.02, ha="left", fontsize=15, fontweight="bold")
    save(fig, fig_dir/"03-fixed-y-restarts.png")


def blind(fig_dir, gate):
    results = gate["blind_gate"]
    ordering = ("closed_shell", "open_cavity", "strong_weak", "austria", "multibody_3p5l")
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 5.5), sharey=True, layout="constrained")
    marks = ("o", "^", "s", "D", "v")
    comparator = [a for a in ARMS if a != "selective"]
    for j, (ax, title, bar) in enumerate(zip(
        axs, ("Material inside true support", "Independent Tx/Rx complex field"), (10, 5), strict=True,
    )):
        ax.axvline(0, color="#54606d", linewidth=.8)
        ax.axvline(bar, color=PALETTE[3], linestyle=":", linewidth=1.6, label="Stage 1 bar")
        ax.set_title(title, loc="left", fontweight="bold")
        for y, arm in enumerate(comparator):
            row = results[arm]
            for f, specimen in enumerate(ordering):
                val = 100 * row["paired_by_parent"][specimen][j]
                ax.scatter(val, y + (f-2)*.11, color=PALETTE[f], marker=marks[f], s=34,
                           label=FAMILY[specimen] if y == 0 else None)
            median = 100 * row["median"][j]
            ax.scatter(median, y+.32, marker="|", s=110, color="#191c20",
                       label="Five-specimen median" if y == 0 else None)
        ax.set_xlabel("Relative error reduction for selective loss (%)")
        ax.set_yticks(np.arange(len(comparator)), [ARM_LABEL[c] for c in comparator])
        ax.grid(axis="x", color="#dde5eb", linewidth=.7)
        ax.set_axisbelow(True)
    axs[0].set_ylim(len(comparator)-.50, -.53)
    axs[1].legend(loc="upper center", bbox_to_anchor=(.24, -.18), ncols=4, fontsize=8)
    fig.suptitle("Blind reconstruction · paired original-frequency scores",
                 x=.02, ha="left", fontsize=15, fontweight="bold")
    save(fig, fig_dir/"04-blind-comparison.png")


def gallery(fig_dir, stage, score):
    obs = read_json(stage/"manifest.json")["observations"]
    with (score/"stage1_scores.csv").open(encoding="utf-8", newline="") as fp:
        rows = {row["ident"]: row for row in csv.DictReader(fp)}
    with np.load(score/"maps_stage1.npz", allow_pickle=False) as maps:
        for method, method_label in METHOD_LABEL.items():
            for aperture, view in (("full", "full ring"), ("half", "180° half ring")):
                selected = [row for row in obs if row["aperture"] == aperture]
                fig, axs = plt.subplots(len(selected), len(ARMS)+1, figsize=(11, 14.0),
                                        layout="constrained")
                for i, item in enumerate(selected):
                    observation = item["observation_id"]
                    maps_names = [f"{observation}__truth", *(
                        f"{observation}__{method}__{arm}" for arm in ARMS
                    )]
                    for j, name in enumerate(maps_names):
                        ax = axs[i, j]
                        contrast = maps[name].reshape(32, 32)
                        im = ax.imshow(1+contrast, origin="lower", cmap="viridis", vmin=1, vmax=8,
                                       interpolation="nearest")
                        ax.set_xticks([])
                        ax.set_yticks([])
                        ax.spines[["bottom", "left"]].set_visible(False)
                        if j == 0:
                            ax.set_ylabel(FAMILY[item["case"]], labelpad=8, rotation=90, fontsize=8.5)
                        else:
                            values = rows[name]
                            label = "Internal %.2f  ·  held %.2f" % (
                                float(values["internal_L2"]), float(values["held_mean"]),
                            )
                            ax.set_xlabel(label, fontsize=6.9, labelpad=3)
                        if i == 0:
                            ax.set_title("Truth" if j == 0 else ARM_LABEL[ARMS[j-1]], fontsize=8.9)
                fig.colorbar(im, ax=axs, shrink=.92, pad=.014, label="Relative permittivity εᵣ")
                fig.suptitle(f"{method_label} · {view} · paid original-frequency endpoints",
                             x=.05, ha="left", fontsize=14.5, fontweight="bold")
                save(fig, fig_dir/f"atlas-{method}-{aperture}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("score", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("figures", type=Path)
    p.add_argument("--mechanisms-only", action="store_true")
    args = p.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    setup()
    cavity(args.figures, args.stage)
    vacuum(args.figures, args.stage, args.review)
    if not args.mechanisms_only:
        data = read_json(args.score/"stage1_gates.json")
        seeds(args.figures, data)
        blind(args.figures, data)
        gallery(args.figures, args.stage, args.score)
