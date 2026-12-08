"""Plot paired metrics and material maps on fixed color scales."""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".artifacts" / HERE.name
DOMAINS = ("TM Classic", "TM Strong", "TE", "3D PEC")
STYLE = {
    "dbim": ("DBIM–GN/LM", "GN", "#335a78"),
    "tsom": ("Port–TSOM", "TSOM", "#80899a"),
    "fft_tsom": ("FFT–TSOM", "FFT", "#69776b"),
    "shifted": ("Shifted", "Shift", "#a3916f"),
    "prsom": ("PR–SOM", "PR", "#b74e37"),
    "prsom_fourier": ("PR–Fourier", "PR-F", "#ad785f"),
    "dual": ("Dual LM", "Dual", "#0d8165"),
    "takagi": ("Takagi", "Takagi", "#7750a3"),
    "takagi_control": ("Fourier schedule", "F-sched", "#836f8e"),
}
METRICS = (("material_l2", "Material relative L₂"), ("iou", "Support IoU"),
           ("h1_sigma", "H1 complex RMS / σ"), ("h2_sigma", "H2 complex RMS / σ"))
INK = "#202d39"


def theme():
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9facb8",
        "axes.labelcolor": INK, "axes.titlesize": 11, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "font.size": 9,
        "figure.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
        "font.family": "DejaVu Sans", "axes.formatter.use_mathtext": True,
    })


def save(fig, destination):
    fig.savefig(destination, dpi=190, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def points(rows, key):
    return np.asarray([r[key] for r in rows if r.get(key) is not None], dtype=float)


def dist_panel(ax, rows, methods, key, *, gate=None, logarithmic=False, highlight=True):
    for k, method in enumerate(methods):
        arm = [row for row in rows if row["method"] == method and row.get(key) is not None]
        values = points(arm, key)
        if not len(values):
            continue
        color = STYLE[method][2]
        offsets = np.linspace(-.15, .15, len(values))
        for i, (offset, value) in enumerate(zip(offsets, values, strict=True)):
            qualified = not (highlight and key in ("h1_sigma", "h2_sigma") and arm[i].get("mesh_qualified") is False)
            ax.scatter(k + offset, value, s=15, facecolor=color if qualified else "white",
                       edgecolor=color, linewidth=.8, zorder=3)
        med = float(np.median(values))
        ax.plot([k-.24, k+.24], [med, med], color=INK, linewidth=1.45, zorder=4)
    if gate is not None:
        ax.axhline(gate, color="#b74e37", lw=.75, linestyle="--", zorder=1)
    if logarithmic:
        ax.set_yscale("log")
    ax.set_xticks(range(len(methods)), [STYLE[m][1] for m in methods], rotation=42, ha="right")
    ax.grid(axis="y", alpha=.25, linewidth=.6)
    ax.set_axisbelow(True)


def overview(rows, plots):
    fig, axes = plt.subplots(4, 4, figsize=(15, 10.2), layout="constrained")
    for row, domain in enumerate(DOMAINS):
        pool = [r for r in rows if r["domain"] == domain]
        methods = [m for m in STYLE if any(r["method"] == m for r in pool)]
        for column, (key, title) in enumerate(METRICS):
            ax = axes[row, column]
            gate = {"TE": .54, "3D PEC": .60}.get(domain) if key == "material_l2" else None
            dist_panel(ax, pool, methods, key, gate=gate, logarithmic=key.endswith("_sigma"))
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(domain)
            if row == 0 and column == 3:
                ax.legend(handles=[Line2D([0], [0], color=INK, label="Median"),
                                   Line2D([0], [0], marker="o", ls="", color="#687586",
                                          markerfacecolor="white", label="Unqualified scoring grid")],
                          loc="upper right", fontsize=7, frameon=False)
    save(fig, plots / "paired_outcomes.png")


def currents(rows, plots):
    fig, axes = plt.subplots(4, 3, figsize=(12.8, 9.4), layout="constrained")
    selections = ("tsom", "fft_tsom", "shifted", "prsom", "prsom_fourier")
    labels = (("linear_tail_interior", "Best linear projection"),
              ("affine_tail_interior", "Measured affine projection"),
              ("candidate_current_interior", "Current from the submitted material"))
    for row, domain in enumerate(DOMAINS):
        pool = [r for r in rows if r["domain"] == domain]
        for col, (key, name) in enumerate(labels):
            ax = axes[row, col]
            values = ("dbim",) + selections if col == 2 else selections
            methods = [m for m in values if any(r["method"] == m and r.get(key) is not None for r in pool)]
            dist_panel(ax, pool, methods, key, gate=.2 if col < 2 and domain in ("TE", "3D PEC") else None)
            if col != 2:
                ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(domain + "\nrelative to true current")
    save(fig, plots / "interior_currents.png")


def maps_for(out, group):
    data = {}
    for row in group:
        if "holdout_artifact" not in row:
            continue
        with np.load(out / row["holdout_artifact"], allow_pickle=False) as file:
            if row["domain"].startswith("TM"):
                truth = file["truth_fine"]
                chi = file["chi"]
                factor = len(truth) // len(chi)
                candidate = chi.repeat(factor, axis=0).repeat(factor, axis=1)
            else:
                truth, candidate = file["truth"], file["material"]
        data.setdefault(row["mother"], {"truth": truth})[row["method"]] = candidate
    return data


def map_panel(ax, values, norm, title=None, label=None):
    ax.imshow(values, cmap="magma", norm=norm, origin="lower", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for edge in ax.spines.values():
        edge.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8)
    if label:
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)


def materials(rows, out, plots):
    domain_file = {"TM Classic": "tm_classic", "TM Strong": "tm_strong", "TE": "te"}
    for domain in DOMAINS:
        data = maps_for(out, [r for r in rows if r["domain"] == domain])
        if not data:
            continue
        methods = ("truth",) + tuple(m for m in STYLE if any(m in d for d in data.values()))
        labels = {"truth": "Reference", **{m: STYLE[m][1] for m in STYLE}}
        vmax = max(np.max(entry["truth"].real) for entry in data.values())
        norm = colors.Normalize(vmin=0., vmax=float(vmax), clip=True)
        if domain == "3D PEC":
            for case, group in data.items():
                fig, axes = plt.subplots(3, len(methods), figsize=(15.2, 5.1), layout="constrained")
                for row, section in enumerate(("yz", "xz", "xy")):
                    for col, method in enumerate(methods):
                        a = axes[row, col]
                        values = group.get(method)
                        if values is None:
                            a.set_axis_off()
                            continue
                        plane = np.take(values, values.shape[row]//2, axis=row).T
                        map_panel(a, plane, norm, labels[method] if row == 0 else None,
                                          section if col == 0 else None)
                fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="magma"), ax=axes, shrink=.82,
                             label="Re tr(χ) / 3")
                fig.suptitle(case)
                save(fig, plots / f"{case}_cuts.png")
        else:
            fig, axes = plt.subplots(len(data), len(methods), squeeze=False,
                                     figsize=(14.9, 1.38*len(data)+.52), layout="constrained")
            for row, (case, group) in enumerate(data.items()):
                for col, method in enumerate(methods):
                    ax = axes[row, col]
                    if method not in group:
                        ax.set_axis_off()
                        continue
                    map_panel(ax, group[method].real, norm, labels[method] if row == 0 else None,
                              case if col == 0 else None)
            fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="magma"), ax=axes, shrink=.86, label="Re χ")
            save(fig, plots / f"{domain_file[domain]}_materials.png")


def timings(audit, plots):
    if not audit:
        return
    labels = {
        "woodbury": "Port Woodbury",
        "primal_dense": "Dense primal",
        "primal_cg_exact": "Jacobi CG, tight",
        "primal_cg_prior": "Prior-preconditioned CG, tight",
        "primal_cg_legacy": "Jacobi CG, original tolerance",
    }
    colors_plot = ("#a33a2e", "#466b92", "#358a73", "#73549e", "#9b814c")
    fig, axes = plt.subplots(1, 2, figsize=(9.9, 3.9), layout="constrained")
    for (method, label), tint in zip(labels.items(), colors_plot, strict=True):
        points_available = [(row["voxel_material_coordinates"], row["methods"][method])
                            for row in audit if method in row["methods"]]
        if not points_available:
            continue
        x, data = zip(*points_available)
        for ax, key in zip(axes, ("median_wall_s", "max_normal_relative_residual"), strict=True):
            ax.loglog(x, [max(1e-16, item[key]) for item in data], label=label,
                      color=tint, lw=1.1, marker="o", markersize=3.5)
    for ax, caption in zip(axes, ("Linear solve wall time (s)", "Relative normal-equation residual"), strict=True):
        ax.set_ylabel(caption)
        ax.set_xlabel("Voxel material coordinates before bound activity")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=7.8)
    save(fig, plots / "dual_linear_cost.png")


def trajectories(rows, out, plots):
    tm = [r for r in rows if r["domain"] == "TM Strong"]
    if not tm:
        return
    cases = list(dict.fromkeys(r["mother"] for r in tm))
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.5), layout="constrained")
    methods = ("dbim", "dual", "takagi", "takagi_control")
    for case, ax in zip(cases, axes.ravel()):
        ax.set_title(case)
        for method in methods:
            row = next((r for r in tm if (r["mother"], r["method"]) == (case, method)), None)
            if row is None:
                continue
            p = (out / row["source_artifact"]).with_suffix(".json")
            history = json.loads(p.read_text())["history"]
            time, objective = [], []
            best = np.inf
            for step in history:
                if step["objective"] < best:
                    best = step["objective"]
                    time.append(step["wall_seconds"])
                    objective.append(best)
            if time:
                label, short, color = STYLE[method]
                ax.step(time, objective, where="post", lw=1.0, label=label, color=color)
        ax.set_yscale("log")
        ax.set_xlabel("Paid wall time (s)")
        ax.set_ylabel("Full training objective")
        ax.grid(alpha=.2)
    axes.ravel()[-1].set_axis_off()
    legend = [Line2D([0], [0], color=STYLE[m][2], label=STYLE[m][0]) for m in methods]
    axes.ravel()[-1].legend(handles=legend, loc="center", frameon=False)
    save(fig, plots / "strong_tm_trajectories.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--plots", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.plots.mkdir(parents=True, exist_ok=True)
    data = json.loads((args.out / "paired_results.json").read_text())
    audit = [json.loads(name.read_text()) for name in sorted((args.out / "dual_audit").glob("pec_voxel_*.json"))]
    theme()
    overview(data, args.plots)
    currents(data, args.plots)
    materials(data, args.out, args.plots)
    timings(audit, args.plots)
    trajectories(data, args.out, args.plots)


if __name__ == "__main__":
    main()
