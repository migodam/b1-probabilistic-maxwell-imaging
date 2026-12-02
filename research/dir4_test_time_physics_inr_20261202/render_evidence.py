"""Draw same-wall and common-scale figures from sealed, scored runs."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NAMES = {"rff": "Progressive RFF", "rff_q3": "RFF, 9-node Gauss", "rff_fixed": "RFF, full band",
         "rff_matched": "RFF, Fejer", "rff_frozen": "Fixed features", "fourier_matched": "Fourier, Fejer",
         "dbim_tv": "DBIM + TV", "soft_cie": "Soft-CIE", "soft_cie_900": "Soft-CIE (900 cap)",
         "dbim": "DBIM (900 cap)", "pixel_tv": "Pixel L-BFGS + TV", "siren": "SIREN",
         "levelset": "Neural level set", "gn": "RFF + damped GN", "adam": "RFF + Adam"}
PALETTE = {"rff": "#126782", "dbim_tv": "#b74429", "soft_cie": "#4d7550", "soft_cie_900": "#4d7550",
           "dbim": "#633d69", "rff_q3": "#bd8b22", "pixel_tv": "#625c50", "fourier_matched": "#5b4ca1"}


def score_rows(directory):
    path = directory/"scores.csv"
    if not path.is_file():
        return []
    with path.open() as file:
        return list(csv.DictReader(file))


def terminal(rows):
    out = {}
    for r in rows:
        key = r["id"], r["method"]
        if key not in out or float(r["prefix"]) > float(out[key]["prefix"]):
            out[key] = r
    return list(out.values())


def matrix(ax, rows, metric, methods, *, xlabel=True):
    values = defaultdict(dict)
    keys = defaultdict(set)
    for r in rows:
        method = r["method"]
        if method in methods and r.get(metric):
            t = float(r["prefix"])
            values[t, method][r["id"]] = (r["unit"], float(r[metric]))
            keys[t].add(method)
    counts = []
    for t, present in sorted(keys.items()):
        if present != set(methods):
            continue
        intersection = set.intersection(*(set(values[t, m]) for m in methods))
        if not intersection:
            continue
        counts.append((t, len(intersection)))
        for method in methods:
            by_unit = defaultdict(list)
            for ident in sorted(intersection):
                unit, value = values[t, method][ident]
                by_unit[unit].append(value)
            avg = np.mean([np.mean(v) for v in by_unit.values()])
            ax.scatter(t, 100*avg, color=PALETTE.get(method), s=20)
            graph = getattr(ax, "_dir4_graph", defaultdict(list))
            graph[method].append((t, 100*avg))
            ax._dir4_graph = graph
    for method, xy in getattr(ax, "_dir4_graph", {}).items():
        ax.plot(*np.asarray(xy).T, label=NAMES.get(method, method), lw=1.9, color=PALETTE.get(method))
    if counts:
        ax.set_xticks([x[0] for x in counts])
        ax.set_xscale("log")
        ax.set_xticks([x[0] for x in counts], [f"{x[0]:g}" for x in counts])
        ax.minorticks_off()
        if len({paired for _,paired in counts}) > 1:
            ax.text(.02,.03,"Paired condition counts: " + " / ".join(str(n) for _,n in counts),
                    transform=ax.transAxes, fontsize=7)
    ax.grid(axis="y", color="#d8dee3", alpha=.8)
    ax.spines[["top", "right"]].set_visible(False)
    if xlabel:
        ax.set_xlabel("Paid wall-clock prefix (s)")


def pareto(directory, out, file_name, panels, methods):
    rows = score_rows(directory)
    if not rows:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5*len(panels),4.3),
                             constrained_layout=True, squeeze=False)
    for ax, (lane, metric, title, ylabel) in zip(axes.ravel(), panels):
        matrix(ax, [r for r in rows if r["lane"] == lane], metric, methods)
        ax.set(title=title, ylabel=ylabel)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(out/file_name, dpi=180, facecolor="white")
    plt.close(fig)


def montage(directory, out, name, *, measured=False):
    table = terminal(score_rows(directory))
    source = directory/"images.npz"
    if not source.is_file() or not table:
        return
    chosen = sorted({r["id"] for r in table if r["lane"] in (("fresnel",) if measured else ("base",))})
    methods = ("rff", "dbim_tv", "soft_cie_900", "dbim") if measured else ("true", "rff", "rff_q3", "dbim_tv", "soft_cie")
    idx = {(x["id"], x["method"]): x for x in table}
    fig, axes = plt.subplots(len(chosen), len(methods), figsize=(2.55*len(methods),2.55*len(chosen)),
                             constrained_layout=True, squeeze=False)
    with np.load(source, allow_pickle=False) as images:
        for (i, ident) in enumerate(chosen):
            for (j, method) in enumerate(methods):
                ax = axes[i,j]
                key = f"{ident}::{method}"
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    label = next(x["unit"] for x in table if x["id"] == ident)
                    if measured:
                        geom = "continuous" if ident.endswith("continuous") else "interleaved" if ident.endswith("interleaved") else "original array"
                        label = label.replace("fresnel_", "")+"\n"+geom
                    ax.set_ylabel(label, fontsize=8)
                if i == 0:
                    ax.set_title(NAMES.get(method, method.capitalize()), fontsize=10)
                if key not in images:
                    ax.text(.5, .5, "No audit", ha="center", transform=ax.transAxes)
                    continue
                limit = 4 if measured else 6.5
                chart = ax.imshow(images[key].T, origin="lower", cmap="magma", vmin=0, vmax=limit,
                                  interpolation="nearest")
                row = idx.get((ident, method))
                if row:
                    if measured and row.get("source") and row.get("receiver"):
                        value = float(row["source"]), float(row["receiver"])
                        annotation = f"Source {value[0]:.1%}   Rx {value[1]:.1%}"
                    elif row.get("material"):
                        annotation = f"L2 {float(row['material']):.1%}"
                    else:
                        annotation = f"Fit {float(row['train']):.1%}"
                    ax.set_xlabel(annotation, fontsize=8)
        if chosen:
            fig.colorbar(chart, ax=axes.ravel().tolist(), shrink=.7, label="Dielectric contrast χ")
    fig.savefig(out/name, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    source = args.scores
    pareto(source/"mac_ablation32", args.out, "mat_pareto.png",
           [("base", "material", "Five matched synthetic shapes", "Continuous material relative L2 (%)"),
            ("austria", "material", "Austria, six conditions of one template", "Continuous material relative L2 (%)")],
           ("rff", "dbim_tv", "soft_cie", "pixel_tv"))
    fresnel = source/"mac_fresnel2001_240s"
    if not (fresnel/"scores.csv").exists():
        fresnel = source/"mac_fresnel2001_first_subset"
    pareto(fresnel, args.out, "fresnel_pareto.png",
           [("fresnel", "source", "Fresnel 2001, unseen sources", "Complex field relative L2 (%)"),
            ("fresnel", "receiver", "Fresnel 2001, unseen receivers", "Complex field relative L2 (%)")],
           ("rff", "dbim_tv", "soft_cie_900", "dbim"))
    montage(source/"mac_ablation32", args.out, "materials32.png")
    montage(fresnel, args.out, "fresnel2001_maps.png", measured=True)
    montage(source/"mac_fresnel2005_90s", args.out, "fresnel2005_maps.png", measured=True)


if __name__ == "__main__":
    main()
