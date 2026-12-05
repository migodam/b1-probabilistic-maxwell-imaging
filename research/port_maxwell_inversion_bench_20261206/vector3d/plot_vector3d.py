"""Plot paired errors, paid prefixes, and three material cuts in the 3D pilot."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from run_vector3d import OUT


def quality_cost(data, out):
    rows = data["records"]
    colors = {"no_feedback": "#B6583A", "full": "#286488", "point": "#477958"}
    desc = {"no_feedback": "No feedback", "full": "Full", "point": "Point"}
    fig, axs = plt.subplots(1, 3, figsize=(13.3, 5.9), layout="constrained")
    metrics = [
        ("material_relative_l2", "Tensor contrast L2"),
        ("exact_loaded_waves", "Held Rx/Tx · full-state replay"),
    ]
    for col, (key, title) in enumerate(metrics):
        ax = axs[col]
        for index, row in enumerate(rows):
            def value(front):
                answer = row["arms"][f"{front}__analytic_trf"]
                score = answer[key]
                return 100 * (score["held"]["relative_l2"] if isinstance(score, dict) else score)

            values = [value(front) for front in desc]
            ax.hlines(index, min(values), max(values), color="#C3C9CE", linewidth=1.2, zorder=1)
            for front, score in zip(desc, values):
                ax.scatter(score, index, color=colors[front], s=34,
                           label=desc[front] if index == 0 else None, zorder=2)
        ax.set(xlabel="Relative error (%)", title=title, ylim=(len(rows)-.5, -.5))
        candidates = []
        for row in rows:
            tag, num = row["contract"]["observation_id"].split("__")[1:]
            candidates.append(f"{tag.removeprefix('parity_').replace('_', ' ')} {num[-2:]}")
        ax.set_yticks(np.arange(len(rows)), labels=candidates if not col else [])
        ax.grid(axis="x", alpha=.2)
    axs[0].legend(loc="lower right", fontsize=8, frameon=False)

    axis = axs[2]
    sample = next(row for row in rows if row["contract"]["layout"] == "close_tuned")
    for front in ("full", "no_feedback"):
        for backend, style, marker in (("analytic_trf", "-", "o"), ("powell", "--", "s")):
            arm = sample["arms"][f"{front}__{backend}"]
            path = arm["audit_path"]
            cost = [1000 * item["online_wall_s"] for item in path] + [1000 * arm["wall_s"]]
            error = [100 * item["audit_held"]["relative_l2"] for item in path] + [
                100 * arm["exact_loaded_waves"]["held"]["relative_l2"]
            ]
            backend_label = "TRF" if backend == "analytic_trf" else "Powell"
            axis.plot(cost, error, color=colors[front], marker=marker, markersize=4,
                      linewidth=1.2, linestyle=style, label=f"{desc[front]} · {backend_label}")
    axis.set(xlabel="Online wall time (ms)", ylabel="Relative held-wave error (%)",
             title="Close tuned · paid trajectory", xscale="log", yscale="log")
    axis.legend(frameon=False, fontsize=8)
    axis.grid(alpha=.24)
    fig.savefig(out / "vector3d_quality_cost.png", dpi=175)
    plt.close(fig)


def cuts(out):
    arrays = np.load(out / "scored_reconstruction_arrays.npz")
    oid = "pmv26c__close_tuned__obs01"
    coordinates = arrays[f"{oid}__cells"]
    occupancy = arrays[f"{oid}__occupancy"]
    origin = coordinates.min(axis=0) - 2
    side = coordinates.max(axis=0) - origin + 3
    cross = arrays[f"{oid}__truth_chi"][0, 1].real
    fields = {"Reference": occupancy * cross}
    for label, arm in [("No feedback", "no_feedback"), ("Full", "full"), ("Point", "point")]:
        fields[label] = arrays[f"{oid}__{arm}__analytic_trf__chi_cell"][:, 0, 1].real
    dims = coordinates - origin
    center = np.round(np.average(dims, weights=occupancy, axis=0)).astype(int)
    fig, axes = plt.subplots(3, 4, figsize=(9.5, 6.7), layout="constrained")
    limits = Normalize(vmin=0, vmax=.85)
    for col, (label, flat) in enumerate(fields.items()):
        volume = np.zeros(side)
        volume[tuple(dims.T)] = flat
        for axis in range(3):
            ax = axes[axis, col]
            image = ax.imshow(np.take(volume, center[axis], axis=axis).T, origin="lower",
                              cmap="magma", norm=limits, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if axis == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(("YZ", "XZ", "XY")[axis])
    fig.colorbar(image, ax=axes[:, -1], label=r"$\mathrm{Re}\,\chi_{xy}$", shrink=.75)
    fig.savefig(out / "vector3d_material_cuts.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = json.loads((args.out / "results_vector3d.json").read_text())
    quality_cost(data, args.out)
    cuts(args.out)


if __name__ == "__main__":
    main()
