"""Make paired basin figures and independent continuum endpoint audits."""
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np

from analytic import slab, cylinder
from experiment import CAPS, DATA_TOL, MATERIAL_TOL, METHODS, NSTART, write_json


FOLDER = Path(__file__).resolve().parent
METHOD_NAMES = ("DBIM", "CIE", "Cayley-CIE", "Cayley-DR")
CMAP = ListedColormap(["#dfdfdf", "#247d65", "#d5ad35", "#8e465c", "#415773"])
NORM = BoundaryNorm(np.arange(-0.5, 5), CMAP.N)


def array(rows, variable):
    out = np.empty((NSTART, NSTART))
    for row in rows:
        out[int(row["i"]), int(row["j"])] = float(row[variable])
    return out


def extent(case):
    ux, uy = case.op.upper
    sx, sy = case.op.upper / (NSTART - 1)
    return -sx / 2, ux + sx / 2, -sy / 2, uy + sy / 2


def axes_style(ax, case):
    ax.plot(*case.truth, marker="*", ms=11, mfc="white", mec="#111111", mew=.8)
    ax.set_xlabel("$\\chi_1$ at start")
    ax.set_ylabel("$\\chi_2$ at start")


def basin_figure(label, rows, case, other_clock):
    fig, axes = plt.subplots(3, 4, figsize=(12.1, 9.2), layout="constrained")
    for depth, cap in enumerate(CAPS):
        for index, method in enumerate(METHODS):
            ax = axes[depth, index]
            values = array(rows[method], f"{other_clock}_{depth}_class")
            ax.imshow(values.T, cmap=CMAP, norm=NORM, origin="lower",
                      extent=extent(case), interpolation="nearest")
            ax.set_title(f"{METHOD_NAMES[index]}  ·  {cap * 1000:.0f} ms {other_clock}  ·  "
                         f"{np.count_nonzero(values == 1)}/{NSTART**2}", fontsize=10.1)
            axes_style(ax, case)
    labels = ("No eligible audit", "Strict success", "Physical fit, wrong material",
              "Stable wrong endpoint", "Wrong or unfinished")
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(CMAP.colors, labels)],
               loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    out = FOLDER / label / f"basin_{other_clock}.png"
    fig.savefig(out, dpi=165)
    plt.close(fig)


def terminal_figure(label, rows, case):
    fig, axes = plt.subplots(3, 4, figsize=(12.1, 8.5), layout="constrained")
    panels = (("selected_mismatch", "Audited train residual", -8.2, 0., "magma"),
              ("selected_matrel", "Selected material error", -7., .4, "viridis"),
              ("terminal_matrel", "Terminal material error", -7., .4, "viridis"))
    for depth, (key, title, vmin, vmax, color) in enumerate(panels):
        for ix, method in enumerate(METHODS):
            ax = axes[depth, ix]
            values = array(rows[method], key)
            image = ax.imshow(np.log10(np.maximum(values, 10**vmin)).T, cmap=color,
                              vmin=vmin, vmax=vmax, origin="lower",
                              extent=extent(case), interpolation="nearest")
            axes_style(ax, case)
            if not depth:
                ax.set_title(METHOD_NAMES[ix])
        fig.colorbar(image, ax=axes[depth], label=f"$\\log_{{10}}$ {title.lower()}", shrink=.79)
    fig.savefig(FOLDER / label / "terminal_errors.png", dpi=165)
    plt.close(fig)


def summary_figure(label, rows, case):
    fig, axes = plt.subplots(1, 4, figsize=(14.3, 3.6), sharex=True, sharey=True,
                             layout="constrained")
    for i, method in enumerate(METHODS):
        ax = axes[i]
        for status, color, label_value in (("stable_wrong", "#8e465c", "Stable wrong"),
                                            ("other", "#415773", "Other terminal")):
            points = [r for r in rows[method] if ((r["stable_wrong"] == "True")
                                                  == (status == "stable_wrong"))]
            if points:
                coords = np.array([[float(r["terminal_core"]), float(r["terminal_shell"])]
                                   for r in points])
                ax.scatter(*coords.T, s=13, alpha=.45, color=color, label=label_value)
        ax.plot(*case.truth, marker="*", ms=13, mfc="white", mec="#111111", mew=.8)
        ax.set_title(METHOD_NAMES[i])
        ax.set_xlim(*[0, case.op.upper[0]])
        ax.set_ylim(*[0, case.op.upper[1]])
        ax.set_aspect("equal")
        ax.set_xlabel("$\\chi_1$ at termination")
    axes[0].set_ylabel("$\\chi_2$ at termination")
    fig.savefig(FOLDER / label / "wrong_terminal_clusters.png", dpi=165)
    plt.close(fig)


def example_materials(label, rows, case):
    # Nearest non-truth grid point and fixed (.75, .25) fractional start.
    choices = np.stack(np.meshgrid(np.linspace(0, case.op.upper[0], NSTART),
                                   np.linspace(0, case.op.upper[1], NSTART),
                                   indexing="ij"), axis=-1)
    distance = np.linalg.norm((choices - case.truth) / case.op.upper, axis=-1)
    distance[distance < 1e-12] = np.inf
    nearest = np.unravel_index(np.argmin(distance), distance.shape)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4), layout="constrained")
    ticks = np.linspace(0, np.max(case.op.upper), 5)
    for depth, (i, j) in enumerate((nearest, (9, 3))):
        representations = [case.truth]
        titles = ["Truth"]
        for method, name in zip(METHODS, METHOD_NAMES):
            row = next(r for r in rows[method] if int(r["i"]) == i and int(r["j"]) == j)
            representations.append(np.array([float(row["selected_core"]),
                                              float(row["selected_shell"])]))
            titles.append(f"{name}  ·  {float(row['selected_mismatch']):.2g}")
        for idx, (point, caption) in enumerate(zip(representations, titles)):
            ax = axes[depth, idx]
            if label == "slab":
                x = np.linspace(-.22, 1.43, 450)[None]
                values = np.repeat(np.where((x >= 0) & (x < .73), point[0],
                                            np.where((x >= .73) & (x <= 1.21), point[1], 0)),
                                   65, axis=0)
                xy = (-.22, 1.43, 0., .235)
            else:
                x = np.linspace(-.9, .9, 400)
                xx, yy = np.meshgrid(x, x)
                r = np.hypot(xx, yy)
                values = np.where(r < .42, point[0], np.where(r < .70, point[1], 0.))
                xy = (-.9, .9, -.9, .9)
            image = ax.imshow(values, origin="lower", extent=xy, interpolation="nearest",
                              cmap="viridis", vmin=0, vmax=max(case.op.upper))
            ax.set_title(caption, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if idx == 0:
                ax.set_ylabel(f"Start ({choices[i, j, 0]:.2f}, {choices[i, j, 1]:.2f})")
    fig.colorbar(image, ax=axes, label="Real contrast", ticks=ticks, shrink=.88)
    fig.savefig(FOLDER / label / "same_scale_materials.png", dpi=165)
    plt.close(fig)


def endpoint_audit(label, rows, case):
    obs = case.reference(case.truth)
    norm = np.linalg.norm(obs)
    output, summary = [], {}
    dbim_success = {(int(r["i"]), int(r["j"])) for r in rows["dbim"]
                    if int(r["wall_2_class"]) == 1}
    for method in METHODS:
        metrics = rows[method]
        stable_bad = [r for r in metrics if r["stable_wrong"] == "True"]
        seeds_good = {(int(r["i"]), int(r["j"])) for r in metrics if int(r["wall_2_class"]) == 1}
        continuum_clean = 0
        maximum_fit_drift = 0.
        physical_prediction_discrepancy = []
        projected_gradient_wrong = 0
        for r in metrics:
            selected = np.array([float(r["selected_core"]), float(r["selected_shell"])])
            terminal = np.array([float(r["terminal_core"]), float(r["terminal_shell"])])
            analytical_picked = case.reference(selected)
            analytical_terminal = case.reference(terminal)
            fit = float(np.linalg.norm(analytical_picked - obs) / norm)
            fit_terminal = float(np.linalg.norm(analytical_terminal - obs) / norm)
            numerical = case.op.forward(selected)[0]
            discrepancy = float(np.linalg.norm(numerical - analytical_picked) / norm)
            physical_prediction_discrepancy.append(discrepancy)
            maximum_fit_drift = max(maximum_fit_drift, abs(float(r["selected_mismatch"]) - fit))
            terminal_pred, _, tangent = case.op.forward(terminal, tangent=True)
            gradient = (tangent.reshape(-1, tangent.shape[-1]).conj().T
                        @ (terminal_pred - obs).ravel()).real / (norm**2)
            residual_kkt = float(np.linalg.norm(np.clip(terminal - gradient, 0., case.op.upper)
                                                - terminal))
            stationary_wrong = (residual_kkt <= 1e-5 and fit_terminal > DATA_TOL
                                and float(r["terminal_matrel"]) > MATERIAL_TOL)
            projected_gradient_wrong += stationary_wrong
            strict = float(r["selected_matrel"]) <= MATERIAL_TOL and fit <= DATA_TOL
            continuum_clean += strict
            output.append(dict(method=method, i=r["i"], j=r["j"],
                               exact_residual=fit, exact_terminal_residual=fit_terminal,
                               continuum_strict=int(strict), relative_model_discrepancy=discrepancy,
                               kkt_residual=residual_kkt, stationary_wrong=int(stationary_wrong)))
        summary[method] = dict(
            strict_wall=[sum(int(r[f"wall_{i}_class"]) == 1 for r in metrics) for i in range(len(CAPS))],
            strict_cpu=[sum(int(r[f"cpu_{i}_class"]) == 1 for r in metrics) for i in range(len(CAPS))],
            exact_continuum_strict=continuum_clean, max_selected_fit_drift=maximum_fit_drift,
            max_relative_model_discrepancy=max(physical_prediction_discrepancy),
            wall_classes=dict(Counter(int(r["wall_2_class"]) for r in metrics)),
            terminal_stop=dict(Counter(r["stop"] for r in metrics)),
            stable_wrong_terminal_count=len(stable_bad),
            kkt_stationary_wrong_count=projected_gradient_wrong,
            stable_wrong_terminal_median_fit=float(np.median([float(r["terminal_fit"]) for r in stable_bad]))
            if stable_bad else None,
            median_selected_material=float(np.median([float(r["selected_matrel"]) for r in metrics])),
            median_selected_fit=float(np.median([float(r["selected_mismatch"]) for r in metrics])),
            median_forward_solves=float(np.median([float(r["forward_solves"]) for r in metrics])),
            median_wall=float(np.median([float(r["wall"]) for r in metrics])),
            median_cpu=float(np.median([float(r["cpu"]) for r in metrics])),
            total_wall=float(np.sum([float(r["wall"]) for r in metrics])),
            total_cpu=float(np.sum([float(r["cpu"]) for r in metrics])),
            median_setup_wall=float(np.median([float(r["setup_wall"]) for r in metrics])),
            saved_vs_dbim=sorted(seeds_good - dbim_success),
            dropped_vs_dbim=sorted(dbim_success - seeds_good),
        )
    with (FOLDER / label / "continuum_endpoints.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    write_json(FOLDER / label / "summary.json", summary)


def main():
    import sys
    for label, make in (("slab", slab), ("cylinder", cylinder)):
        if len(sys.argv) > 1 and label not in sys.argv[1:]:
            continue
        case = make()
        with (FOLDER / label / "metrics.csv").open() as handle:
            raw = list(csv.DictReader(handle))
        rows = {method: [r for r in raw if r["method"] == method] for method in METHODS}
        for clock in ("wall", "cpu"):
            basin_figure(label, rows, case, clock)
        terminal_figure(label, rows, case)
        summary_figure(label, rows, case)
        example_materials(label, rows, case)
        endpoint_audit(label, rows, case)


if __name__ == "__main__":
    main()
