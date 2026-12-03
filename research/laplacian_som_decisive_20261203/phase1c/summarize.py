"""Summarize paired Phase 1C results and generate a standalone figure."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ["truncated", "feedback_m2", "global_gmres_total", "global_gmres"]
LABELS = ["Truncated", "Feedback (2 fine steps)", "GMRES (full-J work)", "GMRES (forward work)"]
COLORS = ["#718096", "#9E3A38", "#68558C", "#276D7A"]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def values(rows, column):
    return np.asarray([float(row[column]) for row in rows])


def med(rows, column):
    return float(np.nanmedian(values(rows, column)))


def bundle():
    all_rows = (read(ROOT / "results/metrics.csv") + read(ROOT / "results_total/metrics.csv")
                + read(ROOT / "results_exact/metrics.csv"))
    all_fd = sum((read(ROOT / result / "fd.csv") for result in ["results", "results_total", "results_exact"]), [])
    methods = ["full_lu", *METHODS, "exact_schur"]
    objects = sorted({row["view"].split("__")[0] for row in all_rows})
    columns = [
        "port_error_relative", "current_error_relative", "jac_relative_error", "weak_median_error",
        "weak_median_curvature", "gradient_angle", "gradient_angle_same_residual", "delta_relative_error",
        "state_residual_relative", "material_l2", "forward_green_rhs", "tangent_green_rhs",
    ]
    summary = {"unit": "six materials, archive snapshots and apertures paired"}
    for subset, tags in [("actual", ("50", "200")), ("offline_truth", ("truth",)), ("all", ("50", "200", "truth"))]:
        summary[subset] = {}
        for method in methods:
            selected = [row for row in all_rows if row["method"] == method and row["snapshot"] in tags]
            weak = sum(int(row["weak_modes"]) for row in selected)
            stats = {col: med(selected, col) for col in columns}
            stats["per_material_median_jacobian_relative"] = {
                obj: med(matched, "jac_relative_error")
                for obj in objects if (matched := [r for r in selected if r["view"].split("__")[0] == obj])}
            stats["conditions"] = len(selected)
            stats["weak_modes"] = weak
            stats["weak_signed_lost"] = sum(int(row["weak_signed_lost"]) for row in selected)
            stats["weak_norm_lost"] = sum(int(row["weak_lost"]) for row in selected)
            stats["forward_and_tangent_median_cpu_s"] = float(np.nanmedian(values(selected, "forward_cpu")
                                                                           + values(selected, "tangent_cpu")))                 if method != "exact_schur" else None
            stats["within_aperture_poststep_fit_wins_over_start"] = sum(
                float(row["end_fit_white"]) < float(row["start_fit_white"]) for row in selected)
            stats["rows_material_improved"] = sum(
                float(row["material_l2"]) < float(row["start_material_l2"]) for row in selected)
            summary[subset][method] = stats
    for subset, tags in [("actual", ("50", "200")), ("offline_truth", ("truth",)), ("all", ("50", "200", "truth"))]:
        lookup = {(row["view"], row["snapshot"], row["method"]): row for row in all_rows if row["snapshot"] in tags}
        comparisons = {}
        for baseline in ["truncated", "global_gmres_total", "global_gmres"]:
            comparisons[baseline] = {}
            for col in ["jac_relative_error", "delta_relative_error", "weak_median_error", "port_error_relative",
                        "end_fit_white", "material_l2", "held_rx_src_fit_rel"]:
                per_obj = {}
                win_rows = eligible = 0
                for obj in objects:
                    diff = np.asarray([
                        float(row[col]) - float(lookup[(view, tag, baseline)][col])
                        for (view, tag, m), row in lookup.items()
                        if m == "feedback_m2" and view.split("__")[0] == obj])
                    keep = diff[np.isfinite(diff)]
                    if keep.size:
                        per_obj[obj] = float(np.median(keep))
                        win_rows += int((keep < 0).sum())
                        eligible += int(keep.size)
                comparisons[baseline][col] = dict(material_wins=sum(x < 0 for x in per_obj.values()),
                                                  material_n=len(per_obj), row_wins=win_rows,
                                                  rows_eligible=eligible, per_material_median_differences=per_obj)
        summary[subset]["feedback_paired"] = comparisons
    summary["FD_max_relative"] = {
        method: float(values([row for row in all_fd if row["method"] == method], "relative_error").max())
        for method in methods
    }
    summary["exact_schur_max"] = {
        col: float(values([row for row in all_rows if row["method"] == "exact_schur"], col).max())
        for col in ["jac_relative_error", "port_error_relative", "state_residual_relative",
                    "current_error_relative", "delta_relative_error"]
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return all_rows, summary, objects


def show(rows, summary, objects):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, panels = plt.subplots(2, 2, figsize=(11.8, 8.2), layout="constrained")
    for ax, mode in zip(panels[0], ["actual", "offline_truth"]):
        width = .18
        for k, (method, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
            medians = summary[mode][method]["per_material_median_jacobian_relative"]
            ax.bar(np.arange(len(objects)) + (k - 1.5) * width, [medians[obj] for obj in objects],
                   width=width, color=color, label=label)
        ax.set_xticks(np.arange(len(objects)), [o.replace("_", " ") for o in objects], rotation=19)
        ax.set_yscale("log")
        ax.axhline(1, lw=1, color="#222222", alpha=.55)
        ax.set_ylabel("Relative error of whitened Jacobian")
        ax.set_title("Archived CIE snapshots (50 and 200)" if mode == "actual" else "Coarse representation of truth (offline)")
        ax.grid(axis="y", alpha=.22)

    spectrum_view, spectrum_tag = "closed_shell__half", "50"
    main = np.load(ROOT / "results/spectra" / f"{spectrum_view}__{spectrum_tag}.npz")
    extra = np.load(ROOT / "results_total/spectra" / f"{spectrum_view}__{spectrum_tag}.npz")
    left = panels[1, 0]
    left.axhspan(2, 10, color="#C7D9CF", alpha=.45)
    left.plot(3.2 * main["reference"], color="#202020", lw=1.4, label="Full LU")
    for method, label, color in zip(METHODS, LABELS, COLORS):
        source = extra if method == "global_gmres_total" else main
        left.plot(3.2 * source[method], color=color, alpha=.9, lw=1.1, label=label)
    left.set(title="Closed shell, half aperture, step 50", xlabel="Singular-value index",
             ylabel="Prior-step whitened response", ylim=(1e-4, None), yscale="log")
    left.legend(loc="lower left", frameon=False, fontsize=8)

    right = panels[1, 1]
    sel = [r for r in rows if r["snapshot"] in {"50", "200"}]
    for method, label, color in zip(METHODS, LABELS, COLORS):
        selected = [r for r in sel if r["method"] == method]
        total = values(selected, "forward_cpu") + values(selected, "tangent_cpu")
        right.scatter(total * 1e3, values(selected, "jac_relative_error"),
                      c=color, alpha=.62, s=15, label=label)
    right.set(title="Whole Jacobian cost on archived CIE snapshots", xlabel="Forward + Jacobian CPU time (ms)",
              ylabel="Relative Jacobian error", xscale="log", yscale="log")
    right.grid(alpha=.22)
    fig.savefig(ROOT / "phase1c_tangent.png", dpi=170)


def show_spatial():
    views = ["weak_dual__full", "closed_shell__half", "graded_core__full"]
    fig, axes = plt.subplots(len(views), 5, figsize=(11.7, 7.2), layout="constrained")
    labels = ["Coarse truth", "CIE step 50", "LU update", "Feedback update", "GMRES update"]
    for i, view in enumerate(views):
        with np.load(ROOT / "results/spectra" / f"{view}__50.npz") as data:
            maps = [data["chi_true"], data["chi"], data["full_lu_delta"], data["feedback_m2_delta"], data["global_gmres_delta"]]
        for j, (ax, label, grid) in enumerate(zip(axes[i], labels, maps)):
            if j < 2:
                im_material = ax.imshow(grid.reshape(32, 32), cmap="viridis", vmin=0, vmax=6)
            else:
                im_update = ax.imshow(grid.reshape(32, 32), cmap="RdBu_r", vmin=-.45, vmax=.45)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(view.replace("__", "\n").replace("_", " "))
    fig.colorbar(im_material, ax=axes[:, :2], shrink=.65, label="Material contrast χ")
    fig.colorbar(im_update, ax=axes[:, 2:], shrink=.65, label="One-step change Δχ (color clipped)")
    fig.savefig(ROOT / "phase1c_material.png", dpi=170)


if __name__ == "__main__":
    show(*bundle())
    show_spatial()
