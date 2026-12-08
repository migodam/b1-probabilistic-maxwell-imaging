"""Summarize matched noisy/clean runs and render the Experiment A figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from observations import CASES, GRID, LEVELS, SEEDS, STEPS, load


METHODS = {"tsom": "TSOM", "cie": "CIE-TSOM"}
COLORS = {"tsom": "#24578c", "cie": "#b45429"}
STYLES = {0.001: ":", 0.01: "-", 0.02: "--"}
TAIL_FIRST = 181
PLOT_SEED = SEEDS[0]


def trajectory_name(level, seed):
    return "clean" if level == 0 else f"noise{100 * level:g}_seed{seed}"


def expected_runs(folder):
    yield "main", 0.0, 0
    for level in LEVELS:
        for seed in SEEDS:
            yield "main", level, seed
    if any(folder.glob("damp_*")):
        yield "damped", 0.0, 0
        for seed in SEEDS:
            yield "damped", 0.01, seed


def trace_values(trace, key):
    return np.asarray([step[key] for step in trace], dtype=float)


def summarize(
    folder, case, method, arm, level, seed, truth, coeff_map, info,
):
    row = {
        "case": case,
        "contrast": CASES[case],
        "method": method,
        "arm": arm,
        "noise_pct": 100 * level,
        "seed": seed,
        "status": "missing_trace",
    }
    name = trajectory_name(level, seed)
    base = folder / (f"damp_{name}" if arm == "damped" else name)
    trace_path = base.with_suffix(base.suffix + ".json")
    array_path = base.with_suffix(base.suffix + ".npz")
    if not trace_path.is_file():
        return row, None
    try:
        record = json.loads(trace_path.read_text())
        trace, meta = record["trace"], record["meta"]
        k = trace_values(trace, "k")
    except (ValueError, KeyError, TypeError, OSError) as error:
        row.update(status="unreadable_trace", issue=str(error))
        return row, None

    row.update(
        beta=meta["beta"] or 0.0,
        noise_actual=meta["noise_actual"],
        recorded_steps=int(k[-1]) if k.size else 0,
        stop_reason=meta["stop_reason"],
        online_wall_s=meta["setup_online_and_loop_s"],
        trace_and_diagnostics_wall_s=meta["diagnostic_s"],
        iterative_G_columns=meta["actual_G_columns"],
        iterative_dense_volume_actions_per_step=meta["native_fourier_dense_actions_per_step"],
        iterative_dense_receiver_actions_per_step=meta.get("reduced_receiver_actions_per_step", 3),
        shared_setup_G_columns=info["G_setup_columns"],
        shared_setup_S_columns=info["S_setup_columns"],
        shared_setup_wall_s=info["setup_s"],
    )
    if meta["damping"] is not None:
        row.update(zip(("damping_factor", "damping_from_update", "damping_until_update"), meta["damping"]))
    if not np.array_equal(k, np.arange(STEPS + 1)):
        row.update(status="incomplete_trace")
        return row, None
    physical = ("material_error", "inside_error", "background_norm", "current_error",
                "field_error", "data_residual", "original_residual", "original_rel_j")
    measured = ("g_x", "g_J", "g_Jd", "g_Ja") if level else ()
    metrics = {key: trace_values(trace, key) for key in (*physical, *measured)}
    if not all(np.all(np.isfinite(values)) for values in metrics.values()):
        failed = [np.flatnonzero(~np.isfinite(values))[0]
                  for values in metrics.values() if np.any(~np.isfinite(values))]
        row.update(status="nonfinite_trace", first_nonfinite_step=int(min(failed)))
        return row, None
    if not array_path.is_file():
        row.update(status="missing_state")
        return row, None
    with np.load(array_path, allow_pickle=False) as state:
        x, a = state["x"], state["A"]
    if x.shape[0] != k.size or a.shape[0] != k.size:
        row.update(status="incomplete_state")
        return row, None
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(a)):
        row.update(status="nonfinite_state")
        return row, None

    sx = np.linalg.norm(truth["x"])
    sj = np.linalg.norm(truth["j"][:, :16])
    x_motion = np.linalg.norm(x[-1] - x[TAIL_FIRST]) / sx
    j_motion = np.linalg.norm(coeff_map @ (a[-1] - a[TAIL_FIRST])) / sj
    row.update(status="complete", tail_from_k=TAIL_FIRST, tail_until_k=STEPS,
               x_scale=sx, J_scale=sj, tail_x_motion=x_motion, tail_J_motion=j_motion)
    row.update({f"final_{key}": values[-1] for key, values in metrics.items() if key in physical})
    for key in ("g_x", "g_J", "g_Ja") if level else ():
        values = metrics[key]
        peak = int(np.argmax(values))
        endpoint = float(values[-1])
        tail = values[TAIL_FIRST:]
        median, span = float(np.median(tail)), float(np.ptp(tail))
        row.update({
            f"{key}_peak": float(values[peak]),
            f"{key}_peak_k": peak,
            f"{key}_final": endpoint,
            f"{key}_peak_to_final": float(values[peak] / endpoint) if endpoint else None,
            f"{key}_tail_median": median,
            f"{key}_tail_span": span,
            f"{key}_tail_rel_span": span / median if median else (0.0 if not span else None),
        })
    if level:
        row["g_Jd_final"] = float(metrics["g_Jd"][-1])
        row["tail_stable"] = bool(x_motion < 0.01 and j_motion < 0.01 and all(
            row[f"{key}_tail_rel_span"] is not None and row[f"{key}_tail_rel_span"] < 0.10
            for key in ("g_x", "g_J")
        ))
        summed = np.hypot(metrics["g_Jd"], metrics["g_Ja"])
        row["current_decomposition_rel_error"] = (float(np.linalg.norm(metrics["g_J"] - summed))
                                                  / max(float(np.linalg.norm(summed)), 1e-300))
    return row, {"metrics": metrics, "final_x": x[-1].copy()}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def figure_gains(destination, runs):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.0), sharex=True, sharey="row")
    k = np.arange(STEPS + 1)
    for col, (case, contrast) in enumerate(CASES.items()):
        axes[0, col].set_title(fr"Austria  $\chi={contrast:g}$")
        axes[1, col].set_xlabel("Iteration")
        for row, key in enumerate(("g_x", "g_J")):
            ax = axes[row, col]
            ax.grid(alpha=0.2)
            for method, color in COLORS.items():
                for level, style in STYLES.items():
                    paired = [runs[(case, method, level, seed)]["metrics"][key] for seed in SEEDS
                              if (case, method, level, seed) in runs]
                    if not paired:
                        continue
                    values = np.stack(paired)
                    ax.fill_between(k, values.min(0), values.max(0), color=color, alpha=0.10)
                    ax.plot(k, np.median(values, axis=0), color=color, linestyle=style, linewidth=1.6)
            ax.axvspan(TAIL_FIRST, STEPS, color="black", alpha=0.04)
    axes[0, 0].set_ylabel(r"Material gain $g_x$")
    axes[1, 0].set_ylabel(r"Current gain $g_J$")
    legend = [Line2D([], [], color=color, label=METHODS[method]) for method, color in COLORS.items()]
    legend += [Line2D([], [], color="#555", linestyle=style, label=f"{100 * level:g}% noise")
               for level, style in STYLES.items()]
    fig.suptitle("The same measurement error is reused at every iteration", y=0.98)
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=5, frameon=False)
    fig.subplots_adjust(left=0.09, bottom=0.10, right=0.99, top=0.82, wspace=0.16, hspace=0.14)
    fig.savefig(destination / "noise_gains.png", dpi=170)
    plt.close(fig)


def figure_materials(destination, runs, observations):
    fig, axes = plt.subplots(5, 3, figsize=(9, 12), layout="constrained")
    display = (("Reference", None, 0.0), ("TSOM clean", "tsom", 0.0),
               ("CIE-TSOM clean", "cie", 0.0), ("TSOM 1% noise", "tsom", 0.01),
               ("CIE-TSOM 1% noise", "cie", 0.01))
    image = None
    for col, (case, contrast) in enumerate(CASES.items()):
        truth = observations[case]
        half_width = float(truth["width"]) / 2
        for row, (label, method, level) in enumerate(display):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(fr"$\chi={contrast:g}$")
            run = runs.get((case, method, level, PLOT_SEED if level else 0))
            material = truth["x"] if method is None else (run["final_x"] if run else None)
            if material is None:
                ax.text(0.5, 0.5, "Unavailable", transform=ax.transAxes, ha="center")
                continue
            image = ax.imshow(material.reshape(GRID, GRID), origin="lower", cmap="viridis",
                              extent=(-half_width, half_width, -half_width, half_width),
                              interpolation="nearest", vmin=0.0, vmax=6.0)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label=r"Material contrast $\chi$", shrink=0.72)
    fig.suptitle(f"Iteration {STEPS} material maps · 1% noise seed {PLOT_SEED}")
    fig.savefig(destination / "reconstructions.png", dpi=170)
    plt.close(fig)


def figure_residuals(destination, runs):
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.1), sharex=True, sharey="row")
    keys = ("material_error", "data_residual", "original_residual")
    labels = ("Material relative error", "Fitted-port residual", "Original Maxwell residual / $J_*$")
    k = np.arange(STEPS + 1)
    for col, (case, contrast) in enumerate(CASES.items()):
        axes[0, col].set_title(fr"Austria  $\chi={contrast:g}$")
        axes[-1, col].set_xlabel("Iteration")
        for row, key in enumerate(keys):
            ax = axes[row, col]
            ax.grid(alpha=0.2)
            for method, color in COLORS.items():
                for level, style in ((0.0, "-"), (0.01, "--")):
                    run = runs.get((case, method, level, PLOT_SEED if level else 0))
                    if run:
                        ax.plot(k, run["metrics"][key], color=color, linestyle=style, linewidth=1.6)
    for ax, label in zip(axes[:, 0], labels, strict=True):
        ax.set_ylabel(label)
    legend = [Line2D([], [], color=color, label=METHODS[method]) for method, color in COLORS.items()]
    legend += [Line2D([], [], color="#555", linestyle=style, label=label)
               for style, label in (("-", "Clean"), ("--", f"1% noise · seed {PLOT_SEED}"))]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.09, bottom=0.08, right=0.99, top=0.87, wspace=0.15, hspace=0.16)
    fig.savefig(destination / "residual_trajectories.png", dpi=170)
    plt.close(fig)


def main(root, output):
    observations = {case: load(root / "observations", case) for case in CASES}
    with np.load(root / "observations/dictionary.npz", allow_pickle=False) as shared:
        coeff_map = shared["R"]
        info = json.loads(str(shared["info"]))
    rows, runs = [], {}
    for case, truth in observations.items():
        for method in METHODS:
            folder = root / "runs" / case / method
            for arm, level, seed in expected_runs(folder):
                row, run = summarize(folder, case, method, arm, level, seed, truth, coeff_map, info)
                rows.append(row)
                if run and arm == "main":
                    runs[(case, method, level, seed)] = run
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results_summary.csv", rows)
    figure_gains(figures, runs)
    figure_materials(figures, runs, observations)
    figure_residuals(figures, runs)

    complete = [row for row in rows if row["status"] == "complete"]
    main_noisy = [row for row in complete if row["arm"] == "main" and row["noise_pct"]]
    print(f"{len(complete)}/{len(rows)} trajectories complete, including {len(main_noisy)} main noisy")
    print(f"{sum(row['tail_stable'] for row in main_noisy)} main noisy stable tail windows")
    for row in rows:
        if row["status"] != "complete":
            print(row["case"], row["method"], row["arm"], row["noise_pct"], row["seed"], row["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    main(arguments.artifacts, arguments.output)
