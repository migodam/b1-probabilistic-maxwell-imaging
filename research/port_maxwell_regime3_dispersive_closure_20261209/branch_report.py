"""Render source-local scientific figures from the recorded branch CSV files."""

import argparse
import csv
import json
from pathlib import Path

from branch_history import HERE, np
from branch_study import ARTIFACTS, write_csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def witness_tables(evidence, artifacts):
    inputs = (
        ("branch_study_frequencies.csv", "third_arm_band_gls", "resistance"),
        ("branch_common_gls_frequencies.csv", "fixed_covariance_band_gls", "0.5"),
        ("branch_noise_frequencies.csv", "third_arm_band_gls", "0.5"),
    )
    flags = []
    columns = ("ports", "dut", "arm", "dwell", "stress", "frequency_ghz", "method", "wrong_branch",
               "ab_competitive", "witness_accepted_candidates", "witness_separation_sigma", "q_delta_error_pct",
               "held_wave_max_pct", "nearest_other_root_rel")
    for name, method, arm in inputs:
        records = get(artifacts / name)
        flags.extend({key: row[key] for key in columns}
                     for row in records if row["arm"] == arm and row["method"] == method
                     and row["witness_rejected_all"] == "True")
    write_csv(evidence / "branch_witness_flags.csv", flags)
    noise = get(evidence / "branch_noise_objects.csv")
    summaries = []
    for seed in ("noise60191", "noise70301"):
        for width in ("2", "4"):
            for dwell in ("1", "2"):
                rows = [r for r in noise if (r["stress"], r["ports"], r["dwell"], r["method"])
                        == (seed, width, dwell, "third_arm_band_gls")]
                elapsed = [float(r["elapsed_total_s"]) for r in rows]
                summaries.append({
                    "seed_group": seed, "ports": int(width), "dwell": int(dwell), "dut_count": len(rows),
                    "per_dut_elapsed_seconds_min_median_max": [min(elapsed), float(np.median(elapsed)), max(elapsed)],
                    "worst_q_delta_error_pct": max(float(r["q_delta_max_pct"]) for r in rows),
                    "wrong_branch_bins": sum(int(r["wrong_branch_bins"]) for r in rows),
                    "competition_bins": sum(int(r["retained_competitive_bins"]) for r in rows),
                    "absolute_unaccepted_bins": sum(int(r["witness_rejected_all_bins"]) for r in rows),
                    "absolute_unaccepted_with_competitors": sum(
                        r["stress"] == seed and r["ports"] == width and r["dwell"] == dwell
                        and r["ab_competitive"] == "True" for r in flags),
                })
    (evidence / "branch_noise_summary.json").write_text(json.dumps({
        "timing_scope": "Per-DUT concurrent wall time for five-anchor chart, branch selection, GLS and band solve",
        "rows": summaries,
    }, indent=2) + "\n")


def plot(evidence):
    main = get(evidence/"branch_study_objects.csv")
    path = get(evidence/"branch_paths_objects.csv")
    common = get(evidence/"branch_common_gls_objects.csv")
    design = get(evidence/"branch_nominal_design_frequencies.csv")
    plt.rcParams.update({"font.size": 10, "figure.dpi": 145, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .24})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    settings = (
        ("ab", "historical_ab", main, "A/B per bin", "#52687a", "o"),
        ("ab", "continued_ab_gls", path, "A/B tracked + GLS", "#067b67", "^"),
        ("resistance", "third_arm_local_gls", main, "68.1 Ω local GLS", "#c07529", "s"),
        ("resistance", "third_arm_band_gls", main, "68.1 Ω band GLS", "#ac493c", "D"),
        ("0.5", "fixed_covariance_local_gls", common, "0.5 pF local GLS", "#8071b3", "v"),
        ("0.5", "fixed_covariance_band_gls", common, "0.5 pF band GLS", "#205aa1", "P"),
    )
    for n, ax in zip(("2", "4"), axes, strict=True):
        ax.axhline(5., color="black", linewidth=1, linestyle=":", label="5% gate")
        for arm, method, rows, label, color, marker in settings:
            grouped = [
                [float(r["q_delta_max_pct"]) for r in rows
                 if (r["ports"], r["arm"], r["method"], r["dwell"]) == (n, arm, method, str(d))]
                for d in (1, 2, 4, 16)
            ]
            assert all(len(x) == 3 for x in grouped)
            ax.plot((1, 2, 4, 16), [max(x) for x in grouped], color=color, marker=marker,
                    label=label, linewidth=1.6, markersize=4.5)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks((1, 2, 4, 16), ("1×", "2×", "4×", "16×"))
        ax.set_xlabel("Receiver integration multiplier")
        ax.set_title(f"{n} ports  ·  3 DUTs")
    axes[0].set_ylabel("Worst differential bare-q error (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.savefig(evidence/"branch_integration_tradeoff.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
    colors = {"resistance": "#9b4f3d", "0.5": "#156c93", "1.0": "#50945c"}
    for arm, label in (("resistance", "68.1 Ω"), ("0.5", "0.5 pF"), ("1.0", "1.0 pF")):
        rows = [r for r in design if r["ports"] == "4" and r["arm"] == arm and r["load"] == "matched"]
        f = [float(r["frequency_ghz"]) for r in rows]
        axes[0].plot(f, [abs(float(r["c_vs_b_phase_deg"])) for r in rows], label=label, color=colors[arm])
        axes[1].plot(f, [float(r["sigma_min_abc"]) for r in rows], label=label, color=colors[arm])
    for a in axes:
        a.axvspan(3.5, 4, color="#879caa", alpha=.14)
        a.set_xlabel("Frequency (GHz)")
    axes[0].set_ylabel("Absolute C-to-B contrast phase (°)")
    axes[1].set_ylabel("Stacked raw-wave minimum singular value")
    axes[1].legend(loc="upper right", frameon=False)
    fig.savefig(evidence/"branch_nominal_tradeoff.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=HERE/"evidence")
    cli.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = cli.parse_args()
    witness_tables(args.evidence, args.artifacts)
    plot(args.evidence)
