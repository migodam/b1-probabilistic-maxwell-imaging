"""Plot conditional SRAP medians for the frozen budget and cohort."""
import argparse
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gates import ARRAYS, LEVELS, OBJECTS, metric, rows


HERE = Path(__file__).resolve().parent
LINES = (
    ("raw_profile", "Raw profile (B)", "#8f1638", "o", "-"),
    ("joint", "Joint", "#256b6a", "s", "-"),
    ("explicit", "Explicit inverse", "#223c64", "D", "-"),
    ("blind", "Nominal", "#846243", "v", "--"),
    ("oracle", "Oracle", "#825293", "^", "--"),
    ("blind_native", "Classical CIE nominal", "#a06c12", "P", ":"),
    ("oracle_native", "Classical CIE Oracle", "#617126", "X", ":"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="independent")
    parser.add_argument("--figure-dir", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    data = rows(HERE / f"{args.label}_metrics.csv")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    lookup = {(row["object_id"], int(row["r"]), int(row["noise_percent"]), row["method"]): row
              for row in data if row["object_id"] in OBJECTS and float(row["budget_seconds"]) == 4}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.5), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.28, wspace=.09)
    for r, axis in zip(ARRAYS, axes, strict=True):
        for method, label, color, marker, linestyle in LINES:
            bins = [[metric(lookup[obj, r, level, method], "inside") for obj in OBJECTS]
                    for level in LEVELS]
            points = [median(b) for b in bins]
            axis.plot(LEVELS, points, label=label, color=color, ls=linestyle,
                      marker=marker, lw=2.65 if method == "raw_profile" else 1.6, ms=6)
        axis.set_title(f"{r} addressed ports", loc="left", fontsize=12, weight="bold")
        axis.axhline(.35, color=".4", lw=1, ls=(0, (2, 3)))
        axis.set_xlabel("Launch-referenced noise (%)")
        axis.set_xticks(LEVELS)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Median inside relative L2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower left", bbox_to_anchor=(.06, .065),
               frameon=False, fontsize=9)
    fig.text(.09, .953, "Inside material error across 12 SRAP materials", fontsize=18, weight="bold")
    fig.text(.09, .913, "4 s per method, separate array medians. The horizontal line marks the .35 absolute gate.",
             fontsize=10)
    for ext in ("pdf", "png"):
        fig.savefig(args.figure_dir / f"inside_error_by_noise.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
