"""Compare completed Touchstone replay runs and optionally archive their raw input files."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench import read_json, write_json


def worst(report):
    return max(x["raw_full"]["max_pct"] for x in report["independent"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("touchstone", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dwell = read_json(args.output/"series_dwell.json")["rows"]
    rows = {}
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.45), layout="constrained")
    for index, n in enumerate((2, 4)):
        root = args.touchstone/f"n{n}"
        h2 = root/"regime_ii"
        loads = read_json(root/"offline/board.json")
        repeated = read_json(root/"repeat/covariance.json")
        cases = {
            "native": (h2/"score.json", h2/"fitted/solve.json"),
            "stale": (h2/"stale_score.json", h2/"stale/solve.json"),
            "sol": (h2/"sol_score.json", h2/"sol/solve.json"),
            "series": (root/"regime_iii/score.json", root/"regime_iii/fitted/solve.json"),
        }
        extra = args.touchstone/f"n{n}_witness"/"regime_iii"
        cases["series_witness"] = (extra/"score.json", extra/"fitted/solve.json")
        with np.load(root/"offline/board.npz", allow_pickle=False) as d:
            f = d["frequency_hz"]/1e9
        record = {"repeat_max_pct": repeated["repeat_max_pct"],
                  "repeat_bias_max_pct": repeated["bias_max_pct"],
                  "max_pair_replay_diagonal_spread": max(
                      value.get("max_pair_diagonal_spread", 0.) for value in loads["board_s_audit"].values()
                  )}
        methods = {"native": ("Native 5+1", "#347453"), "sol": ("Per-port SOL", "#336b91"),
                   "stale": ("Stale SOLT", "#b95225")}
        for key, (result, diagnostics) in cases.items():
            score, solve = read_json(result), read_json(diagnostics)
            record[key] = {
                "max_raw_pct": worst(score), "delta_q_max_pct": score["delta_q_y"]["max_pct"],
                "input_sigma_max": score["passivity"]["raw_sigma_max"],
                "bare_sigma_max": score["passivity"]["bare_sigma_max"],
                "predicted_sigma_max": max(score["passivity"]["held_predicted_sigma_max"].values()),
                "fit_errors_ghz": sorted({x["ghz"] for x in solve["errors"]}),
                "total_solver_seconds": solve["seconds"],
                "fallback_bins": sum(bool(x.get("chart", {}).get("fallback")) for x in solve["freq_diagnostics"]),
            }
            if key in methods:
                per_f = np.max(np.stack([info["raw_full"]["per_frequency_pct"]
                                         for info in score["independent"].values()]), axis=0)
                name, color = methods[key]
                axes[index].plot(f, per_f, label=name, color=color, linewidth=1.65)
        rows[f"n{n}"] = record
        axes[index].axhline(2, linestyle="--", color="#444", linewidth=1, label="2% go")
        axes[index].set(title=f"{'A' if n == 2 else 'B'} · {n}-port bent-cable replay",
                        xlabel="Frequency (GHz)", ylabel="Worst held raw-wave error (%)", yscale="log")
    for n, color in [(2, "#336b91"), (4, "#b95225")]:
        for extra in (False, True):
            values = [max(x["delta_q_max_pct"] for x in dwell if x["dwell_multiplier"] == k
                          and x["ports"] == n and x["third_arm"] == extra) for k in (1,4,16)]
            axes[2].plot([1,4,16], values, color=color, linestyle="-" if extra else ":",
                         marker="o", label=f"{n}p · {'3 arms' if extra else '2 arms'}")
    axes[2].axhline(5, linestyle="--", color="#444", linewidth=1, label="5% go")
    axes[2].set(title="C · Frozen series-state noise check", xlabel="Equivalent dwell multiplier",
                ylabel="Worst DUT-plane ΔY error (%)", xscale="log", xticks=[1,4,16], xticklabels=[1,4,16])
    for ax in axes:
        ax.grid(alpha=.23, which="both")
        ax.legend(frameon=False, fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(args.output/f"touchstone_replay.{extension}", dpi=190)
    write_json(args.output/"touchstone_replay.json", rows)

    if args.pack:
        with ZipFile(args.output/"touchstone_examples.zip", "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for file in sorted(args.touchstone.rglob("*")):
                rel = file.relative_to(args.touchstone)
                raw_dir = len(rel.parts) > 1 and (
                    rel.parts[1] in ("offline", "repeat") or any(d in rel.parts for d in ("legal", "held"))
                )
                is_touchstone = file.suffix.lstrip(".") in ("s1p", "s2p", "s4p", "s8p")
                input_meta = file.name in ("manifest.json", "stale.json", "sol.json", "true_delta.npz")
                if file.is_file() and raw_dir and (is_touchstone or input_meta):
                    archive.write(file, Path("touchstone")/rel)


if __name__ == "__main__":
    main()
