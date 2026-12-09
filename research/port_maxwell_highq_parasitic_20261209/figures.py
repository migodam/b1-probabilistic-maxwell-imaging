"""Build publication figures from the saved, independently scored experiment."""

import argparse
import csv
from pathlib import Path

from window import CODES, LOSSES, RESISTANCES, SNRS, read_json, read_npz

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm
import numpy as np

NAMES = {
    "weak": "Parent open PEC", "near": "Near-field open PEC", "closed": "First enclosure",
    "dual": "Dual-band open PEC", "closed_modal": "Qualified dual-band PEC",
    "near_ref12": "Near-field fine-grid replay", "highq": "Single-band modal PEC",
}
METHOD_NAMES = {"full": "12-port VNA", "native": "Port–Maxwell",
                "virtual": "Virtual VNA", "static": "Fixed loads"}
COLORS = {"weak": "#657482", "near": "#027a76", "closed": "#927751",
          "dual": "#2854a0", "closed_modal": "#a14d32", "highq": "#8b4b90"}
SHORT_LABELS = {"weak": "Parent\nPEC", "near": "Near-field\nPEC", "closed": "First\nenclosure",
                "dual": "Open\ndual-band", "closed_modal": "Closed\ndual-band"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": 600, "figure.facecolor": "white"})


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def save(figure, destination, name):
    figure.savefig(destination / f"{name}.png", dpi=175, bbox_inches="tight")
    figure.savefig(destination / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def hardware(directory, destination):
    rows = read_csv(directory / "scores" / "hardware.csv")
    if len(rows) < 180:
        return
    figure, axs = plt.subplots(2, 3, figsize=(13.7, 6.4), layout="constrained")
    devices = [(r, loss) for r in RESISTANCES for loss in LOSSES]
    cm = matplotlib.colormaps["GnBu"].resampled(7)
    norm = BoundaryNorm(np.arange(-.5, 7.5), cm.N)
    for i, na in enumerate((2, 4)):
        for j, k in enumerate(CODES):
            ax = axs[i, j]
            grid = {(int(r["snr"]), float(r["ron"]), float(r["loss"])): r for r in rows
                    if int(r["na"]) == na and int(r["k"]) == k}
            joint = np.array([[int(grid[s, r, l]["joint"]) for s in SNRS] for r, l in devices])
            image = ax.imshow(joint, cmap=cm, norm=norm, aspect="auto")
            for d, (r, l) in enumerate(devices):
                for t, snr in enumerate(SNRS):
                    row = grid[snr, r, l]
                    near = int(row["material_near"])
                    j0 = joint[d, t]
                    ax.text(t, d, f"{j0} / {near}", ha="center", va="center", fontsize=8.5,
                            color="white" if j0 >= 4 else "#14283a")
                    if na == 4 and snr <= 80 and l >= .5:
                        ax.add_patch(plt.Rectangle((t-.5, d-.5), 1, 1, fill=False, lw=.7,
                                                   edgecolor="#7a6329", alpha=.55))
            ax.set(title=f"{na} active ports · {k} patterns", xticks=np.arange(len(SNRS)), xticklabels=SNRS,
                   yticks=np.arange(len(devices)),
                   yticklabels=[f"{ron:g} / {loss:g}" if j == 0 else "" for ron, loss in devices])
            ax.tick_params(length=0)
    figure.supxlabel("Reference SNR (dB, 100 ms per source)")
    figure.supylabel("Switch resistance (Ω) / one-way feed loss (dB)")
    figure.suptitle(f"{NAMES[directory.name]}  |  Joint gate / material gate, out of six objects", fontsize=15)
    figure.colorbar(image, ax=axs, shrink=.78, ticks=np.arange(7), label="Joint gate")
    save(figure, destination, f"hardware_{directory.name}")


def links(source, destination):
    rows = read_csv(source / "rank_budget.csv")
    focus = [r for r in rows if int(r["na"]) == 4 and int(r["k"]) == 15 and float(r["ron"]) == 2
             and float(r["loss"]) == 1. and r["anchor"] == "development"]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    styles = {"maxwell_fd_rank": ("-", "o"), "forecast_first_rank": ("--", "d"),
              "forecast_64_rank": (":", None)}
    for fixture in dict.fromkeys(r["fixture"] for r in focus):
        data = sorted((r for r in focus if r["fixture"] == fixture), key=lambda r: int(r["snr"]))
        color = COLORS[fixture]
        x = np.array([int(r["snr"]) for r in data])
        for measure, (line, marker) in styles.items():
            axes[0].plot(x, [int(r[measure]) for r in data], ls=line, marker=marker, c=color,
                         label=NAMES[fixture] if measure == "maxwell_fd_rank" else None)
        axes[0].fill_between(x, [int(r["series_rank_low"]) for r in data],
                             [int(r["series_rank_high"]) for r in data], color=color, alpha=.12)
        axes[1].plot(x, [int(r["centered_thermal_rank"]) for r in data],
                     "-o", c=color)
        axes[1].plot(x, [int(r["scalar_forecast_rank"]) for r in data], "--x", c=color)
    for ax in axes[:2]:
        ax.set_xlabel("Reference SNR (dB)")
        ax.set_xticks(SNRS)
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Detectable material directions")
    axes[0].set_title("Maxwell finite differences / forecast")
    axes[1].set_title("Code-only rank / path-only scaling")
    fixture_handles, fixture_labels = axes[0].get_legend_handles_labels()
    figure.legend(fixture_handles, fixture_labels, frameon=False, loc="outside lower center",
                  fontsize=9, ncol=len(fixture_labels))
    axes[0].plot([], [], "-o", c="#475569", label="Maxwell finite differences")
    axes[0].plot([], [], "--d", c="#475569", label="First-return prediction")
    axes[0].plot([], [], ":", c="#475569", label="64-return prediction")
    criteria_handles, criteria_labels = axes[0].get_legend_handles_labels()
    axes[0].legend(criteria_handles[-3:], criteria_labels[-3:], frameon=False, loc="lower right", fontsize=8)
    axes[1].plot([], [], "-o", c="#475569", label="Measured centered tangent")
    axes[1].plot([], [], "--x", c="#475569", label="Weak spectrum scaled by path")
    axes[1].legend(frameon=False, fontsize=8)
    labels = list(dict.fromkeys(r["fixture"] for r in focus))
    values = [next(r for r in focus if r["fixture"] == f) for f in labels]
    coords = np.arange(len(labels))
    basal = 5. * np.floor(min(float(r["centered_path_db"]) for r in values) / 5.) - 5.
    axes[2].bar(coords-.17, [float(r["first_path_db"])-basal for r in values], bottom=basal, width=.32,
                color=[COLORS[f] for f in labels], label="First return")
    axes[2].bar(coords+.17, [float(r["centered_path_db"])-basal for r in values], bottom=basal, width=.32,
                color=[COLORS[f] for f in labels], alpha=.47, label="Code-centered")
    axes[2].set(xticks=coords, xticklabels=[SHORT_LABELS.get(f, NAMES[f]) for f in labels], ylim=(basal, -8),
                ylabel="Reflection RMS (dB relative to unit wave)")
    axes[2].set_title("Same codes, physical field changed")
    axes[2].legend(frameon=False, fontsize=8)
    figure.suptitle("Common 12 s acquisition · 4 active ports · 15 codes · 2 Ω · 1 dB one-way loss", fontsize=14)
    save(figure, destination, "link_budget")


def extent(axis):
    step = axis[1] - axis[0]
    return axis[0] - step / 2, axis[-1] + step / 2


def circuit_window(source, destination):
    tuned = read_json(source / "closed_modal_dual_empty.json")
    raw = read_json(source / "closed_modal_loaded_poles.json")["rows"]
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    rows = tuned["rows"]
    x = [row["frequency"] for row in rows]
    for field, label, linestyle in (("first_return", "First return", "-"),
                                     ("differential_return", "Code-centered", "--")):
        values = [row[field] for row in rows]
        axes[0].plot(x, values, linestyle="none", marker="o" if linestyle == "-" else "s", label=label)
    axes[0].set(xlabel="Frequency / design frequency", ylabel="RMS reflection (dB)")
    axes[0].legend(frameon=False, fontsize=9)
    for ix, name in enumerate(dict.fromkeys(row["name"] for row in raw)):
        entries = [row for row in raw if row["name"] == name]
        qlike = [row["exact_matched_ports_loaded_q"] for row in entries]
        axes[1].scatter(qlike, [ix] * len(entries), s=38, c=[("#657482", "#2854a0", "#a14d32")[ix]])
    axes[1].set(xlabel="Matched empty-cavity pole Q", yticks=range(len({row["name"] for row in raw})),
                yticklabels=[{"closed_modal_sharp": "Single-band, low loss", "closed_modal_balanced":
                             "Single-band, higher loss", "closed_modal_dual": "Dual-band, low loss"}[name]
                             for name in dict.fromkeys(row["name"] for row in raw)])
    for ax in axes:
        ax.grid(alpha=.2)
    save(figure, destination, "cavity_q")


def bridge_comparison(paths, destination):
    keys = ("oracle_true_gamma", "oracle_characterized_gamma", "native_true_gamma",
            "native_5plus1", "stale_characterized_gamma")
    tags = ("Known\nhardware", "Switch\nerror", "5+1 only", "5+1 and\nswitch error", "Stale\nchart")
    figure, axes = plt.subplots(len(paths), 2, figsize=(10.2, 3.45 * len(paths)),
                                squeeze=False, layout="constrained")
    x = np.arange(len(keys))
    for (left, right), path in zip(axes, paths):
        data = read_json(path / "bridge_scores.json")
        point = data["contract"]["source_condition"]
        values = [data["by_method"][key]["medians"] for key in keys]
        name = "Enclosed dual-band PEC" if "closed_modal" in path.name else "Near-field open PEC"
        left.bar(x, [row["rel_l2"] for row in values], color="#315e76", width=.62)
        right.plot(x, [row["h1_clean_rms"] / .0002 for row in values], "-o", color="#027a76", label="H1")
        right.plot(x, [row["h2_clean_rms"] / .0002 for row in values], "--s", color="#a14d32", label="H2")
        left.set(ylabel="Material relative L2", title=f"{name} · {point}")
        right.set(ylabel="Clean held-wave RMS / σ", title="Independent port and frequency")
        right.legend(frameon=False)
        for ax in (left, right):
            ax.set(yscale="log", xticks=x, xticklabels=tags)
            ax.grid(axis="y", alpha=.2)
    save(figure, destination, "bridge_degradation")


def slices(directory, destination, choice="best_eligible", suffix=""):
    scores = directory / "scores"
    summary = read_json(scores / "summary.json")
    selection = summary.get(choice) or summary["bridge_choice"]
    if selection is None:
        return
    selected = selection["condition"]
    contract = read_json(directory / "contract.json")
    data = read_npz(scores / "predictions.npz")
    settings = contract["conditions"][selected]
    rows = {(int(row["index"]), row["method"], row["condition"]): row for row in read_csv(scores / "objects.csv")}
    methods = {"full": settings["full"], "native": selected, "virtual": selected, "static": settings["static"]}
    planes = ((2, 0, 1, "x–y"), (1, 0, 2, "x–z"), (0, 1, 2, "y–z"))
    stem = f"slices_{directory.name}{suffix}"
    folder = destination / stem
    folder.mkdir(exist_ok=True)
    with PdfPages(destination / f"{stem}.pdf") as pdf:
        for i, x in enumerate(data["truth"]):
            ref = rows[i, "full", settings["full"]]
            fields = {"truth": x, **{m: data[f"{label}__{m}__{i:02}_x"] for m, label in methods.items()}}
            indices = np.rint(np.argwhere(x >= .35).mean(axis=0)).astype(int)
            axes = data["axes"]
            figure, panels = plt.subplots(3, 5, figsize=(13, 7.8), layout="constrained")
            for rr, (normal, hor, vert, plane) in enumerate(planes):
                for cc, (method, cube) in enumerate(fields.items()):
                    ax = panels[rr, cc]
                    image = ax.imshow(np.take(cube, indices[normal], axis=normal).T, origin="lower",
                                      extent=(*extent(axes[hor]), *extent(axes[vert])),
                                      cmap="magma", vmin=0., vmax=4., interpolation="nearest")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if cc == 0:
                        ax.set_ylabel(f"{plane}\n{'xyz'[normal]}={axes[normal, indices[normal]]:.2f} λ")
                    if rr == 0:
                        label = "Ground truth"
                        if cc > 0:
                            score = rows[i, method, methods[method]]
                            label = f"{METHOD_NAMES[method]}\nL2 {float(score['rel_l2']):.3f} · IoU {float(score['iou']):.3f}"
                        ax.set_title(label)
            figure.suptitle(f"{ref['object']} · {ref['name'].replace('_', ' ')}\n{NAMES[directory.name]} · "
                            f"{settings['snr']} dB · {settings['k']} codes · "
                            f"{settings['ron']:g} Ω · {settings['loss']:g} dB", fontsize=14)
            figure.colorbar(image, ax=panels, shrink=.76, label="Permittivity contrast")
            pdf.savefig(figure, bbox_inches="tight")
            figure.savefig(folder / f"{ref['object']}.png", dpi=156, bbox_inches="tight")
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--link", type=Path)
    parser.add_argument("--geometry-results", type=Path)
    parser.add_argument("--bridge", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for directory in args.directories:
        hardware(directory, args.output)
        slices(directory, args.output)
        summary = read_json(directory / "scores" / "summary.json")
        if summary.get("best_eligible") and summary["bridge_choice"] and (
                summary["best_eligible"]["condition"] != summary["bridge_choice"]["condition"]):
            slices(directory, args.output, choice="bridge_choice", suffix="_bridge")
    if args.link:
        links(args.link, args.output)
    if args.geometry_results:
        circuit_window(args.geometry_results, args.output)
    if args.bridge:
        bridge_comparison(args.bridge, args.output)


if __name__ == "__main__":
    main()
