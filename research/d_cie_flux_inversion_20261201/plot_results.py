"""Create same-scale material plates and paired object-level effect plots."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from score_offline import read_npz


ROOT = Path(__file__).resolve().parent
MODELS = {
    "e_cie1_soft": "E-CIE-I · β=1",
    "d_pullback_soft": "D substitution",
    "d_flux_soft": "D-CIE · flux",
    "e_cie1_staged_soft": "E-CIE-I · staged",
    "e_nie_soft": "E-NIE · staged",
    "som": "SOM",
    "csi": "CSI",
    "dbim": "DBIM",
}
SCOPES = ("all", "full", "full_05", "full_10", "full_20", "half", "half_05", "half_10", "half_20")
SCOPE_LABELS = ("All six views", "Full ring", "Full · 5%", "Full · 10%", "Full · 20%",
                "Half ring", "Half · 5%", "Half · 10%", "Half · 20%")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def paired_plot(summary, output):
    table = summary["constant"]["wall"]["e_cie1_soft"]
    diagnostics = {
        "interface_l2": "Interface amplitude",
        "cavity_l2": "Cavity amplitude",
        "hold_l2": "Unseen complex field",
    }
    fig, axes = plt.subplots(1, len(diagnostics), figsize=(11.2, 4.3), sharey=True, layout="constrained")
    for metric, ax in zip(diagnostics, axes, strict=True):
        records = [table[key][metric] for key in SCOPES]
        for j, record in enumerate(records):
            if record is None:
                continue
            value, ci = 100 * record["mean"], record["ci95"]
            color = "#0b5e72" if j in (0, 1, 5) else "#415166"
            if ci is not None:
                ax.hlines(j, 100 * ci[0], 100 * ci[1], color=color, linewidth=2)
            ax.plot(value, j, "o", color=color, markersize=5)
        ax.axvline(0, color="#9a5639", linewidth=1, linestyle="--")
        ax.set_title(diagnostics[metric], loc="left", fontweight="bold")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#dde3eb")
    axes[0].set_yticks(np.arange(len(SCOPES)), SCOPE_LABELS)
    axes[0].invert_yaxis()
    fig.suptitle("Matched wall-clock endpoints · paired means and 95% intervals across objects",
                 fontsize=13, fontweight="bold")
    fig.supxlabel("E-CIE-I error minus D-CIE error (percentage points)", fontsize=10)
    fig.savefig(output / "paired_effects.png", dpi=180)
    plt.close(fig)


def draw_image(ax, image, cavity, title=None):
    mat = ax.imshow(image, origin="lower", interpolation="nearest", cmap="viridis",
                    extent=(-1, 1, -1, 1), vmin=1, vmax=8)
    if cavity.any():
        axis = (np.arange(cavity.shape[0]) + 0.5) * 2 / cavity.shape[0] - 1
        ax.contour(axis, axis, cavity, levels=[0.5], linewidths=0.6,
                   colors=("#f4eef0",), alpha=0.8)
    ax.set(xticks=[], yticks=[])
    if title:
        ax.set_title(title, fontsize=10, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mat


def map_plates(rows, data, online, output):
    selected = {
        (r["observation"], r["method"]): r for r in rows if r["budget"] == "wall" and r["init"] == "constant"
    }
    maps = output / "maps"
    maps.mkdir(exist_ok=True)
    observations = sorted({(r["object"], r["family"]) for r in selected.values()})
    for object_id, family in observations:
        reference = read_npz(data / "offline" / f"{object_id}.npz", ("truth", "cavity_fraction"))
        void = reference["cavity_fraction"] >= 0.5
        fig, axes = plt.subplots(6, len(MODELS) + 1, figsize=(15, 10.9),
                                 gridspec_kw={"wspace": 0.10, "hspace": 0.30})
        fig.subplots_adjust(left=0.11, right=0.94, top=0.91, bottom=0.07)
        fig.suptitle(f"{object_id}  /  {family.capitalize()}  /  original-frequency-selected maps",
                     x=0.1, y=0.985, ha="left", fontsize=15, fontweight="bold")
        for index, (aperture, noise) in enumerate(
            [(ap, noise) for ap in ("full", "half") for noise in (5, 10, 20)]
        ):
            obs_id = f"{object_id}__{aperture}__n{noise:02d}"
            im = draw_image(axes[index, 0], reference["truth"], void, "Reference" if index == 0 else None)
            axes[index, 0].set_ylabel(f"{aperture.capitalize()} · {noise}%", rotation=0,
                                      ha="right", va="center", labelpad=7, fontsize=9)
            for j, (method, title) in enumerate(MODELS.items(), start=1):
                record = selected[(obs_id, method)]
                path = online / obs_id / method / "constant" / "snapshots.npz"
                chi = read_npz(path, ("selected_chi",))["selected_chi"]
                ax = axes[index, j]
                draw_image(ax, chi + 1, void, title if index == 0 else None)
                cap = f"{float(record['cavity_l2']):.2f}" if record["cavity_l2"] else "—"
                ax.set_xlabel(f"I {float(record['interface_l2']):.2f} · C {cap} · H {float(record['hold_l2']):.2f}",
                              fontsize=7.1, labelpad=1.6)
        colorbar = fig.colorbar(im, ax=axes, shrink=0.80, fraction=.02, pad=0.016, ticks=(1, 3, 5, 8))
        colorbar.set_label("Relative permittivity")
        fig.text(0.11, 0.027, "White contour: reference air cavity.  I: interface L² · C: cavity L² · H: held-out complex field L².",
                 fontsize=10, color="#354052")
        fig.savefig(maps / f"{object_id}.png", dpi=148, facecolor="white")
        plt.close(fig)


def refinement_plate(base_online, refined, refined_online, output):
    arrangement = [
        (base_online, "e_cie1_soft", "24² · E-CIE-I"),
        (base_online, "d_flux_soft", "24² · D-CIE"),
        (refined_online, "e_cie1_soft", "36² · E-CIE-I"),
        (refined_online, "d_flux_soft", "36² · D-CIE"),
    ]
    fig, axes = plt.subplots(4, 9, figsize=(13.6, 6.4), layout="constrained")
    for i, specimen in enumerate(("004", "008", "012", "016")):
        object_id = f"dfi26-{specimen}"
        ref = read_npz(refined / "offline" / f"{object_id}.npz", ("truth", "cavity_fraction"))
        cavity = ref["cavity_fraction"] >= 0.5
        item = draw_image(axes[i, 0], ref["truth"], cavity, "36² reference" if i == 0 else None)
        axes[i, 0].set_ylabel(specimen, fontsize=9, labelpad=6)
        for a, ap in enumerate(("full", "half")):
            obs_id = f"{object_id}__{ap}__n10"
            for b, (bank, method, title) in enumerate(arrangement):
                image_file = bank / obs_id / method / "constant" / "snapshots.npz"
                image = read_npz(image_file, ("selected_chi",))["selected_chi"] + 1
                suffix = "full" if a == 0 else "half"
                draw_image(axes[i, 1 + 4 * a + b], image, cavity, f"{suffix}\n{title}" if i == 0 else None)
    color = fig.colorbar(item, ax=axes, shrink=0.83, fraction=.02, pad=.016, ticks=(1, 3, 5, 8))
    color.set_label("Relative permittivity")
    fig.suptitle("High-contrast grid sensitivity · identical measured complex fields · 10% noise",
                 fontsize=13, fontweight="bold")
    fig.savefig(output / "refinement_maps.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--online", type=Path, default=ROOT / "results" / "online")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results" / "evaluation")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--refined", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paired_plot(json.loads((args.evaluation / "paired_summary.json").read_text()), args.output)
    map_plates(read_csv(args.evaluation / "metrics.csv"), args.data, args.online, args.output)
    if args.refined:
        refinement_plate(args.online, ROOT / "diagnostics/grid36", ROOT / "results/grid36", args.output)


if __name__ == "__main__":
    main()
