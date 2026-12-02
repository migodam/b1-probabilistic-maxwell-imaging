"""Generate publication figures from sealed P-CIE results and independent scores."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from pcie_data import list_cases, load_case
from pcie_core import HERE, PART2


LABELS = {
    "hard":"Hard CIE", "p_hard":"P-Hard CIE", "fft_hard":"FFT-Gram Hard",
    "soft":"Soft CIE", "p_soft":"P-Soft CIE", "fft_soft":"FFT-Gram Soft",
    "dbim":"DBIM", "nie_native":"NIE", "som":"SOM",
    "hard_native":"Hard CIE", "hard_anchor":"Hard anchored",
    "r2_hard_native":"P-Hard", "r2_hard_anchor":"P-Hard anchored",
    "soft_native":"Soft CIE", "soft_anchor":"Soft anchored",
    "r2_soft_native":"P-Soft", "r2_soft_anchor":"P-Soft anchored",
}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=230, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def spectrum(root, output):
    from json import loads
    names = ("austria_eps4_400MHz", "austria_eps7_400MHz", "4lambda_cavity_48",
             "6lambda_multiple_rings_60")
    titles = ("Austria, εr = 4", "Austria, εr = 7", "Open square cavity, 4λ",
              "Nested rings, 6λ")
    options = (
        ("hard_raw_native", "Original Hard", "#374151"),
        ("hard_wood_native", "Compressed full-space inverse", "#C2410C"),
        ("hard_wood_projected", "Inverse projected in orthonormal coordinates", "#A16207"),
        ("hard_restricted_fd_wood", "Restricted nine-point Gram", "#05776A"))
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 6.5), sharex=True, layout="constrained")
    for axis, name, title in zip(axs.flat, names, titles):
        details = loads((root/(name+".json")).read_text())
        with np.load(root/(name+".npz"), allow_pickle=False) as z:
            for key, label, color in options:
                values = z[key]
                axis.semilogy(np.linspace(0, 1, len(values)), values/np.median(values),
                              label=label, lw=1.8, color=color)
        axis.set_title(f"{title}   |   {details['side']} × {details['side']}", loc="left")
        axis.grid(alpha=.2)
    axs[-1, 0].set_xlabel("Ordered eigenvalue quantile")
    axs[-1, 1].set_xlabel("Ordered eigenvalue quantile")
    for axis in axs[:, 0]:
        axis.set_ylabel("Eigenvalue / median")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, output/"spectra_hard")


def convergence(root, output):
    groups = [
        ("austria", "austria_eps4_400MHz", "Austria εr = 4"),
        ("p1", "va1_hold_000__full10", "Part 1 scene 000, full ring"),
        ("p1", "va1_hold_004__half10", "Part 1 scene 004, half ring"),
        ("fresnel", None, "Fresnel 2005, Twin 6 sources")
    ]
    data = []
    for queue, case_id, title in groups:
        path = root/"fixed"/queue/"candidate_curves.csv"
        if not path.is_file():
            continue
        rows = csv_rows(path)
        if case_id is None:
            choices = [r["observation_id"] for r in rows if "FoamTwin" in r["observation_id"]
                       and "6tx" in r["observation_id"].lower()]
            case_id = choices[0] if choices else None
        subset = [row for row in rows if row["observation_id"] == case_id and row["incumbent"] == "True"]
        if subset:
            data.append((title, subset))
    if not data:
        return
    fig, axes = plt.subplots(len(data), 2, figsize=(11, 2.8*len(data)), squeeze=False, layout="constrained")
    arms = ("hard","p_hard","fft_hard","soft","p_soft","fft_soft","dbim")
    colors = ("#445467","#C75C20","#D8954A","#385AA8","#00877F","#64AEA3","#7A5685")
    for (title, rows), pair in zip(data, axes):
        for arm, color in zip(arms, colors):
            select = [row for row in rows if row["arm"] == arm]
            for ax, key in zip(pair, ("train_res","rel_l2")):
                points = [(float(row["wall_s"]), float(row[key])) for row in select if row.get(key)]
                if points:
                    x, y = np.asarray(points).T
                    ax.plot(x, y, color=color, lw=1.3, marker=".", ms=4., label=LABELS[arm])
        pair[0].set_ylabel("Train complex-field error")
        pair[1].set_ylabel("Material relative L₂")
        pair[0].set_title(title, loc="left")
        for ax in pair:
            ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Paid wall time (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    save(fig, output/"convergence_paid")


def fixed_current_history(root, output):
    labels = ("austria_eps7_400MHz", "4lambda_cavity_48", "6lambda_multiple_rings_60")
    titles = ("Austria, εr = 7", "Open square cavity, 4λ", "Nested rings, 6λ")
    options = (("native", "Original Hard", "#445467"),
               ("ambient_wood", "Compressed full-space inverse", "#C2410C"),
               ("restricted_fd_fresh", "Restricted nine-point", "#058377"),
               ("restricted_fft_fresh", "Exact FFT Gram", "#3A58A2"))
    fig, axs = plt.subplots(1,3,figsize=(11.4,3.2),sharey=True,layout="constrained")
    for axis,label,title in zip(axs,labels,titles):
        for method,name,color in options:
            with np.load(root/label/f"hard_{method}.npz",allow_pickle=False) as trace:
                waves=trace["history"]
            axis.semilogy(waves[:,1], np.maximum(1e-12,waves[:,3]), label=name,
                          marker=".", ms=3, lw=1.3, color=color)
        axis.axhline(1e-6, color="#888b8f", lw=.8, linestyle="--")
        axis.set_title(title, loc="left")
        axis.set_xlabel("Paid wall time (s)")
        axis.grid(alpha=.2)
    axs[0].set_ylabel("Relative gap to exact quadratic minimum")
    handles,names=axs[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="outside lower center",ncols=4,frameon=False,fontsize=8)
    save(fig,output/"fixed_current_paid")

def draw_comparison(path, rows, arms, upper):
    fig, axes = plt.subplots(len(rows), len(arms), squeeze=False,
                             figsize=(1.55*len(arms)+.5, 1.65*len(rows)),
                             layout="constrained")
    image = None
    for i, (label, panels) in enumerate(rows):
        for j, (arm, ax) in enumerate(zip(arms, axes[i])):
            if panels.get(arm) is not None:
                image = ax.imshow(panels[arm], vmin=0, vmax=upper, cmap="magma", interpolation="nearest")
            else:
                ax.text(.5, .5, "No qualified result", transform=ax.transAxes,
                        fontsize=6, ha="center", va="center", color="#5e6774")
            if i == 0:
                ax.set_title(LABELS.get(arm, arm), fontsize=9)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_ylabel(label, fontsize=7, rotation=0, ha="right", va="center")
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=.76, fraction=.025, label="Real contrast χ")
    save(fig, path)


def single_montages(scoring, predictions, output, *, tag=""):
    from data.pcie_data_truth import load_score_case
    arrays = ("Reference","hard","p_hard","fft_hard","soft","p_soft","fft_soft","dbim")
    filters = {
        "austria": (("all", lambda name: True),),
        "p1": tuple((s, lambda name, key=s: name.endswith(key)) for s in ("full10","full20","half10")),
        "fresnel": (("all", lambda name: True),),
    }
    for queue, variants in filters.items():
        path = scoring/"fixed"/queue/"selected_metrics.csv"
        if not path.is_file():
            continue
        selected = {(row["observation_id"],row["arm"]):int(row["candidate_index"])
                    for row in csv_rows(path) if row["status"] == "verified" and row["criterion"] == "full_paid"}
        for variant, accepts in variants:
            panels = []
            used = arrays[1:-1] if tag else (arrays[1:] if queue == "fresnel" else arrays)
            for record in list_cases(queue):
                name = record["case_id"]
                if not accepts(name):
                    continue
                case = load_case(name)
                if queue != "fresnel":
                    truth = load_score_case(name)
                    images = {"Reference":truth.material}
                else:
                    images = {}
                for arm in used:
                    key = name, arm
                    if key in selected:
                        with np.load(predictions/"fixed"/name/f"{arm}.npz", allow_pickle=False) as data:
                            index = selected[key]
                            images[arm] = data["candidate_chi"][index].reshape(case.shape)
                panels.append((name.removeprefix("austria_").replace("__", "\n"), images))
            for begin in range(0, len(panels), 6):
                draw_comparison(output/f"{tag}{queue}_{variant}_{begin//6+1:02d}",
                                panels[begin:begin+6], used, 20.)


def large_montages(predictions, output):
    from multiband_data import load_offline
    candidates = ("Reference","hard_native","hard_anchor","r2_hard_anchor",
                  "soft_native","soft_anchor","r2_soft_anchor","dbim")
    for view in ("6_96", "6_128", "8_128"):
        scale, side = map(int,view.split("_"))
        root = predictions/view
        if not root.is_dir():
            continue
        for schedule in ("dense", "sparse"):
            groups = []
            for path in sorted(root.glob(f"*/{side}sq/{schedule}")):
                observation = path.parents[1].name
                truth = load_offline(PART2/"dataset_multiband", observation, side).material
                panels = {"Reference":truth.reshape(side, side)}
                for arm in candidates[1:]:
                    archive = path/f"{arm}.npz"
                    if archive.is_file():
                        with np.load(archive, allow_pickle=False) as values:
                            stored = f"f{scale}_material"
                            if stored in values:
                                panels[arm] = values[stored].reshape(side, side)
                groups.append((observation,panels))
            for begin in range(0,len(groups),6):
                draw_comparison(output/f"multiband_{view}_{schedule}_{begin//6+1}",
                                groups[begin:begin+6], candidates, 20.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring", type=Path, default=HERE/"scoring")
    parser.add_argument("--predictions", type=Path, default=HERE/"production")
    parser.add_argument("--large", type=Path, default=HERE/"large")
    parser.add_argument("--output", type=Path, default=HERE/"figures")
    args = parser.parse_args()
    spectrum(HERE/"spectrum", args.output)
    fixed_current_history(HERE/"fixed_current", args.output)
    convergence(args.scoring, args.output)
    single_montages(args.scoring, args.predictions, args.output)
    single_montages(HERE/"scoring_fresnel_coarse", HERE/"production_fresnel_coarse", args.output, tag="coarse_")
    large_montages(args.large, args.output)
