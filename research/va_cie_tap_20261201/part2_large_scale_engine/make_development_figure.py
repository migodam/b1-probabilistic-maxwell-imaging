"""Create the common-scale development montage from sealed images."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from multiband_data import load_offline


def make(dataset, predictions, scores, output):
    with scores.open(encoding="utf-8", newline="") as handle:
        table = {(row["case_id"], row["method"]): row for row in csv.DictReader(handle)}
    fig, axes = plt.subplots(2, 6, figsize=(12.5, 4.5), layout="constrained")
    titles = ("Reference", "Shared 1λ", "DBIM at 3λ", "Soft-CIE", "VL-Soft-CIE", "DBIM")
    for i, (scale, side) in enumerate(((6, 96), (8, 128))):
        case = f"part2_dev_{scale}l"
        folder = predictions/case/f"{side}sq"/"sparse"
        data = load_offline(dataset, case, side)
        images = [data.material]
        for method, keys in (("dbim", (1, 3)), ("soft_cie", (scale,)),
                             ("vl_soft_cie", (scale,)), ("dbim", (scale,))):
            with np.load(folder/(method+".npz"), allow_pickle=False) as model:
                images.extend(model[f"f{f}_material"] for f in keys)
        for j, (ax, image) in enumerate(zip(axes[i], images, strict=True)):
            n = int(image.size**.5)
            ax.imshow(image.reshape(n, n), cmap="viridis", vmin=0., vmax=6., interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j])
            if j >= 3:
                method = ("soft_cie", "vl_soft_cie", "dbim")[j-3]
                row = table[(case, method)]
                ax.set_xlabel(f"L2 {float(row['rel_l2']):.3f} · IoU {float(row['iou']):.3f}\n"
                              f"Blind field {float(row['held_source_common_rx_clean']):.3f}",
                              fontsize=8)
        axes[i, 0].set_ylabel(f"{scale}λ / {side}²")
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 6), cmap="viridis"),
                 ax=axes, fraction=.025, pad=.02, extend="max", label="Dielectric contrast χ")
    output.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output/("development_sparse_routes"+suffix), dpi=260)
    plt.close(fig)


def make_dense_warm(dataset, experiment, output):
    case = "part2_dev_8l"
    pair = json.loads((experiment/"SUMMARY.json").read_text(encoding="utf-8"))["pair"]
    labels = {"incident": "Incident field\ninitialization", "total_field": "Total field\ninitialization"}
    rows = [(labels[arm], case, 128, experiment/"predictions"/arm/case/"128sq"/"dense"/"dbim.npz",
             scores["stages"]) for arm, scores in pair.items()]
    make_dense(dataset, rows, output, "8λ development object · Paired dense-frequency DBIM · Mac CPU",
               "development_8lambda_dense_warm")


def make_dense_cuda(dataset, predictions, scores, output):
    with scores.open(encoding="utf-8", newline="") as handle:
        metrics = list(csv.DictReader(handle))
    rows = []
    for scale, side, label in ((6, 96, "6λ multi-ring"), (8, 128, "8λ Austria-like")):
        case = f"part2_dev_{scale}l"
        stages = [dict(row, holdout=dict(held_source_common_rx_clean=row["holdout_clean"]))
                  for row in metrics if row["case_id"] == case]
        rows.append((label, case, side, predictions/case/f"{side}sq"/"dense"/"dbim.npz", stages))
    make_dense(dataset, rows, output, "Dense-frequency DBIM · Two development objects · RTX 4060",
               "development_dense_cuda")


def make_dense(dataset, rows, output, title, filename):
    fig, axes = plt.subplots(2, 6, figsize=(13.6, 5.3), layout="constrained")
    for row, (label, case, side, source, stages) in enumerate(rows):
        truth = load_offline(dataset, case, side).material.reshape(side, side)
        axes[row, 0].imshow(truth, cmap="viridis", vmin=0, vmax=6, interpolation="nearest")
        axes[row, 0].set_ylabel(label, fontsize=10, labelpad=9)
        axes[row, 0].set_xlabel(f"{side}²", fontsize=8)
        active = set()
        with np.load(source, allow_pickle=False) as archive:
            for col, stage in enumerate(stages, start=1):
                f, side = int(stage["frequency"]), int(stage["side"])
                active.add(col)
                axes[row, col].imshow(archive[f"f{f}_material"].reshape(side, side), cmap="viridis",
                                      vmin=0, vmax=6, interpolation="nearest")
                blind = float(stage["holdout"]["held_source_common_rx_clean"])
                axes[row, col].set_xlabel(f"{side}² · L2 {float(stage['rel_l2']):.3f}   IoU {float(stage['iou']):.3f}\n"
                                          f"16-Tx field error {blind:.3f}", fontsize=8)
        for col in set(range(1, axes.shape[1]))-active:
            axes[row, col].set_frame_on(False)
    for col, label in enumerate(("Reference", "1λ", "2λ", "4λ", "6λ", "8λ")):
        axes[0, col].set_title(label, fontsize=11)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=13)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 6), cmap="viridis"),
                 ax=axes, fraction=.025, pad=.02, extend="max", label="Dielectric contrast χ")
    output.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output/(filename+suffix), dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--scores", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--warm-dense", type=Path, help="Path to a sealed dense_8l warm-illumination comparison.")
    mode.add_argument("--dense-cuda", action="store_true", help="Use the GPU development predictions and per-band holdout scores.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.warm_dense:
        make_dense_warm(args.data, args.warm_dense, args.out)
    else:
        if args.predictions is None or args.scores is None:
            p.error("Provide --predictions and --scores.")
        render = make_dense_cuda if args.dense_cuda else make
        render(args.data, args.predictions, args.scores, args.out)
