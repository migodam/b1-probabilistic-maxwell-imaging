"""Same-scale PEC material slices for the paired sensitivity and its control."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imaging_model import HERE, PEC, WORK


def show(work, output, case_numbers=(0, 1)):
    with np.load(work / "imaging_predictions.npz", allow_pickle=False) as saved:
        run_data = {key: saved[key] for key in ("x", "noise", "case", "method", "object_index")}
    with np.load(PEC / "evidence" / "sealed_3d.npz", allow_pickle=False) as truth:
        truth_fields = truth["truth"]
    condition_data = [
        ("zero", "coupon", "0 fF\nmatched coupon"),
        ("cap_002", "coupon", "2 fF\nmatched coupon"),
        ("cap_020", "coupon", "20 fF\nmatched coupon"),
        ("cap_020", "characterized", "20 fF\nknown working point"),
    ]
    fig, axes = plt.subplots(3*len(case_numbers), 5, figsize=(11.8, 4.22*len(case_numbers)),
                             layout="constrained")
    planes = ("yz", "xz", "xy")
    for ri, index in enumerate(case_numbers):
        true = truth_fields[index]
        inside = true >= .35
        center = tuple(np.clip(np.rint(np.argwhere(inside).mean(axis=0)).astype(int), 0, 5))
        materials = [true]
        titles = ["Continuous truth\n6³ cell average"]
        for code, method, title in condition_data:
            select = ((run_data["noise"] == "low") & (run_data["case"] == code)
                      & (run_data["method"] == method) & (run_data["object_index"] == index))
            if np.count_nonzero(select) != 1:
                raise ValueError((index, code, method, int(select.sum())))
            field = run_data["x"][select][0].reshape(true.shape)
            materials.append(field)
            mask = field >= .35
            iou = np.count_nonzero(inside & mask) / np.count_nonzero(inside | mask)
            titles.append(f"{title}\nIoU {iou:.2f} · volume ×{mask.sum()/inside.sum():.2f}")
        for ax_index, plane in enumerate(planes):
            for col, field in enumerate(materials):
                ax = axes[3*ri+ax_index, col]
                view = ax.imshow(np.take(field, center[ax_index], axis=ax_index).T, origin="lower",
                                 vmin=0., vmax=4., cmap="viridis", interpolation="nearest")
                if ax_index == 0:
                    ax.set_title(titles[col], fontsize=9, loc="left")
                if col == 0:
                    prefix = f"PEC {index+1:02d} · " if ax_index == 0 else ""
                    ax.set_ylabel(f"{prefix}{plane}", rotation=0, ha="right", va="center", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("#d4dae2")
    fig.colorbar(view, ax=axes, location="bottom", shrink=.52, aspect=38, pad=.018,
                 label="Dielectric contrast χ")
    fig.suptitle("4 GHz · 2-port Native 5+1 · fixed color scale and truth-centered slices",
                 fontsize=12, fontweight="bold")
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=195, facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--output", type=Path, default=HERE / "figures/imaging_three_planes.png")
    args = parser.parse_args()
    show(args.work, args.output)
