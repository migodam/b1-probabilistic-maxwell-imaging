"""Draw fixed example and stress cases from saved four-second maps."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from gates import rows
from replay import DATA, ROOT


HERE = Path(__file__).resolve().parent
EXAMPLES = (
    ("austria_eps4_400MHz", "random", "Austria · εr 4"),
    ("austria_eps5p5_400MHz", "random", "Austria · εr 5.5"),
    ("new_double_rings", "random", "Double rings"),
    ("new_eccentric_shell", "random", "Eccentric shell, random loads"),
    ("s2d_005", "random", "SRAP s2d_005"),
    ("new_eccentric_shell", "empty_tuned", "Eccentric shell, tuned empty ring"),
)
METHODS = (
    ("blind_native", "CIE nominal"),
    ("oracle_native", "CIE Oracle"),
    ("blind", "Nominal"),
    ("joint", "Joint"),
    ("explicit", "Explicit"),
    ("oracle", "Oracle"),
    ("implicit", "Implicit"),
    ("implicit_gls", "Implicit GLS"),
    ("raw_profile", "Raw profile"),
)


def selected_images(args):
    metrics = {(r["observation_id"], r["method"]): r for r in rows(HERE / f"{args.label}_metrics.csv")
               if float(r["budget_seconds"]) == 4}
    materials = []
    for name, drift, label in EXAMPLES:
        obs_id = f"mimo_{name}__r24__n03__{drift}"
        with np.load(args.data_dir / "truth" / f"{name}.npz", allow_pickle=False) as source:
            panels = [(source["chi_coarse"], None)]
        for arm, _ in METHODS:
            directory = args.native_dir if arm.endswith("_native") else args.core_dir
            file = directory / obs_id / f"{arm}.npz"
            if file.is_file():
                with np.load(file, allow_pickle=False) as result:
                    score = metrics[obs_id, arm]
                    valid = "chi" in result.files and score["has_candidate"] == "True"
                    panels.append((result["chi"] if valid else None, score))
            else:
                panels.append((None, None))
        materials.append((label, panels))
    return materials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="independent")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--core-dir", type=Path, default=ROOT / "predictions_core")
    parser.add_argument("--native-dir", type=Path, default=ROOT / "predictions_native")
    parser.add_argument("--figure-dir", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    materials = selected_images(args)
    figure_dir = args.figure_dir
    figure_dir.mkdir(parents=True, exist_ok=True)
    for variant, high in (("full", 20), ("truth_scale", 6)):
        fig, grid = plt.subplots(len(materials), 1 + len(METHODS), figsize=(17, 11),
                                 layout=None, gridspec_kw=dict(hspace=.34, wspace=.045))
        fig.subplots_adjust(left=.025, right=.963, top=.9, bottom=.055)
        cmap = matplotlib.colormaps["inferno"]
        scale = Normalize(vmin=0, vmax=high)
        for i, (label, panels) in enumerate(materials):
            row = grid[i]
            row[0].text(0, 1.07, label, transform=row[0].transAxes, fontsize=10, weight="bold")
            for j, (axis, (m, score)) in enumerate(zip(row, panels, strict=True)):
                axis.set_xticks([])
                axis.set_yticks([])
                axis.set_aspect("equal", adjustable="box")
                for border in axis.spines.values():
                    border.set_color(".82")
                if m is None:
                    axis.set_facecolor(".93")
                    axis.text(.5, .5, "No map", ha="center", va="center", transform=axis.transAxes)
                else:
                    axis.imshow(m, origin="lower", interpolation="nearest", cmap=cmap,
                                norm=scale, extent=(-1, 1, -1, 1))
                if score and score["has_candidate"] == "True":
                    flag = " †" if float(score["S_max_singular"]) > 1 + 1e-9 else ""
                    axis.set_xlabel(f'{float(score["inside"]):.2f}  /  {float(score["iou"]):.2f}{flag}',
                                    color="#262626", fontsize=8, labelpad=2)
                if i == 0 and j > 0:
                    axis.set_title(METHODS[j - 1][1], y=1.095, fontsize=10,
                                   weight="bold" if j == len(METHODS) else None)
        fig.text(.025, .961, "Cross-grid material recovery", fontsize=18, weight="bold")
        fig.text(.025, .937, "24 fully addressed ports  ·  3% launch-referenced noise  ·  4 s per method",
                 fontsize=11)
        fig.text(.025, .023,
                 "First column is the offline 32² truth. Labels report inside relative L2 / half-peak IoU. † marks a nonpassive prediction."
                 + ("  Values above 6 share the brightest color." if high < 20 else ""),
                 fontsize=9)
        color_ax = fig.add_axes([.972, .135, .009, .663])
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=scale, cmap=cmap), cax=color_ax,
                     extend="max" if high < 20 else "neither")
        color_ax.set_title(r"$\chi$", fontsize=10, pad=11)
        for ext in ("png", "pdf"):
            fig.savefig(figure_dir / f"material_panels_{variant}.{ext}", dpi=190)
        plt.close(fig)


if __name__ == "__main__":
    main()
