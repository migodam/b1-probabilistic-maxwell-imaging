"""Plot prepared TE diagnostics and the observed sharp-interface mesh."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
import numpy as np

from te_cut_moments import DEFAULT_OUTPUT, POLYGONS


def main():
    here = Path(__file__).resolve().parent
    base = DEFAULT_OUTPUT.parent
    test = json.loads((base / "te_shared_fitted" / "results.json").read_text())
    phases = json.loads((base / "te_cut_moments" / "results.json").read_text())
    bubble_report = json.loads((base / "te_flux_bubbles" / "results.json").read_text())
    (here / "te_results.json").write_text(json.dumps({"shared_fitted": test, "fixed_polynomial": phases,
                                                      "local_bubbles": bubble_report}, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    modes = phases["modes"]
    bubbles = bubble_report["rows"][0]
    comparison = {x["mode"]: x for x in modes if x["order"] == 2}
    variants = [
        ("P2 center pixel", test["same_P2_backend_center_sample"], "#46586a"),
        ("Q2 exact volume mean", comparison["exact_f_isotropic"], "#46586a"),
        ("Q2 flux tensor", comparison["exact_f_local_tensor"], "#315f93"),
        ("Q2 exact phase moments", comparison["exact_phase_stiffness_moments"], "#46586a"),
        ("Q2 local slope bubbles", bubbles, "#315f93"),
        ("P2 shared cut traces", test, "#147864"),
    ]
    with np.load(base / "te_shared_fitted" / "arrays.npz") as data:
        mesh = data["triangles"] * (2. / 32) - 1.
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 13, "axes.labelcolor": "#344b5e",
                         "text.color": "#203344", "figure.facecolor": "#f7f9fa",
                         "axes.facecolor": "#f7f9fa", "axes.edgecolor": "#aab5bd"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1., 1.5]})
    for polygon in POLYGONS:
        left.add_patch(Polygon(polygon, closed=True, facecolor="#b5d8cd", edgecolor="#117862",
                               linewidth=1.1, zorder=2))
    segments = np.concatenate((mesh[:, [0, 1]], mesh[:, [1, 2]], mesh[:, [2, 0]]))
    left.add_collection(LineCollection(segments, alpha=.45, colors="#627b87", linewidths=.32, zorder=1))
    left.set(xlim=(-.75, .64), ylim=(-.45, .63), xticks=[-.5, 0., .5], yticks=[-.4, 0., .4])
    left.set_aspect("equal")
    left.set_xlabel("x / wavelength")
    left.set_ylabel("y / wavelength")
    left.set_title("Known sharp interface on a 32² parent grid", loc="left")
    yy = np.arange(len(variants))[::-1]
    values = [row["hold_port"]["bias_over_fitted_sigma"] for _, row, _ in variants]
    right.barh(yy, values, color=[c for _, _, c in variants], height=.55, zorder=3)
    right.set_yticks(yy, [label for label, _, _ in variants])
    right.set_xlim(0., 8.1)
    right.set_xlabel("Held-out clean wave bias / fit-noise RMS")
    right.xaxis.grid(True, alpha=.3, zorder=0)
    right.set_title("Independent TE receive and illumination directions", loc="left")
    right.axvline(2, linewidth=1, linestyle="--", color="#af7342", zorder=2)
    for pos, value in zip(yy, values, strict=True):
        right.text(value + .10, pos, f"{value:.3f}", va="center", fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(color="#8297a5")
    fig.subplots_adjust(left=.075, right=.98, top=.87, bottom=.16, wspace=.71)
    fig.savefig(here / "te_interface.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
