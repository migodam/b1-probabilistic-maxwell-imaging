"""Show the measured 5/9 GHz reversal of the same Fresnel configuration."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = {"soft_cie":"Soft-CIE", "hard_cie":"Hard-CIE", "nie":"NIE", "som":"SOM"}
CASES = ("F05_FoamDielExtTM_05GHz", "F05_FoamDielExtTM_09GHz")


def main():
    geom = {x["case"]:x for x in json.loads((HERE/"CASES_AND_MASKS.json").read_text())}
    with (HERE/"PAIRED_SWEEP_SCORES.csv").open(newline="") as source:
        s = [x for x in csv.DictReader(source) if x["endpoint"] == "raw" and x["calibration"] == "multipole"
             and x["split"] == "double" and x["case"] in CASES]
    score = {(x["case"],x["arm"]): x for x in s}
    if len(score) != 8:
        raise ValueError("Both frequencies need paired raw scores from all four methods")
    plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix", "font.size":11, "pdf.fonttype":42})
    fig, axes = plt.subplots(4, 4, figsize=(8.3, 8.8), layout="constrained")
    for i, (arm, title) in enumerate(ARMS.items()):
        for j, (case, layout) in enumerate((c,k) for c in CASES for k in ("continuous","interleaved")):
            meta = geom[case]
            with np.load(HERE/"runs"/f"{case}__{layout}__{arm}.npz", allow_pickle=False) as data:
                mat = data["m_raw"].reshape((meta["side"],)*2)
            ax = axes[i,j]
            extent = meta["width"]*50
            im = ax.imshow(mat, origin="lower", extent=(-extent,extent,-extent,extent), cmap="magma",
                           norm=PowerNorm(gamma=.5, vmin=0, vmax=20))
            if i == 0:
                ax.set_title(f"{meta['frequency_GHz']} GHz · {layout.capitalize()}", fontsize=11)
            ax.text(.04,.05, f"Held field L2 = {float(score[case,arm][layout]):.3f}", color="white",
                    fontsize=9, transform=ax.transAxes, bbox={"facecolor":"black", "alpha":.63, "edgecolor":"none", "pad":2.})
            if not j:
                ax.set_ylabel(f"{title}\ny (cm)")
            if i == 3:
                ax.set_xlabel("x (cm)")
            ax.set_xticks((-10,0,10), labels=("−10","0","10") if i == 3 else ("","",""))
            ax.set_yticks((-10,0,10), labels=("−10","0","10") if j == 0 else ("","",""))
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.colorbar(im, ax=axes.ravel().tolist(), ticks=(0,1,2,4,8,20), label=r"Material contrast $\chi=\epsilon_r-1$")
    fig.suptitle("Same chamber object · foam and exterior dielectric cylinder", fontsize=15)
    for ext in ("png","pdf"):
        fig.savefig(HERE/"figures"/f"fresnel_same_object_frequency_reversal.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
