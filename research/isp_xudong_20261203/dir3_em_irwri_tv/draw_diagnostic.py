"""Compare primary, air-calibrated and full-window material maps on one scale."""

import numpy as np
import matplotlib.pyplot as plt

from gate1_run import DATA, HERE, case_roster, load


ARMS = (
    ("gate1", "irwri_tv", "Native"),
    ("gate1_diagnostic", "irwri_air_calibrated", "Air-calibrated"),
    ("gate1_diagnostic", "irwri_full_wall", "Full window"),
)


def draw(case, output):
    name, band = case["id"], case["bands"][0]
    observed = load(DATA / "online" / f"{name}--{band}.npz")
    reference = load(DATA / "offline" / f"{name}--{band}.npz").get("material")
    inputs = [load(HERE / folder / "runs" / name / f"{arm}.npz") for folder, arm, _ in ARMS]
    shape = tuple(observed["shape"])
    grid = observed["centers"].reshape(*shape, 2)
    x, y = grid[..., 0], grid[..., 1]
    layout, axes = plt.subplots(2, 4, figsize=(9.6, 5.0), layout="constrained")
    image = None
    for row, endpoint in enumerate(("raw", "selected")):
        for column, material in enumerate((reference, *(d[f"{endpoint}_m"] for d in inputs))):
            ax = axes[row, column]
            if material is None:
                ax.text(.5, .5, "Measured specimen", ha="center", va="center", transform=ax.transAxes)
            else:
                image = ax.pcolormesh(x, y, material.reshape(shape), shading="nearest",
                                      cmap="viridis", vmin=0., vmax=float(observed["upper"]))
            if row == 0:
                ax.set_title(("Truth", *(label for _, _, label in ARMS))[column])
            if column == 0:
                ax.set_ylabel(endpoint.capitalize())
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    if image is not None:
        layout.colorbar(image, ax=axes, label="Real contrast χ", shrink=.86)
    layout.suptitle(name)
    layout.savefig(output / f"{name}.png", dpi=150)
    plt.close(layout)


if __name__ == "__main__":
    root = HERE / "gate1_diagnostic" / "runs"
    output = HERE / "gate1_diagnostic" / "scoring" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for case in case_roster():
        if (root / case["id"]).is_dir():
            draw(case, output)
