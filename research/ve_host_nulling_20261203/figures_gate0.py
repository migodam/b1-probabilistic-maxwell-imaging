"""Display total-field focus, spatial fit and aperture spectra on fixed scales."""
import argparse
from pathlib import Path
import json
from time import perf_counter, process_time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from gate0_score import POSITIVE, data_file, load, negative_id, write_json

OUT = Path(__file__).resolve().parent
LABELS = {
    "strong_weak__full": "Separated disks · full ring",
    "strong_weak__half": "Separated disks · half ring",
    "closed_shell__full": "Single-band shell · full ring",
    "closed_shell__half": "Single-band shell · half ring",
    "surrounded_columns__full": "Four surrounding columns",
    "ld26_shell_A_5f": "Lossless five-band shell",
    "ld26_shell_B_high_5f": "Lossy five-band shell",
}
ARMS = ("dbim_tv", "cie_soft", "two_stage_dbim", "ve_host_nulling")


def reshape_grid(x, y, value):
    ix, iy = np.unique(x), np.unique(y)
    if len(ix) * len(iy) != len(value):
        raise ValueError("Plot input is not a complete rectangle")
    order = np.lexsort((x, y))
    return ix, iy, np.asarray(value)[order].reshape(len(iy), len(ix))


def image(ax, x, y, value, cmap, norm):
    x0, y0, grid = reshape_grid(x, y, value)
    dx, dy = np.diff(x0).mean(), np.diff(y0).mean()
    artist = ax.imshow(grid, extent=(x0[0]-dx/2, x0[-1]+dx/2, y0[0]-dy/2, y0[-1]+dy/2),
                       origin="lower", interpolation="nearest", cmap=cmap, norm=norm)
    ax.set_xticks([])
    ax.set_yticks([])
    return artist


def outline(ax, x, y, weight, color, dash):
    axx, axy, mask = reshape_grid(x, y, weight)
    ax.contour(axx, axy, mask, levels=[.5], colors=[color], linewidths=.6, linestyles=[dash])


def matrix_figure(nrows, ncols, width, height):
    fig, grid = plt.subplots(nrows, ncols, figsize=(width, height),
                             squeeze=False, layout="constrained")
    return fig, grid


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def focusing(out, selection, filename):
    fig, axes = matrix_figure(len(selection), 3, 9., 2.55 * len(selection))
    norm = Normalize(-30, 12)
    for axis, title in zip(axes[0], ("Physical source mean", "True-host Rayleigh", "Blind-host Rayleigh"), strict=True):
        axis.set_title(title, fontsize=10)
    color = None
    for row, (obs_id, f, rank) in enumerate(selection):
        raw = load(data_file(out, "raw", obs_id))
        orc = load(out / "results" / f"{obs_id}__oracle.npz")["A"][f]
        blind = load(out / "results" / f"{obs_id}__beams.npz").get("A")
        field = raw["true_u"][f][:, raw["train_tx"]]
        p_base = (abs(field) ** 2).mean(axis=1)
        x, y = raw["fine_x"], raw["fine_y"]
        values = [p_base, (abs(field @ orc[:, :rank]) ** 2).mean(axis=1),
                  (abs(field @ blind[f, :, :rank]) ** 2).mean(axis=1) if blind is not None else None]
        for col, power in enumerate(values):
            ax = axes[row, col]
            if power is None:
                ax.text(.5, .5, "No valid host", ha="center", va="center", transform=ax.transAxes)
                continue
            db = 10 * np.log10(np.maximum(power, 1e-8 * p_base.mean()) / p_base.mean())
            color = image(ax, x, y, db, "magma", norm)
            outline(ax, x, y, raw["host_weight"], "#62e1ef", "-")
            outline(ax, x, y, raw["weak_weight"], "#86fba4", "--")
        freq = f" · {raw['frequencies'][f]:g} GHz" if len(raw["frequencies"]) > 1 else ""
        axes[row, 0].set_ylabel(LABELS[obs_id] + freq + f" · r={rank}", fontsize=8.5)
    fig.colorbar(color, ax=axes, label="Total-field intensity (dB relative to row mean)", shrink=.70)
    fig.suptitle("Unit-power total-field focusing · true simulation fields", fontsize=13)
    save(fig, out / "figures" / filename)


def stage1_maps(out):
    fig, axes = matrix_figure(len(POSITIVE), 6, 14., 2.08 * len(POSITIVE))
    norm = Normalize(0., 6.25)
    titles = ("Positive truth", "Positive coarse fit", "Positive host estimate",
              "Negative truth", "Negative coarse fit", "Negative host estimate")
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, fontsize=9)
    color = None
    for row, obs in enumerate(POSITIVE):
        for side, name in enumerate((obs, negative_id(obs))):
            raw = load(data_file(out, "raw", name))
            material = raw["true_chi"].real
            if side:
                material = raw["host_chi"][0].real if "host_chi" in raw else material * raw["host_weight"]
            for i, (x, y, values) in enumerate((
                (raw["fine_x"], raw["fine_y"], material),
                (raw["blind_x"], raw["blind_y"], raw["fit_chi"].real),
                (raw["blind_x"], raw["blind_y"], raw["blind_chi"].real),
            )):
                ax = axes[row, side * 3 + i]
                color = image(ax, x, y, values, "viridis", norm)
                outline(ax, raw["fine_x"], raw["fine_y"], raw["weak_weight"], "#f7868e", "--")
        axes[row, 0].set_ylabel(LABELS[obs], fontsize=8.5)
    fig.colorbar(color, ax=axes, label="Real contrast", shrink=.63)
    fig.suptitle("Matched positive and host-only Stage-1 materials", fontsize=13)
    save(fig, out / "figures" / "stage1-paired-materials.png")


def spectra(out):
    data = json.loads((out / "results" / "gate0_scores.json").read_text())
    fig, axes = matrix_figure(2, 4, 13, 6)
    for ax, obs in zip(axes.ravel()[:7], POSITIVE, strict=True):
        row = data["results"][obs]
        for fields, linestyle in (("oracle_spectrum", "-"), ("blind_spectrum", "--")):
            for idx, info in enumerate(row[fields] or []):
                n = np.arange(1, 1+len(info["generalized_eigenvalues"]))
                eig = np.maximum(info["generalized_eigenvalues"], 1e-8)
                ax.semilogy(n, eig, linestyle, color=f"C{idx}", alpha=.85)
        ax.set_title(LABELS[obs], fontsize=9)
        ax.set_xlabel("Generalized mode", fontsize=8)
        ax.set_ylabel("Eigenvalue", fontsize=8)
        ax.grid(alpha=.24)
    axes[-1, -1].axis("off")
    axes[-1, -1].text(.08, .80, "Solid  true host + weak ROI\nDashed  blind host + search ROI\n"
                        "Colors  frequency ascending\nFixed ridge  1% mean host power",
                        va="top", fontsize=10, linespacing=1.5, transform=axes[-1, -1].transAxes)
    fig.suptitle("Host-nulling generalized eigenvalue spectra", fontsize=13)
    save(fig, out / "figures" / "generalized-spectra.png")


def single_gate1(out):
    obs = "strong_weak__half"
    fig, axes = matrix_figure(2, 5, 12.2, 5.15)
    norm = Normalize(0., 5.)
    for axis, title in zip(axes[0], ("Truth", "DBIM + TV", "Soft-Visible CIE",
                      "Two-stage DBIM", "VE host nulling"), strict=True):
        axis.set_title(title, fontsize=9.5)
    color = None
    for row, name in enumerate((obs, negative_id(obs))):
        raw = load(data_file(out, "raw", name))
        weak, host = raw["weak_weight"], raw["host_weight"]
        truth = raw["true_chi"] if row == 0 else raw["true_chi"] * host
        color = image(axes[row, 0], raw["fine_x"], raw["fine_y"], truth, "viridis", norm)
        for offset, arm in enumerate(ARMS, 1):
            chi = load(out / "gate1_single" / f"{name}__{arm}.npz")["chi"]
            image(axes[row, offset], raw["blind_x"], raw["blind_y"], chi, "viridis", norm)
        for ax in axes[row]:
            outline(ax, raw["fine_x"], raw["fine_y"], weak, "#f7868e", "--")
        axes[row, 0].set_ylabel(("Positive", "Matched host-only")[row], fontsize=10)
    fig.colorbar(color, ax=axes, label="Real contrast", shrink=.8)
    fig.suptitle("Separated disks · half-ring blind tomography", fontsize=14)
    save(fig, out / "figures" / "gate1-separated-pair.png")


def run(out, include_gate1):
    wall, cpu = perf_counter(), process_time()
    (out / "figures").mkdir(exist_ok=True)
    focusing(out, [(obs, 0, 3 if obs == "strong_weak__half" else 1) for obs in POSITIVE[:5]], "focus-single-frequency.png")
    focusing(out, [(obs, band, 1) for obs in POSITIVE[5:] for band in (0, 4)], "focus-five-frequency.png")
    stage1_maps(out)
    spectra(out)
    if include_gate1:
        single_gate1(out)
    write_json(out / "figures/cost.json", dict(elapsed_s=perf_counter()-wall, cpu_s=process_time()-cpu))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--gate0-only", action="store_true")
    args = parser.parse_args()
    run(args.out.resolve(), not args.gate0_only)
