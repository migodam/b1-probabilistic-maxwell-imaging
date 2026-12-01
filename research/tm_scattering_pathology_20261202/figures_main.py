"""Draw the shared-scale material maps and physical diagnostics from frozen arrays."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import METHODS
from specimens import CASES, COARSE, VIEWS, WIDTH


NAMES = dict(weak_dual="Weak disks", austria="High-contrast Austria",
             strong_weak="Strong + weak cylinders", closed_shell="Wall + air + weak core",
             open_cavity="C resonator", graded_core="Graded host + strong core")
LABELS = dict(born="BP / Born", tsom="FFT-TSOM", csi="CSI", cie_hard="CIE hard",
              cie_soft="CIE soft", dbim="DBIM")
COLORS = dict(born="#747d8d", tsom="#1985ab", csi="#248951", cie_hard="#b64b1d",
              cie_soft="#8a479f", dbim="#1c3767")
PAPER = "#fcfdff"
GRID = "#d5dfeb"


def styled():
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11,
                         "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#7b8a9b", "axes.labelcolor": "#192940",
                         "text.color": "#142239", "grid.color": GRID, "grid.linewidth": .7})


def read_rows(root, name):
    with (root / "results" / f"{name}.csv").open(newline="", encoding="utf-8") as path:
        return list(csv.DictReader(path))


def get_rows(rows, **conditions):
    return [row for row in rows if all(row[key] == value for key, value in conditions.items())]


def save(figure, output):
    figure.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(figure)


def material_maps(root, aperture, out):
    fig, axes = plt.subplots(6, 7, figsize=(15.2, 13.2), layout="constrained")
    for row, case in enumerate(CASES):
        with np.load(root / "data" / "private" / f"{case}.npz") as truth:
            true = truth["chi_true"].reshape(COARSE, COARSE)
        for col, method in enumerate(("true", *METHODS)):
            ax = axes[row, col]
            estimate = true
            if method != "true":
                with np.load(root / "runs" / f"{case}__{aperture}__{method}.npz") as run:
                    estimate = run["chi"][-1].reshape(COARSE, COARSE)
            image = ax.imshow(estimate + 1, origin="lower", vmin=1, vmax=7, cmap="magma", interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title("Cell-averaged truth" if method == "true" else LABELS[method])
            if col == 0:
                ax.set_ylabel(NAMES[case])
    array = "360°  •  16 × 32" if aperture == "full" else "180°  •  8 × 16"
    fig.suptitle(f"Relative permittivity at the terminal saved iterate  /  {array}", fontsize=16)
    fig.colorbar(image, ax=axes, shrink=.45, pad=.012, label="Relative permittivity")
    save(fig, out)


def checkpoint_plot(aperture, rows, out):
    fig, axes = plt.subplots(6, 4, figsize=(13.5, 14.8), sharex=True, layout="constrained")
    columns = (("auxiliary_noisy_port", "exact_noisy_port", "1. Observed port residual"),
               ("auxiliary_state_gap", None, "2. Native current state defect"),
               ("auxiliary_support_field_l2", "exact_support_field_l2", "3. Interior field error"),
               ("material_support_l2", None, "4. Interior material error"))
    for row, case in enumerate(CASES):
        for col, (primary, secondary, heading) in enumerate(columns):
            ax = axes[row, col]
            for method in METHODS:
                entries = get_rows(rows, case=case, aperture=aperture, method=method)
                steps = [int(entry["step"]) for entry in entries]
                values = [float(entry[primary]) for entry in entries]
                if primary == "auxiliary_state_gap":
                    values = np.maximum(values, 1e-13)
                ax.plot(steps, values, marker="o", ms=2.6, color=COLORS[method], lw=1.35)
                if secondary:
                    ax.plot(steps, [float(entry[secondary]) for entry in entries],
                            color=COLORS[method], lw=1.1, ls="--", marker=".", ms=2.8)
            if row == 0:
                ax.set_title(heading, loc="left")
            if col == 0:
                ax.set_ylabel(NAMES[case])
                ax.axhline(.10, color="#929eaa", lw=.8, ls=":")
            if primary == "auxiliary_state_gap":
                ax.set(yscale="log", ylim=(7e-14, 2), yticks=[1e-13, 1e-6, 1])
            ax.set(xscale="log", xticks=[1, 10, 50, 200], xticklabels=[1, 10, 50, 200])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.grid(axis="y")
    fig.suptitle(f"Four simultaneous checkpoints  /  {aperture} aperture\n"
                 "Solid: native current  •  Dashed: same material re-solved  •  State defect floor: 10⁻¹³",
                 fontsize=14)
    handles = [plt.Line2D([0], [0], color=COLORS[key], lw=2, label=LABELS[key]) for key in METHODS]
    axes[-1, 0].legend(handles=handles, ncols=3, loc="upper left", bbox_to_anchor=(0, -.30), frameon=False)
    save(fig, out)


def weak_plots(root, out):
    traces = read_rows(root, "weak_steps")
    erasure = read_rows(root, "erasure")
    gradients = get_rows(read_rows(root, "gradients"), gradient="physical_total")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.3), layout="constrained")
    for i, case in enumerate(("strong_weak", "closed_shell")):
        for j, aperture in enumerate(VIEWS):
            ax = axes[i, j]
            for method in METHODS:
                rows = get_rows(traces, case=case, aperture=aperture, method=method)
                entries = get_rows(erasure, case=case, aperture=aperture, method=method)[0]
                step = [int(row["step"]) for row in rows]
                trace = [float(row["prominence"]) for row in rows]
                ax.plot(step, trace, color=COLORS[method], marker="o" if method == "born" else None,
                        lw=1.5, label=LABELS[method])
                if entries["erasure_step"]:
                    erased = int(entries["erasure_step"])
                    ax.plot(erased, trace[erased], "x", color=COLORS[method], ms=7, mew=2)
            for threshold in (.25, .5, 1):
                ax.axhline(threshold, ls=":" if threshold != 1 else "--", color="#68778b", lw=.8)
            ax.set(xlabel="Update (0 = initial state)", ylabel="Weak prominence / truth",
                   title=f"{NAMES[case]}  /  {aperture}", xlim=(0, 200))
            ax.grid(axis="y")
    axes[0, 0].legend(ncols=3, frameon=False, fontsize=8)
    fig.suptitle("When is the weak feature visible?  × marks the first confirmed erasure", fontsize=14)
    save(fig, out / "weak_trajectories.png")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained")
    for i, case in enumerate(("strong_weak", "closed_shell")):
        for j, aperture in enumerate(VIEWS):
            ax = axes[i, j]
            for m, method in enumerate(METHODS):
                entries = get_rows(gradients, case=case, aperture=aperture, method=method)
                for entry in entries:
                    is_first = entry["step"] == "1"
                    ax.scatter(m + (-.13 if is_first else .13), float(entry["weak_over_strong_rms"]),
                               color=COLORS[method], marker="o" if is_first else "^")
            ax.axhline(1, color="#73849a", lw=.9, ls="--")
            ax.set(title=f"{NAMES[case]}  /  {aperture}", yscale="log", ylabel="Weak / strong RMS",
                   xticks=range(len(METHODS)), xticklabels=[LABELS[key] for key in METHODS])
            ax.grid(axis="y", which="both")
    fig.suptitle("Physical data gradient across spatial regions   ● step 1   ▲ step 50", fontsize=14)
    save(fig, out / "gradient_ratios.png")

    rows = read_rows(root, "radiation")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    ticks = np.arange(4)
    labels = [("Cylinder" if row["case"] == "strong_weak" else "Shell") + " · " + row["aperture"] for row in rows]
    for ax, components, title in (
        (axes[0], (("weak_to_strong_field_norm", "Port norm"), ("weak_to_strong_current_energy", "Current energy")),
         "Coupled weak / strong component"),
        (axes[1], (("weak_to_isolated_field_norm", "Direct weak field"),
                   ("finite_to_isolated_field_norm", "Net feature signature")),
         "Radiation relative to the isolated weak inclusion"),
    ):
        for j, (key, name) in enumerate(components):
            ax.bar(ticks + (j - .5) * .31, [float(row[key]) for row in rows], .29, label=name,
                   color=("#2571a2", "#c3632b")[j])
        ax.axhline(1, color="#758397", lw=.9, ls="--")
        ax.set(title=title, yscale="log", xticks=ticks, xticklabels=labels)
        ax.grid(axis="y", which="both")
        ax.legend(frameon=False)
    save(fig, out / "radiation.png")


def detectability(root, out):
    rows = read_rows(root, "detectability")
    choices = [(case, "primary_feature", NAMES[case]) for case in CASES]
    choices += [("closed_shell", "air_cavity_filled", "Shell air cavity"),
                ("closed_shell", "core_subcell_redistribution", "Core subcell pattern")]
    fig, ax = plt.subplots(figsize=(10.0, 5), layout="constrained")
    for index, (case, test, _) in enumerate(choices):
        for j, aperture in enumerate(VIEWS):
            row = get_rows(rows, case=case, test=test, aperture=aperture)[0]
            color = ("#1b688e", "#ba562f")[j]
            level = index + .14 * (1 - 2 * j)
            ax.scatter(float(row["directional_snr"]), level, marker=("o", "s")[j], color=color,
                       zorder=3, label=aperture if index == 0 else None)
            if j:
                ax.scatter(float(row["directional_snr_at_full_sigma"]), level, marker="s", facecolors="none",
                           edgecolors=color, zorder=3, label="half, same absolute noise" if index == 0 else None)
    ax.axvline(2.4865, color="#66778f", lw=1, ls="--", label="80% power, 5% size")
    ax.set(yticks=range(len(choices)), yticklabels=[entry[-1] for entry in choices],
           xscale="log", xlabel="Known two-hypothesis sensitivity  d  (noise standard deviations)")
    ax.invert_yaxis()
    ax.grid(axis="x", which="both")
    ax.legend(loc="center left", frameon=False)
    ax.set_title("Single-frequency visibility of prescribed material changes", loc="left")
    save(fig, out)


def resonance(root, out):
    rows = json.loads((root / "data" / "cavity_frequency.json").read_text())
    with np.load(root / "data" / "private" / "open_cavity.npz") as data:
        image, wall = data["E2_map"], data["strong_fine"]
    fig, (curve, map_ax) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained", width_ratios=[1.6, 1])
    lines = (("wall_mean_intensity", "Dielectric wall · mean", "#b45027", "-"),
             ("wall_p95_intensity", "Dielectric wall · 95th percentile", "#b45027", "--"),
             ("cavity_mean_intensity", "Air cavity · mean", "#16688d", "-"),
             ("outer_collar_mean_intensity", "Exterior collar · mean", "#647383", ":"))
    f = [row["frequency"] for row in rows]
    for key, label, color, style in lines:
        curve.plot(f, [row[key] for row in rows], color=color, label=label, ls=style, lw=1.6)
    curve.axvline(1, color="#5e6b78", lw=1, ls="-.")
    curve.set(xlabel="Frequency / operating frequency", ylabel="Intensity / incident intensity",
              title="96² frequency scan · eight illuminations")
    curve.legend(frameon=False, fontsize=8)
    curve.grid(axis="y")
    domain = (-WIDTH/2, WIDTH/2, -WIDTH/2, WIDTH/2)
    heat = map_ax.imshow(image, extent=domain, cmap="magma", origin="lower", vmin=0,
                        vmax=np.quantile(image, .995), interpolation="nearest")
    map_ax.contour(wall, [.5], colors=["#cadde5"], origin="lower", extent=domain, linewidths=.65)
    map_ax.set(xlabel="x / λ", ylabel="y / λ", title="Operating-frequency field · 24-source mean")
    fig.colorbar(heat, ax=map_ax, label="Mean |U|²")
    save(fig, out)


def main(root):
    styled()
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(root, "checkpoints")
    for aperture in VIEWS:
        material_maps(root, aperture, output / f"materials_{aperture}.png")
        checkpoint_plot(aperture, rows, output / f"checkpoints_{aperture}.png")
    weak_plots(root, output)
    detectability(root, output / "detectability.png")
    resonance(root, output / "c_resonance.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    main(parser.parse_args().root)
