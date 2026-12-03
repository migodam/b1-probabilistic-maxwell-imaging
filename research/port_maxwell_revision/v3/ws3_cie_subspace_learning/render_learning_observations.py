"""Redraw the learned-initialization comparison from saved material and wave arrays."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator, NullLocator
import numpy as np
from scipy.stats import chi2


REPORT = Path(__file__).resolve().parents[1]
PROJECT = REPORT.parent
ARCHIVE = PROJECT / "w3_learning_graft" / "ood_reconstructions.npz"
LEARNING = PROJECT / "report_revision" / "learning"
OUT = REPORT / "figures" / "learning_observations"

INK = "#1E293B"
GRAY = "#526579"
GRID = "#DEE7F0"
BLUE = "#0B5CAD"
METHODS = (
    ("L0_Legacy_Input", "L0 Legacy", "#64748B", "s", "-"),
    ("L1_TwoStage_7State_Input", "L1 7-state", "#7C3AED", "^", "-"),
    ("L2_Native_5Plus1_Input", "L2 Native 5+1", BLUE, "o", "-"),
    ("TSOM long", "TSOM (long)", "#0F8275", "D", "--"),
    ("FFT-TSOM long", "FFT-TSOM (long)", "#B86106", "v", "--"),
)
CONDITIONS = ("nominal", "ood_shared", "ood_nonshared")


def relative_error(prediction, truth):
    return np.linalg.norm(prediction - truth, axis=(-2, -1)) / np.linalg.norm(truth, axis=(-2, -1))


def wave_rms(prediction, observed, sigma):
    rows, cols = np.triu_indices(observed.shape[-1])
    error = (prediction - observed)[..., rows, cols]
    return np.sqrt(np.mean(np.abs(error) ** 2, axis=-1)) / sigma


def read_values():
    table = json.loads((LEARNING / "summary_for_report.json").read_text())["table_vii"]
    audit = json.loads((LEARNING / "sealed_audit.json").read_text())
    example = audit["same_case_example"]
    means = {method: [table[method][c][1] for c in CONDITIONS] for method, *_ in METHODS}

    with np.load(ARCHIVE) as archive:
        split = (archive["split"] == "ood_test") & (archive["discretization"] == "matched")
        conditions = archive["condition"]
        names = list(archive["method_names"])
        truth = archive["truth"]
        refined = archive["refined"]
        for condition in CONDITIONS:
            selected = split & (conditions == condition)
            if selected.sum() != 48:
                raise ValueError(f"Expected 48 matched-grid OOD objects for {condition}")
            for method, *_ in METHODS[:3]:
                value = relative_error(refined[selected, names.index(method)], truth[selected]).mean()
                np.testing.assert_allclose(value, table[method][condition][1], rtol=1e-7)

        i = list(archive["observation_id"]).index(example[0]["observation_id"])
        j = names.index("L2_Native_5Plus1_Input")
        maps = (truth[i], archive["x0"][i, j], refined[i, j])
        scores = relative_error(np.stack(maps[1:]), maps[0])
        sigma = archive["sigma_target"].item()
        residuals = {
            group: wave_rms(archive[f"raw_prediction_{group}"][i, j],
                            archive[f"raw_target_{group}"][i], sigma)
            for group in ("fit", "held")
        }
        n = archive["held_port_ids"].size
        dof = n * (n + 1)
        reference = np.sqrt(chi2.ppf(.95, dof) / dof)

    np.testing.assert_allclose(scores, [row["relative_l2"] for row in example])
    for group, rms in residuals.items():
        np.testing.assert_allclose(rms, [row[f"{group}_raw_noise_ratio"] for row in example])
    np.testing.assert_allclose(reference, audit["held_threshold"])
    return means, maps, scores, residuals, reference


def main():
    means, maps, scores, residuals, reference = read_values()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#B3C0CE", "axes.linewidth": .55,
        "axes.labelcolor": INK, "axes.labelsize": 8,
        "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(7.16, 3.50), facecolor="white")
    fig.text(.035, .953, "(a) Material recovery across drift conditions",
             fontsize=9, fontweight="bold", va="top")
    fig.text(.035, .900, "48 matched-grid OOD materials per condition",
             fontsize=7.5, color=GRAY, va="top")
    fig.text(.509, .953, "(b) Nominal OOD example", fontsize=9,
             fontweight="bold", va="top")
    fig.text(.509, .900, "L-shaped target with Native 5+1 input", fontsize=7.5,
             color=GRAY, va="top")

    material = fig.add_axes((.096, .232, .364, .592))
    for method, label, color, marker, ls in METHODS:
        material.plot(range(3), means[method], label=label, color=color, marker=marker,
                      linestyle=ls, lw=1.7 if color == BLUE else 1.05,
                      ms=4.4, mec="white", mew=.35)
    material.set(xticks=[0, 1, 2], xticklabels=["Nominal", "Shared\ndrift", "Unshared\ntarget drift"],
                 xlim=(-.19, 2.19), ylim=(.15, 2.19), ylabel=r"Mean material Rel-$L_2$")
    material.yaxis.set_major_locator(MultipleLocator(.4))
    material.grid(axis="y", color=GRID, lw=.6, ls="--")
    material.set_axisbelow(True)
    material.tick_params(length=2.5, width=.55, pad=4)
    material.legend(ncols=2, frameon=False, loc="upper left", fontsize=7.5,
                    handlelength=1.15, columnspacing=.9, handletextpad=.4, borderaxespad=.3)
    fig.text(.035, .092, "All initializers followed by the same 30-step",
             fontsize=7.5, color=GRAY)
    fig.text(.035, .055, "full-wave refinement.", fontsize=7.5, color=GRAY)

    norm = Normalize(vmin=0, vmax=2.0)
    for k, (title, values) in enumerate(zip(("Ground truth", "U-Net output", "After refinement"), maps)):
        left = .514 + .152 * k
        ax = fig.add_axes((left, .526, .134, .275))
        ax.pcolormesh(values, cmap="cividis", norm=norm, linewidth=0, antialiased=False)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title, fontsize=7.5, color=BLUE if k == 2 else INK, pad=3)
        if k:
            fig.text(left + .067, .497, rf"Rel-$L_2$ {scores[k - 1]:.3f}",
                     ha="center", color=BLUE if k == 2 else GRAY, fontsize=7.5)

    cax = fig.add_axes((.679, .456, .252, .015))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="cividis"), cax=cax,
                       orientation="horizontal", ticks=[0, 1, 2])
    bar.solids.set_rasterized(False)
    bar.ax.tick_params(length=2, width=.55, pad=1)
    bar.outline.set_edgecolor("#B3C0CE")
    fig.text(.509, .463, r"Dielectric contrast $\chi$", fontsize=7.5, va="center")

    fig.text(.509, .381, r"Wave residual ($\sigma$)", fontsize=8, fontweight="bold")
    raw = fig.add_axes((.590, .174, .381, .180))
    raw.set(xscale="log", xlim=(.25, 47), ylim=(-.29, 1.53),
            xticks=[.3, 1, 3, 10, 30], xticklabels=["0.3", "1", "3", "10", "30"],
            yticks=[0, 1], yticklabels=["Fit ports", "Held-out"])
    raw.xaxis.set_minor_locator(NullLocator())
    raw.spines["left"].set_visible(False)
    raw.tick_params(axis="x", length=2.5, width=.55)
    raw.tick_params(axis="y", length=0, pad=6)
    raw.grid(axis="x", color=GRID, lw=.6, ls="--")
    raw.set_axisbelow(True)
    raw.vlines(reference, .59, 1.39, color=GRAY, linestyles=(0, (2.5, 2)),
               linewidth=1.05, zorder=2)
    for group, row, color in (("fit", 0, GRAY), ("held", 1, BLUE)):
        initial, end = residuals[group]
        raw.hlines(row, end, initial, color=color, lw=1.15, alpha=.68)
        raw.plot(initial, row, "o", mfc="white", mec=color, mew=1.05, ms=4.7)
        raw.plot(end, row, "o", mfc=color, mec=color, mew=1.05, ms=4.7)
        for x in (end, initial):
            raw.annotate(f"{x:.2f}", (x, row), xytext=(0, 4), textcoords="offset points",
                         color=color, fontsize=7.5, ha="center", va="bottom")
    fig.text(.509, .092, "Open and filled markers show before and after refinement.",
             fontsize=7.5, color=GRAY)
    fig.text(.509, .055, rf"Dashed line marks the 95% held-out noise reference ({reference:.3f}$\sigma$).",
             fontsize=7.5, color=GRAY)

    fig.canvas.draw()
    frame = fig.bbox
    for label in fig.findobj(plt.Text):
        if label.get_visible() and label.get_text():
            bbox = label.get_window_extent(fig.canvas.get_renderer())
            if bbox.x0 < frame.x0 or bbox.y0 < frame.y0 or bbox.x1 > frame.x1 or bbox.y1 > frame.y1:
                raise ValueError(f"Text outside the finished page: {label.get_text()}")
    fig.savefig(OUT.with_suffix(".pdf"), metadata={"Title": "Learned initialization and held-out wave residual"})
    fig.savefig(OUT.with_suffix(".png"), dpi=600)


if __name__ == "__main__":
    main()
