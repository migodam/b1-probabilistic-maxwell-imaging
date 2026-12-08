"""Render the fixed-material interface and compensated-shell controls."""

from pathlib import Path
import json

from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from ieee_style import BLUE, MUTED, VERMILION, axes_in, figure, panel_title, save_figure


HERE = Path(__file__).resolve().parent
INTERFACE = HERE.parent / "maxwell_interface_rank_20261208"
SHELL = HERE.parent / "nonspherical_trace_20261208"
PROJECTION = {
    "bulk": "Bulk field",
    "near": "Near cells",
    "tensor_trace": "Interface law",
    "propagation_remainder": "Propagation",
    "readout": "Receive integral",
}
SERIES = ((BLUE, "o", "-"), (VERMILION, "s", "--"))


def budgeting(ax, parts):
    indexed = np.arange(len(PROJECTION))
    for j, (row, (color, _, _)) in enumerate(zip(parts, SERIES, strict=True)):
        values = [row["parts"][name]["signed_percent"] for name in PROJECTION]
        label = rf"$\varepsilon'_r={row['eps_real']:g}$"
        ax.barh(indexed + .34 * (j - .5), values, height=.29, color=color,
                label=label, hatch="//" if j else None, edgecolor="white", linewidth=.35)
    ax.set(yticks=indexed, yticklabels=tuple(PROJECTION.values()), xticks=(-100, 0, 100, 200),
           xlim=(-145, 215), xlabel="Projection on the total complex-wave error (%)")
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=.65)
    ax.grid(axis="x")
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.045), ncol=2,
              borderaxespad=0., handlelength=1.0, columnspacing=1.1)


def fixed_material(ax, parts, traces):
    for i, (row, (color, marker, line)) in enumerate(zip(parts, SERIES, strict=True)):
        eps = row["eps_real"]
        values = (row["true_old_rms_sigma"], traces[eps]["held_sigma"])
        offset = (-.024, .024)[i]
        ax.plot((offset, 1. + offset), values, marker=marker, linestyle=line,
                color=color, lw=1.2, markersize=4.4)
        if i == 0:
            ax.annotate(f"{values[0]:.2f}", (offset, values[0]), xytext=(7, 5), textcoords="offset points", color=color)
            mantissa, exponent = f"{values[1]:.2e}".split("e")
            ax.annotate(rf"${mantissa}\times 10^{{{int(exponent)}}}$", (1. + offset, values[1]),
                        xytext=(-11, -3), textcoords="offset points", ha="right", color=color)
    ax.axhline(1.253, color=MUTED, ls=":", lw=.8)
    ax.text(1.15, 1.253, r"$1.253\,\sigma$", ha="right", va="bottom", color=MUTED)
    ax.set(yscale="log", ylim=(1.8e-7, 100), xlim=(-.26, 1.25), ylabel=r"Complex-wave error / $\sigma$",
           xticks=(0, 1), xticklabels=("First-moment VIE", "Continuous trace"))
    ax.set_yticks((1e-6, 1e-4, 1e-2, 1., 100.))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y")


def paired_shell(ax, shell):
    groups = ("old", "high", "oblique")
    handles = []
    for j, (key, label, (color, marker, line)) in enumerate(zip(
            ("p184_r3", "trace_l11"), ("Cartesian dipoles", "Tangential traces"), SERIES, strict=True)):
        data = 100. * np.array([shell[key]["pools"][group]["equal_prior_error"] for group in groups])
        xs = np.arange(3) + (-.035, .035)[j]
        ax.plot(xs, data, marker=marker, linestyle=line, color=color, lw=1.12, ms=4.1)
        handles.append(Line2D([0], [0], color=color, marker=marker, linestyle=line, ms=4.1, label=label))
        if j == 0:
            for i, value in enumerate(data):
                digits = 2 if i == 0 else 3
                ax.annotate(f"{value:.{digits}f}%", (xs[i], value), xytext=(7 if i == 1 else 0, 7),
                            ha="left" if i == 1 else "center", textcoords="offset points", color=color)
    ax.set(yscale="log", ylim=(.017, 140.), xlim=(-.36, 2.36), ylabel="Bayes error (%)",
           xticks=(0, 1, 2), xticklabels=("Base\nrepeat", "High\nfrequency", "Oblique\nhigh frequency"))
    ax.set_yticks((.1, 1., 10., 100.))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y")
    ax.legend(handles=handles, loc="upper right", handlelength=1.5, borderaxespad=.2)


def main():
    budget = json.loads((INTERFACE / "theory_evidence/astra_volume_budget.json").read_text())["rows"]
    parts = [r for r in budget if r["bulk_degree"] == 4 and r["quad_order"] == 6]
    trace = json.loads((INTERFACE / "trace_gate/trace_gate.json").read_text())
    trace = {r["epsilon"][0]: r for r in trace if r.get("ell") == 5 and r["mother"] == 24}
    shell = json.loads((SHELL / "reference_ambiguity.json").read_text())["layout_summaries"]
    fig = figure(5.28)
    panel_title(fig, .14, 5.04, "a", "Signed error budget")
    panel_title(fig, .14, 2.58, "b", "Fixed-material sphere")
    panel_title(fig, 3.87, 2.58, "c", "Compensated shell pair")
    budgeting(axes_in(fig, 1.20, 3.12, 5.56, 1.61), parts)
    fixed_material(axes_in(fig, .68, .58, 2.61, 1.75), parts, trace)
    paired_shell(axes_in(fig, 4.35, .58, 2.55, 1.75), shell)
    save_figure(fig, HERE / "figures/figure4_error_mechanisms", "Interface discretization and material distinguishability")


if __name__ == "__main__":
    main()
