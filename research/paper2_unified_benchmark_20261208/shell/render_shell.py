"""Paired shell holdout errors and co-registered orthogonal material sections."""

import argparse
import json
from pathlib import Path
import sys

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np

from shell_contract import ARTIFACTS, FRESH, HELD, HISTORICAL

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ieee_style import (BLUE, MUTED, PURPLE, VERMILION, WARM_GRAY, axes_in, figure, panel_title,
                        save_figure, scale_bar, section_image, text_in)


SPECIMENS = dict(zip((*FRESH, *HISTORICAL),
                     ("Shell A", "Shell B", "Shell C", "Stress body", "Solid I", "Solid II", "Shell I",
                      "Shell II", "Shell III", "Stress I"), strict=True))
METHODS = {
    "dbim_tv24_210s": ("DBIM–TV (210 s)", "DBIM–TV\n210 s", WARM_GRAY),
    "dbim_tv24_720s": ("DBIM–TV (720 s)", "DBIM–TV\n720 s", WARM_GRAY),
    "cie24_210s": ("FFT–CIE-I", "FFT–CIE-I", PURPLE),
    "born24_210s": (r"First Born ($24^3$)", r"Born $24^3$", MUTED),
    "born_continuous": ("First Born (interface)", "Born\ninterface", MUTED),
    "trace_conformal": ("Conformal-wall trace", "Conformal\ntrace", VERMILION),
    "trace_dual": ("Independent-wall trace", "Independent\nwall trace", BLUE),
}
MARKERS = ("o", "s", "D", "^", "v", "P")
PLANES = (r"$xy$", r"$xz$", r"$yz$")
NORM = Normalize(1., 12.)
REPRESENTATIVE_METHODS = ("truth", "dbim_tv24_210s", "cie24_210s", "trace_conformal", "trace_dual")


def read_cuts(score_dir, identity):
    with np.load(score_dir / "cuts" / f"{identity}.npz", allow_pickle=False) as data:
        return data["axis"], {key: data[key] for key in data.files if key != "axis"}


def holdouts(fig, records, identities):
    order = tuple(arm for arm in METHODS if any(arm == key[1] for key in records))
    values = [r[group + "_sigma"] for r in records.values() for group in HELD]
    positive = [value for value in values if value > 0.] or [1.]
    xmin = min(.6, .78 * min(positive))
    xmax = max(3.8, 1.22 * max(positive))
    ymin, ymax = len(order) - .5, -.5
    label_ax = axes_in(fig, .13, 4.89, 1.75, 1.56)
    label_ax.set(xlim=(0., 1.), ylim=(ymin, ymax))
    label_ax.set_axis_off()
    for row, arm in enumerate(order):
        label, _, color = METHODS[arm]
        label_ax.plot(.045, row, marker="o", color=color, ms=3.6)
        label_ax.text(.105, row, label, va="center")
    for x, group, letter, label in zip((2.05, 4.55), HELD, "ab", ("Angle holdout", "Frequency holdout"), strict=True):
        panel_title(fig, x, 6.66, letter, label)
        ax = axes_in(fig, x, 4.89, 2.30, 1.56)
        ax.set(xscale="log", xlim=(xmin, xmax), ylim=(ymin, ymax), yticks=())
        ax.xaxis.set_major_locator(LogLocator(base=10., subs=(1., 3.), numticks=7))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.spines["left"].set_visible(False)
        ax.axvspan(xmin, 1.253, color="#EAF4FA", zorder=-1)
        ax.axvline(1.253, ls="--", lw=.85, color=MUTED)
        ax.axvline(3., ls=":", lw=.95, color=MUTED)
        ax.grid(axis="x")
        for row, arm in enumerate(order):
            for j, identity in enumerate(identities):
                record = records.get((identity, arm))
                if record is not None:
                    value = record[group + "_sigma"]
                    shift = (j - (len(identities) - 1) / 2.) * .13
                    color = METHODS[arm][2]
                    ax.plot(value if value else xmin, row + shift, marker=MARKERS[j] if value else "<", ms=4.1,
                            linestyle="none", color=color, markeredgewidth=.55, markerfacecolor=color if value else "white")
    text_in(fig, 4.40, 4.43, r"Complex-wave RMS error / $\sigma$", fontsize=8.5, ha="center")
    handles = [Line2D([0], [0], color=MUTED, marker=MARKERS[i], ls="none", ms=4., label=SPECIMENS[identity])
               for i, identity in enumerate(identities)]
    handles += [Line2D([0], [0], color=MUTED, ls=style, lw=1., label=label)
                for style, label in (("--", r"$1.253\,\sigma$"), (":", r"$3\,\sigma$"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.50, .607), ncol=min(len(handles), 6),
               handlelength=1.40, columnspacing=1.25, handletextpad=.45)


def sections_panel(fig, axis, sections, arms, *, first_x, top, tile, gap, bar_x):
    extent = (axis[0], axis[-1], axis[0], axis[-1])
    for col, arm in enumerate(arms):
        label = "Reference" if arm == "truth" else METHODS[arm][1]
        text_in(fig, first_x + col * (tile + gap) + .5 * tile, top + .23, label, ha="center", va="center")
    image = None
    for row, plane in enumerate(PLANES):
        y = top - tile - row * (tile + gap)
        text_in(fig, .18, y + tile * .5, plane, va="center")
        mask = abs(sections["truth"][row] - 1.) > 1.
        for col, arm in enumerate(arms):
            ax = axes_in(fig, first_x + col * (tile + gap), y, tile, tile)
            if arm not in sections:
                ax.set_axis_off()
                ax.text(.5, .5, "n/a", ha="center", va="center", transform=ax.transAxes, color=MUTED)
                continue
            image = section_image(ax, sections[arm][row].real, NORM, extent, mask if arm != "truth" else None)
            if row == col == 0:
                scale_bar(ax, .10 / (axis[-1] - axis[0]), r"$0.1\lambda_0$")
    cax = axes_in(fig, bar_x, y + .10, .10, top - y - .20)
    key = fig.colorbar(image, cax=cax, ticks=(1, 4, 8, 12), extend="max")
    key.set_label(r"$\mathrm{Re}(\varepsilon_r)$", labelpad=4.)
    key.outline.set_linewidth(.55)


def draw_main(results, score_dir, output, allow_exposed=False):
    rows = results["rows"]
    qualified = {r["id"] for r in rows if r["status"] != "reference_ineligible"}
    identities = tuple(identity for identity in FRESH if identity in qualified)
    if not identities and allow_exposed:
        identities = tuple(identity for identity in HISTORICAL if identity in qualified)
    if not identities:
        raise ValueError("The main shell figure requires independently qualified specimens")
    records = {(r["id"], r["arm"]): r for r in rows if r["id"] in identities and r["status"] == "scored"}
    first = next(identity for identity in identities if (score_dir / "cuts" / f"{identity}.npz").is_file())
    axis, material = read_cuts(score_dir, first)
    fig = figure(6.91)
    holdouts(fig, records, identities)
    panel_title(fig, .14, 3.89, "c", f"Orthogonal sections of {SPECIMENS[first]}")
    sections_panel(fig, axis, material, REPRESENTATIVE_METHODS, first_x=.62, top=3.36, tile=.87, gap=.21, bar_x=6.23)
    save_figure(fig, output, "Blind shell and stress-body reconstructions with double-held-out complex waves")


def draw_per_specimen(results, score_dir, out):
    for identity, name in SPECIMENS.items():
        if not (score_dir / "cuts" / f"{identity}.npz").is_file():
            continue
        axis, fields = read_cuts(score_dir, identity)
        arms = ("truth", *(arm for arm in METHODS if arm in fields))
        fig = figure(3.67)
        text_in(fig, .14, 3.45, name, fontsize=9.5, weight="bold")
        sections_panel(fig, axis, fields, arms, first_x=.49, top=2.89, tile=.66, gap=.09, bar_x=6.56)
        save_figure(fig, out / name.lower().replace(" ", "_"), f"Materials in {name}, three co-registered sections")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, default=ARTIFACTS / "score")
    parser.add_argument("--main-figure", type=Path, default=ARTIFACTS / "figures/figure3_blind_shell")
    parser.add_argument("--all-cuts", type=Path)
    parser.add_argument("--allow-exposed-main", action="store_true")
    args = parser.parse_args()
    results = json.loads((args.score / "results.json").read_text())
    draw_main(results, args.score, args.main_figure, args.allow_exposed_main)
    if args.all_cuts:
        draw_per_specimen(results, args.score, args.all_cuts)


if __name__ == "__main__":
    main()
