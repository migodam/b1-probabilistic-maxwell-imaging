"""Fresnel holdout errors and co-registered Maxwell material sections."""

from argparse import ArgumentParser
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np

from ieee_style import (BLUE, MUTED, PURPLE, VERMILION, WARM_GRAY, audit_layout, axes_in, figure,
                        panel_title, save_figure, scale_bar, section_image, text_in)
from fresnel_score_all import HERE, METHODS, STORE


METHOD_STYLE = {
    "dbim_tv24": (r"DBIM–TV ($24^3$)", WARM_GRAY, "o"),
    "dbim_tv48": (r"DBIM–TV ($48^3$)", WARM_GRAY, "s"),
    "cie": ("FFT–CIE-I (common)", PURPLE, "D"),
    "cie_paper_schedule": ("FFT–CIE-I (paper)", PURPLE, "v"),
    "chaumet": ("Chaumet–Belkebir CG", VERMILION, "x"),
    "dbim_continuation": ("Low-frequency DBIM", MUTED, "^"),
    "continuous": ("Continuous interface", BLUE, "o"),
    "continuous_cyclic": ("Cyclic interface", BLUE, "P"),
}
CASES = {
    "spheres": "TwoSpheres",
    "cylinder_centered": "Cylinder\nfree height",
    "cylinder_aligned": "Cylinder\nfixed height",
}
NORM = Normalize(1., 5.)
PLANES = (r"$yz$", r"$xz$", r"$xy$")


def material_section(ax, data, nominal, case, normal):
    offset = (0., 0., 0. if case == "spheres" else 36.75)
    extent = tuple(value + offset[axis] for axis in range(3) if axis != normal for value in (-80., 80.))
    return section_image(ax, data, NORM, extent, nominal > 1.5 if nominal is not None else None)


def colorbar(fig, image, x, y, height):
    bar = fig.colorbar(image, cax=axes_in(fig, x, y, .105, height), extend="max", ticks=(1., 2., 3., 4., 5.))
    bar.set_label(r"$\mathrm{Re}(\varepsilon_r)$", labelpad=4.)
    bar.outline.set_linewidth(.55)


def prediction_panel(fig, records):
    panel_title(fig, .14, 6.49, "a", "Fresnel cross-polarization holdout")
    labels = axes_in(fig, .15, 4.78, 1.73, 1.29)
    labels.set(xlim=(0., 1.), ylim=(len(METHOD_STYLE) - .5, -.5))
    labels.set_axis_off()
    for row, (method, color, marker) in enumerate(METHOD_STYLE.values()):
        labels.plot(.049, row, marker=marker, ms=4.1, linestyle="none", color=color)
        labels.text(.12, row, method, va="center")
    values = [r["out_tp_rel_l2"] for (case, arm), r in records.items()
              if case in CASES and arm in METHOD_STYLE and r.get("out_tp_rel_l2") is not None]
    limit = max(126., 108. * max(values, default=0.))
    for x, (case, title) in zip((2.14, 3.76, 5.38), CASES.items(), strict=True):
        text_in(fig, x + .69, 6.19, title, fontsize=8.5, weight="bold", ha="center", va="center")
        ax = axes_in(fig, x, 4.78, 1.37, 1.29)
        ax.set(xlim=(0., limit), ylim=(len(METHOD_STYLE) - .5, -.5), yticks=())
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.grid(axis="x")
        ax.axvline(100., color=MUTED, lw=.82, ls="--")
        for row, (arm, (_, color, marker)) in enumerate(METHOD_STYLE.items()):
            value = records.get((case, arm), {}).get("out_tp_rel_l2")
            if value is not None:
                ax.plot(100. * value, row, marker=marker, linestyle="none", color=color, ms=4.6)
            elif arm != "continuous_cyclic" or case != "spheres":
                ax.text(.035 * limit, row, "—", va="center", color=MUTED)
    text_in(fig, 4.43, 4.31, "Relative complex-wave error (%)", fontsize=8.5, ha="center")


def main_sections(fig, sections):
    panels = (("b", .14, "spheres", "TwoSpheres"), ("c", 3.61, "cylinder_aligned", "Cylinder, fixed height"))
    labels = ("Reference", r"DBIM–TV $24^3$", r"DBIM–TV $48^3$", "Interface")
    for row, label in enumerate(labels):
        text_in(fig, .12, 3.23 - row * .77, label, va="center")
    image = None
    for letter, start, case, title in panels:
        panel_title(fig, start, 4.01, letter, title)
        first = .99 if case == "spheres" else 3.64
        method = "continuous_cyclic" if case + "__continuous_cyclic" in sections else "continuous"
        reference = sections[case + "__nominal"]
        for col, plane in enumerate(PLANES):
            text_in(fig, first + col * .84 + .37, 3.73, plane, ha="center")
        for row, arm in enumerate(("nominal", "dbim_tv24", "dbim_tv48", method)):
            cut = sections.get(case + "__" + arm)
            for normal in range(3):
                ax = axes_in(fig, first + normal * .84, 2.86 - row * .77, .74, .74)
                if cut is None:
                    ax.set_axis_off()
                    ax.text(.5, .5, "n/a", ha="center", va="center", color=MUTED, transform=ax.transAxes)
                    continue
                image = material_section(ax, cut[normal], None if arm == "nominal" else reference[normal], case, normal)
                if row == 0 and normal == 0 and case == "spheres":
                    scale_bar(ax, .25, "40 mm")
    colorbar(fig, image, 6.50, .82, 2.31)


def supplementary(records, sections, out):
    candidates = ("nominal", *METHOD_STYLE, "continuous_initial", "continuous_exposed")
    with PdfPages(out) as pdf:
        for case, title in CASES.items():
            reference = sections[case + "__nominal"]
            arms = [arm for arm in candidates if case + "__" + arm in sections]
            for start in range(0, len(arms), 4):
                group = arms[start:start + 4]
                height = 1.05 + 1.08 * len(group)
                fig = figure(height)
                text_in(fig, .17, height - .26, title.replace("\n", ", "), weight="bold", fontsize=9.5)
                for normal, plane in enumerate(PLANES):
                    text_in(fig, 2.93 + normal * 1.10, height - .56, plane, ha="center")
                for j, arm in enumerate(group):
                    y = height - 1.69 - j * 1.08
                    sample = sections[case + "__" + arm]
                    metrics = records.get((case, arm), {})
                    label = "Nominal reference" if arm == "nominal" else METHODS[arm]
                    if "iou" in metrics:
                        label += f"\nVolume IoU {metrics['iou']:.3f}"
                    text_in(fig, .17, y + .47, label, va="center")
                    for normal in range(3):
                        ax = axes_in(fig, 2.46 + 1.10 * normal, y, .94, .94)
                        image = material_section(ax, sample[normal], None if arm == "nominal" else reference[normal], case, normal)
                        if j == normal == 0:
                            scale_bar(ax, .25, "40 mm")
                colorbar(fig, image, 6.31, .52, height - 1.34)
                audit_layout(fig)
                pdf.savefig(fig)
                plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--scores", type=Path, default=HERE / "fresnel_results/fresnel_scores.json")
    cli.add_argument("--sections", type=Path, default=STORE / "offline_fresnel/fresnel_sections.npz")
    cli.add_argument("--out", type=Path, default=HERE / "figures")
    args = cli.parse_args()
    records = {(r["key"], r["method"]): r["summary"] for r in json.loads(args.scores.read_text())}
    with np.load(args.sections, allow_pickle=False) as raw:
        sections = {k: raw[k] for k in raw.files}
    fig = figure(6.72)
    prediction_panel(fig, records)
    main_sections(fig, sections)
    save_figure(fig, args.out / "figure2_fresnel", "Fresnel 3D cross-polarization prediction and reconstruction")
    supplementary(records, sections, args.out / "fresnel_all_sections.pdf")


if __name__ == "__main__":
    main()
