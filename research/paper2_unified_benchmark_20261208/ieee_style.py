"""Fixed-size production style adapted from the Port–Maxwell IEEE figure pipeline."""

from itertools import combinations
import logging
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from PIL import Image


logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
DOUBLE_COLUMN = 7.16
EXPORT_DPI = 600
INK = "#17232E"
MUTED = "#4F606C"
RULE = "#CED8DF"
BLUE = "#0072B2"
VERMILION = "#D55E00"
PURPLE = "#86729C"
WARM_GRAY = "#80766E"
MATERIAL_CMAP = "cividis"


def figure(height):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.0,
        "mathtext.fontset": "cm",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "axes.linewidth": .65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "grid.color": "#738493",
        "grid.alpha": .25,
        "grid.linestyle": (0, (2., 2.)),
        "grid.linewidth": .55,
        "figure.dpi": 180,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": None,
        "savefig.dpi": EXPORT_DPI,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
    })
    return plt.figure(figsize=(DOUBLE_COLUMN, height))


def axes_in(fig, x, y, width, height):
    w, h = fig.get_size_inches()
    return fig.add_axes((x / w, y / h, width / w, height / h))


def text_in(fig, x, y, label, **style):
    w, h = fig.get_size_inches()
    return fig.text(x / w, y / h, label, **style)


def panel_title(fig, x, y, letter, label):
    return text_in(fig, x, y, f"({letter})  {label}", fontsize=9.5, weight="bold", va="center")


def section_image(ax, values, norm, extent, outline=None):
    image = ax.imshow(values, origin="lower", interpolation="nearest", cmap=MATERIAL_CMAP,
                      norm=norm, extent=extent)
    if outline is not None and outline.any() and not outline.all():
        ax.contour(outline, levels=[.5], extent=extent, origin="lower", colors="white", linewidths=.55)
    ax.set_axis_off()
    return image


def scale_bar(ax, fraction, label):
    ax.plot((.08, .08 + fraction), (.077, .077), transform=ax.transAxes, color="white", lw=1.1)
    ax.text(.08, .111, label, transform=ax.transAxes, color="white", fontsize=7.5, va="bottom")


def visible_labels(fig):
    yield from fig.texts
    legends = list(fig.legends)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        yield from ax.texts
        yield ax.title
        legend = ax.get_legend()
        if legend is not None:
            legends.append(legend)
        if not ax.axison:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            yield axis.label
            yield axis.get_offset_text()
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if low - 1e-9 <= tick.get_loc() <= high + 1e-9:
                    yield tick.label1
                    yield tick.label2
    for legend in legends:
        if legend.get_visible():
            yield legend.get_title()
            yield from legend.get_texts()


def audit_layout(fig):
    fig.canvas.draw()
    scale = fig.dpi / 72.
    padding = .45 * scale
    labels, errors = [], []
    for label in visible_labels(fig):
        name = label.get_text()
        if not label.get_visible() or not name.strip():
            continue
        if not 7.5 <= label.get_fontsize() <= 10.:
            errors.append(f"{label.get_fontsize():g} pt for {name!r}")
        if any('\u4e00' <= char <= '\u9fff' for char in name):
            errors.append(f"Non-English label {name!r}")
        box = Text.get_window_extent(label, fig.canvas.get_renderer())
        if (box.x0 < -padding or box.y0 < -padding or box.x1 > fig.bbox.x1 + padding
                or box.y1 > fig.bbox.y1 + padding):
            errors.append(f"Out of bounds: {name!r}")
        labels.append((name, box))
    for (name_a, a), (name_b, b) in combinations(labels, 2):
        width = min(a.x1, b.x1) - max(a.x0, b.x0)
        height = min(a.y1, b.y1) - max(a.y0, b.y0)
        if width > scale * 1.15 and height > scale * 1.15:
            errors.append(f"Overlap: {name_a!r} and {name_b!r}")
    if errors:
        raise ValueError("\n".join(errors))
    return len(labels)


def verify_exports(pdf, png, size):
    with Image.open(png) as raster:
        expected = tuple(round(value * EXPORT_DPI) for value in size)
        if raster.size != expected or any(abs(value - EXPORT_DPI) > .01 for value in raster.info["dpi"]):
            raise ValueError(f"Unexpected PNG export {raster.size}, {raster.info['dpi']} dpi")
    if shutil.which("pdfinfo"):
        info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
        match = re.search(r"^Page size:\s+([\d.]+) x ([\d.]+) pts", info, re.MULTILINE)
        if match is None or any(abs(float(value) - 72. * length) > .015
                                for value, length in zip(match.groups(), size, strict=True)):
            raise ValueError("PDF dimensions disagree with the article layout")
    if shutil.which("pdffonts"):
        fonts = subprocess.check_output(["pdffonts", str(pdf)], text=True).splitlines()[2:]
        if not fonts or any("TrueType" not in row or row.split()[-5] != "yes" for row in fonts if row.strip()):
            raise ValueError("PDF text fonts must be embedded TrueType")


def save_figure(fig, output, title):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        labels = audit_layout(fig)
        size = fig.get_size_inches()
        with TemporaryDirectory(prefix="figure-", dir=output.parent) as staging:
            pdf, png = Path(staging) / "figure.pdf", Path(staging) / "figure.png"
            fig.savefig(pdf, metadata={"Title": title, "CreationDate": None, "ModDate": None})
            fig.savefig(png)
            verify_exports(pdf, png, size)
            pdf.replace(output.with_suffix(".pdf"))
            png.replace(output.with_suffix(".png"))
        print(f"{output.name}: {size[0]:.2f} × {size[1]:.2f} in, {labels} labels, PDF and {EXPORT_DPI} dpi PNG")
    finally:
        plt.close(fig)
