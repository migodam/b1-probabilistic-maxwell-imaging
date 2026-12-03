"""Render the combined hardware schematic and the original reciprocal benchmarks."""

from importlib import import_module
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
TMTT = HERE.parents[1] / "active_calibration_v3_20261203" / "pub_figures_tmtt"
OUTPUT = HERE / "figures"
HEIGHT = 3.52
TEAL_DARK = "#13786E"
TEAL_PALE = "#E8F5F2"


def draw_reference_chain(ax, fig, style, shape):
    style.panel(fig, .17, 3.34, "a", "Connected array and reference planes")
    shape.box(ax, 5.41, 3.246, 1.56, .188, fc=style.ROSE, ec="#EBD1C8", rad=.045)
    shape.words(ax, 6.19, 3.34, "DUT stays connected", weight="bold", color="#9D3622")

    shape.box(ax, .17, 2.602, 6.82, .555, fc=style.PAPER, ec="#E3E9F0", rad=.062)
    stages = (
        (.255, .75, r"$n$-port VNA", "Raw waves", style.WHITE),
        (1.15, 1.235, r"Upstream $M(\omega,t)$", "Coax drift · crosstalk", style.WHITE),
        (2.50, 1.362, "Switched load board", "Known load states", style.ICE),
        (4.035, 1.015, "Feed lines", r"$D_f(\omega,t)$", TEAL_PALE),
        (5.305, 1.60, "Antennas and chamber", r"At $a$: $Z_a, B_a, G_a, C_a$", style.SAND),
    )
    for x, width, name, detail, fill in stages:
        shape.box(ax, x, 2.653, width, .360, fc=fill, rad=.050, shadow=True)
        shape.words(ax, x + width/2, 2.918, name, weight="bold", fontsize=8.1)
        shape.words(ax, x + width/2, 2.758, detail, color=style.MUTED)
    for left, right in zip(stages, stages[1:]):
        shape.arrow(ax, (left[0] + left[1] + .009, 2.825), (right[0] - .012, 2.825), scale=7, lw=.90)

    for x, name, color in ((3.91, r"Board plane $p$", style.BLUE),
                           (5.178, r"Antenna feed plane $a$", TEAL_DARK)):
        shape.line(ax, ((x, 2.618), (x, 3.046)), color, .9, z=5, ls=(0, (2.0, 2.2)))
        shape.words(ax, x, 3.103, name, color=color, weight="bold")
    shape.line(ax, ((3.91, 2.576), (3.91, 2.540), (6.90, 2.540), (6.90, 2.576)), TEAL_DARK, .63)
    shape.words(ax, 5.405, 2.449, r"Device seen from $p$", color=TEAL_DARK)

    shape.box(ax, .17, 1.992, 6.82, .385, fc=style.PAPER, ec="#E3E9F0", rad=.052)
    shape.words(ax, .302, 2.178, r"Shunts at $p$", color=style.BLUE, weight="bold", ha="left")
    loads = (
        (1.38, .60, "OFF"), (2.09, .60, r"$gI$"), (2.80, .60, r"$2gI$"),
        (3.51, .67, r"Diag $Y_3$"), (4.29, .73, r"Ring $Y_4$"),
    )
    for index, (x, width, name) in enumerate(loads):
        shape.box(ax, x, 2.016, width, .336, fc=style.WHITE,
                  ec="#97BCEF" if index == 4 else "#D8E5F3", rad=.036)
        shape.load_glyph(ax, index, x + width/2, 2.246)
        shape.words(ax, x + width/2, 2.073, name, color=style.BLUE if index == 4 else style.INK)

    shape.box(ax, 5.235, 2.016, 1.665, .336, fc=style.ROSE, ec="#EBD1C8", rad=.039)
    shape.load_glyph(ax, 5, 5.491, 2.17)
    shape.words(ax, 6.225, 2.181, r"Series $R_5=rI$", color="#9D3622", weight="bold")


def draw_bridge(ax, fig, style, shape):
    from matplotlib.patches import FancyArrowPatch

    style.panel(fig, .17, 1.85, "b", "Same-node bridge and downstream bypass")
    node, bridge, feed = 2.13, 3.02, 5.68
    top, bottom = 1.454, 1.210
    for label, y in ((r"Port $i$", top), (r"Port $j$", bottom)):
        shape.words(ax, .31, y, label, ha="left")
        shape.line(ax, ((.88, y), (6.75, y)), style.INK, .88)
        shape.line(ax, ((node, y), (bridge, y)), style.BLUE, 1.32)
        shape.dot(ax, node, y, style.BLUE, .023)
        shape.dot(ax, feed, y, TEAL_DARK, .023)

    shape.resistor(ax, bridge, (top+bottom)/2, (top-bottom)/2, style.BLUE, vertical=True)
    shape.words(ax, node, 1.615, r"Common nodes at $p$", color=style.BLUE)
    shape.words(ax, feed, 1.615, "Downstream feed modes", color=TEAL_DARK)
    shape.words(ax, 2.24, 1.331, r"Switched $R$–$L$ bridge", color=style.BLUE)
    ax.add_patch(FancyArrowPatch(
        (bridge+.06, bottom+.016), (feed-.047, top-.011),
        arrowstyle="-|>", mutation_scale=7.5, lw=1.05, linestyle=(0, (3.4, 2.4)),
        color=style.BRICK, shrinkA=0, shrinkB=0, zorder=5,
    ))
    shape.words(ax, 5.69, 1.102, "State-dependent bypass", color="#9D3622")


def draw_solver(ax, fig, style, shape):
    from matplotlib.patches import Rectangle

    style.panel(fig, .17, .934, "c", "Six-state reciprocal calibration")
    steps = (
        (r"Raw waves $W_k$", r"$\mathrm{GL}(2n,\mathbb{C})$", "LFT gauge", style.PAPER, style.SLATE),
        (r"$Y_0,Y_1,Y_2$", r"$\mathcal{P}=E_N L^{-1}$", "Composite map", style.ICE, style.BLUE),
        (r"Diagonal $Y_3$", r"$V_c$", "Labelled basis", TEAL_PALE, TEAL_DARK),
        ("Reciprocity", r"$E_N E_N^{\mathsf{T}}=-2\mathcal{P}$", "Fix port scales", style.LILAC, style.PURPLE),
        (r"Ring $Y_4$", r"$s_i=\pm1$", "Relative signs", style.SAND, "#9A5109"),
        (r"$R_5$ + S-ML", r"$(M,S_{\mathrm{DUT}})$", "Absolute solve", style.ICE, style.BLUE),
    )
    width, height = 1.032, .542
    for index, (name, equation, role, tint, color) in enumerate(steps):
        x, y = .181 + 1.157*index, .109 + .038*index
        end = index == len(steps) - 1
        shape.box(ax, x, y, width, height, fc=tint, ec="#A9C9EB" if end else style.RULE,
                  rad=.052, shadow=True)
        middle = x + width/2
        shape.words(ax, middle, y+.432, name, color=color, weight="bold")
        shape.words(ax, middle, y+.264, equation, fontsize=8.45)
        shape.words(ax, middle, y+.106, role, color=style.MUTED)
        if end:
            ax.add_patch(Rectangle((x+.063, y+height), width-.126, .014,
                                   fc=style.BLUE, ec="none", zorder=5))
        else:
            shape.arrow(ax, (x+width+.006, y+.257), (x+1.148, y+.295),
                        color=style.SLATE, scale=6.3, lw=.81)


def render_hardware(style, shape):
    fig = style.figure(HEIGHT)
    ax = style.axes_in(fig, 0, 0, style.DOUBLE, HEIGHT)
    ax.set(xlim=(0, style.DOUBLE), ylim=(0, HEIGHT))
    ax.set_axis_off()
    draw_reference_chain(ax, fig, style, shape)
    draw_bridge(ax, fig, style, shape)
    draw_solver(ax, fig, style, shape)
    return style.save(fig, "hardware_and_solver")


def render_reciprocal(style, legacy):
    def publish(fig, _stem):
        for artist in style.visible_text(fig):
            source = artist.get_text()
            published = source.replace("V3 Symplectic", "Symplectic").replace(
                " with V3", " with symplectic normalization"
            )
            if published != source:
                artist.set_text(published)
        return style.save(fig, "reciprocal_calibration")

    names = {"old_alg_ml": "General algebraic", "v3_symp_ml": "Symplectic"}
    legacy.INITIALIZERS = tuple(
        (key, names.get(key, label), color, marker)
        for key, label, color, marker in legacy.INITIALIZERS
    )
    legacy.save = publish
    return legacy.render()


def main():
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix=".calibration_figures_", dir=HERE) as temporary:
        stage = Path(temporary)
        # The shared style initializes its Matplotlib cache beside its own file.
        shutil.copyfile(TMTT / "tmtt_style.py", stage / "tmtt_style.py")
        sys.path[:0] = [str(stage), str(TMTT)]
        style = import_module("tmtt_style")

        # Resolve the shared data module against the original archive for read-only access.
        style.HERE = TMTT
        try:
            import_module("tmtt_data")
        finally:
            style.HERE = stage

        shape = import_module("tmtt_fig1_architecture")
        legacy = import_module("tmtt_fig4_ring_and_symplectic")
        render_hardware(style, shape)
        render_reciprocal(style, legacy)
        for name in ("hardware_and_solver", "reciprocal_calibration"):
            for suffix in ("pdf", "png"):
                artifact = f"{name}.{suffix}"
                (stage / artifact).replace(OUTPUT / artifact)


if __name__ == "__main__":
    main()
