"""Render the matched engineering comparison in two-column format."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, ScalarFormatter
import numpy as np

from engineering_cases import OUTPUT
from engineering_summary import read_table, timing_rows


HERE = Path(__file__).resolve().parent
INK = "#162432"
SLATE = "#64748B"
COBALT = "#0B5CAD"
TEAL = "#0F9D8A"
PURPLE = "#7C3AED"
ORANGE = "#D97706"
ICE = "#EFF6FF"
GRID = "#DCE6F0"
BRIDGE = (
    ("separate_polarizations", "Separate polarization rings", SLATE, "o"),
    ("single_ring", "Single ring", ORANGE, "s"),
    ("two_open_tolerant", "Four-edge-connected ladder", COBALT, "D"),
)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8., "axes.labelsize": 8.5,
        "axes.titlesize": 8.5, "xtick.labelsize": 8., "ytick.labelsize": 8.,
        "legend.fontsize": 7.5, "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SLATE,
        "axes.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.6,
        "ytick.major.size": 2.6, "xtick.major.width": .6, "ytick.major.width": .6,
        "figure.facecolor": "white", "savefig.dpi": 600,
    })


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color=GRID, alpha=.94, linewidth=.6, linestyle=(0, (2, 2)))


def loads_panel(ax, data):
    number = np.arange(1, 7)
    series = (("te", "2D TE", TEAL, "o", "--"), ("pec", "3D single PEC", COBALT, "s", "-"))
    ceiling = 0.
    for physics, label, color, marker, line in series:
        rows = [r for r in data if r["test"] == "load" and r["physics"] == physics]
        lo = np.array([r["paired_min_wall_speedup"] for r in rows])
        hi = np.array([r["paired_max_wall_speedup"] for r in rows])
        med = np.array([r["paired_median_wall_speedup"] for r in rows])
        ceiling = max(ceiling, hi.max())
        ax.fill_between(number,lo,hi,color=color,alpha=.14,linewidth=0)
        ax.plot(number,med,label=label,color=color,marker=marker,ls=line,lw=1.9,ms=4.,zorder=3)
        ax.text(6.12,med[-1],f"{med[-1]:.1f}×",color=color,fontweight="bold",va="center",fontsize=8)
    ax.axhline(1,color=SLATE,linewidth=.8,ls=(0,(3,3)),zorder=1)
    ax.annotate("Equal time",xy=(4.8,1),xytext=(4.8,1.31),color=SLATE,ha="center",fontsize=7.5)
    ax.set_xlim(.84,6.72)
    ymax = ceiling*1.15
    ax.set_ylim(.35,ymax)
    ax.set_xticks(number)
    ax.set_yticks(np.arange(1, ymax, 2))
    ax.set_xlabel("Number of load settings", labelpad=3)
    ax.set_ylabel("Direct / reused wall time", labelpad=4)
    ax.legend(loc="upper left",borderaxespad=.2,frameon=False,handlelength=2.1,
              handletextpad=.55,labelspacing=.45)
    grid(ax)


def tangent_panel(ax, data):
    positions = np.array([0, 1])
    items = [r for r in data if r["test"] == "tangent" and r["setting"] == "One load and Jacobian"]
    ordered = [next(row for row in items if row["physics"]==p) for p in ("te","pec")]
    widths = .28
    top = 0.
    for key, name, color, offset, hatch in (
        ("direct_wall_s_median", "Independent receiver solve", PURPLE, -.16, "///"),
        ("reuse_wall_s_median", "Reuse reciprocal field", COBALT, .16, ""),
    ):
        value = [row[key] for row in ordered]
        top = max(top, max(value))
        artists = ax.bar(positions+offset,value,width=widths,color=color,alpha=.82,
                         edgecolor=color,hatch=hatch,linewidth=.45,label=name,zorder=2)
        labels = [row["material_rhs"].split("/")[0 if offset < 0 else 1] for row in ordered]
        for rect, seconds, rhs in zip(artists,value,labels,strict=True):
            ax.annotate(f"{seconds:.2f} s\n{rhs} RHS",
                        xy=(rect.get_x()+rect.get_width()/2,seconds),xytext=(0,3),
                        textcoords="offset points",ha="center",va="bottom",fontsize=7.5,color=INK)
    ax.set_ylim(0,1.54*top)
    ax.set_xlim(-.55,1.55)
    ax.set_xticks(positions,("2D TE","3D single PEC"))
    ax.set_ylabel("Forward + tangent wall time (s)",labelpad=4)
    ax.legend(loc="upper left",borderaxespad=.18,frameon=False,handlelength=1.05,
              handletextpad=.6,labelspacing=.43)
    grid(ax)


def bridge_panel(ax, data, physics, title, *, left=False):
    for offset, (kind, _, color, marker) in zip((-.18,0.,.18),BRIDGE,strict=True):
        rows = [r for r in data if r["physics"]==physics and r["layout"]==kind]
        for r in rows:
            x = float(r["open_bridges"])+offset
            selected = 100*float(r["median_materialwise_delta_admittance_rel_l2"])
            worst = 100*float(r["median_materialwise_worst_fault_and_gauge_rel_l2"])
            unique = np.isclose(float(r["mean_unique_correct_rate"]),1.)
            if worst>selected*(1+1e-8):
                ax.vlines(x,selected,worst,color=color,linewidth=1.4,alpha=.83)
                ax.hlines(worst,x-.047,x+.047,color=color,linewidth=1.4)
            ax.plot(x,selected,color=color,marker=marker,markerfacecolor=color if unique else "white",
                    markeredgewidth=1.25,ms=5.1,zorder=4)
    ax.set_title(title,loc="left",fontweight="bold",pad=4)
    ax.set_xlim(-.44,2.44)
    ax.set_xticks([0,1,2])
    ax.set_xlabel("Number of open bridges",labelpad=3)
    ax.set_yscale("log")
    ax.set_ylim(1.3,205)
    ax.yaxis.set_major_locator(FixedLocator([2,5,10,25,50,100]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    if left:
        ax.set_ylabel(r"Relative $\Delta Y$ error (%)",labelpad=5)
    else:
        ax.tick_params(axis="y",labelleft=False)
    grid(ax)


def check_text(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors = []
    for artist in fig.findobj(match=lambda ob: isinstance(ob,plt.Text)):
        if not artist.get_visible() or not artist.get_text():
            continue
        extent = artist.get_window_extent(renderer=renderer)
        if extent.x0 < 1 or extent.y0 < 1 or extent.x1 > fig.bbox.x1-1 or extent.y1 > fig.bbox.y1-1:
            errors.append(artist.get_text())
    if errors:
        raise ValueError(f"Text outside figure: {errors}")


def draw(clock,bridge):
    style()
    fig = plt.figure(figsize=(7.16,5.28),dpi=144)
    for x,y,label in ((.037,.952,"(a) Field reuse across loads"),(.537,.952,"(b) Cost of the material tangent"),
                      (.037,.477,"(c) Open bridges and sign ambiguity")):
        fig.text(x,y,label,fontsize=9.5,fontweight="bold",ha="left",va="center")
    fig.text(.962,.477,r"60 dB residual isolation",fontsize=8,ha="right",va="center",color=SLATE)
    aa = fig.add_axes([.101,.596,.386,.304])
    ab = fig.add_axes([.607,.596,.351,.304])
    loads_panel(aa,clock)
    tangent_panel(ab,clock)
    ac = fig.add_axes([.101,.136,.386,.238])
    ad = fig.add_axes([.607,.136,.351,.238],sharey=ac)
    bridge_panel(ac,bridge,"te","2D TE · 16 ports",left=True)
    bridge_panel(ad,bridge,"pec","3D single PEC · 12 ports")
    lines = [Line2D([],[],marker=m,color=c,lw=1.15,ms=4.7,label=name) for _,name,c,m in BRIDGE]
    fig.legend(handles=lines,loc="center",bbox_to_anchor=(.53,.424),frameon=False,ncol=3,
               borderaxespad=0,handlelength=1.55,labelspacing=.55,columnspacing=1.8,handletextpad=.6)
    dots = [Line2D([],[],marker="o",color=INK,markerfacecolor=INK,ls="",ms=4.1,label="Unique signs"),
            Line2D([],[],marker="o",color=INK,markerfacecolor="white",ls="",ms=4.1,label="Multiple sign choices"),
            Line2D([],[],marker="|",color=INK,lw=1.0,ms=6,label="Worst equally fitting sign choice")]
    fig.legend(handles=dots,loc="center",bbox_to_anchor=(.53,.047),frameon=False,ncol=3,
               borderaxespad=0,handlelength=1.5,labelspacing=.45,columnspacing=1.55,handletextpad=.48)
    check_text(fig)
    return fig


def main():
    timing = json.loads((OUTPUT/"timing_contract.json").read_text())
    clock = timing_rows(timing,read_table(OUTPUT/"timing_loads.csv"))
    bridge = read_table(OUTPUT/"bridge_summary.csv")
    fig = draw(clock,bridge)
    destination = HERE/"figures"/"fig4_engineering"
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination.with_suffix(".pdf"))
    fig.savefig(destination.with_suffix(".png"),dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
