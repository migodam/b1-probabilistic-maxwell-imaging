"""Plot measured wall-time regimes and paired material / blind-wave endpoints."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
INK, GRID = "#243144", "#dce4ea"
STYLE = {
    "zero_loose": ("松 CG", "#6b788c"), "zero_jacobi_loose": ("松 Jacobi", "#849aa3"),
    "zero_tight2": (r"CG $10^{-2}$", "#609ed1"), "zero_tight3": (r"CG $10^{-3}$", "#3077a6"),
    "zero_tight4": (r"CG $10^{-4}$", "#114e75"), "zero_woodbury": ("Woodbury", "#bf5829"),
    "classic": ("Classic-Born", "#8c653b"), "pf": ("PF-Born", "#127c67"),
    "adaptive": ("自适应 CG", "#79659a"),
}
DOMAINS = {"TE": ("2D TE", "s"), "TM Classic": ("2D TM 经典", "o"),
           "TM Strong": ("2D TM 强散射", "^"), "3D PEC": ("3D 单 PEC", "D")}


def setup():
    plt.rcParams.update({"font.family": ["Hiragino Sans GB", "DejaVu Sans"], "font.size": 10,
                         "font.weight": 300, "axes.titleweight": 300,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#b9c7d1",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "xtick.color": INK, "ytick.color": INK, "grid.color": GRID,
                         "grid.linewidth": .6, "axes.unicode_minus": False, "pdf.fonttype": 42})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def crossover(path, out):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    rows = [r for r in rows if r["tangent"].startswith("voxel") and r["damping"] == "0.012" and r["port_order"] == "0"]
    residual_dual = {(r["field_side"], r["complex_channels"]): float(r["max_normal_residual"])
                     for r in rows if r["method"] == "woodbury"}
    grids = sorted({int(r["field_side"]) for r in rows})
    channels = sorted({int(r["complex_channels"]) for r in rows})
    fig, axs = plt.subplots(1, 2, figsize=(13.7, 6.1), layout="constrained")
    fig.suptitle("同一 PEC 物理切线上的线性步交叉", x=.01, ha="left", fontweight=600, fontsize=17)
    norm = TwoSlopeNorm(vmin=-2.2, vcenter=0., vmax=2.2)
    for ax, (method, heading, tolerance) in zip(axs,
        (("jacobi_1e-4", r"实用相对残差 $10^{-4}$", 1e-4),
         ("jacobi_1e-10", r"近精确相对残差 $10^{-10}$", 1e-10)), strict=True):
        a = np.full((len(grids), len(channels)), np.nan)
        cells = {}
        for row in rows:
            if row["method"] != method:
                continue
            index = grids.index(int(row["field_side"])), channels.index(int(row["complex_channels"]))
            a[index] = float(row["woodbury_over_method"])
            cells[index] = row
        image = ax.imshow(np.log10(a), origin="lower", cmap="RdBu",
                          norm=norm, interpolation="nearest", aspect="auto")
        for (i, j), row in cells.items():
            ratio = a[i, j]
            if float(row["max_normal_residual"]) > tolerance:
                ax.add_patch(Rectangle((j-.49, i-.49), .98, .98, fill=False, hatch="//",
                                       edgecolor="#6b4331", lw=.0, zorder=2))
            if residual_dual[row["field_side"], row["complex_channels"]] > tolerance:
                ax.add_patch(Rectangle((j-.48, i-.48), .96, .96, fill=False, hatch="xx",
                                       edgecolor=INK, lw=.0, zorder=2))
            ax.text(j, i, f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.1f}", ha="center",
                    va="center", fontsize=7.5, color="white" if abs(np.log10(ratio)) >= 1.3 else INK)
        ax.set_xticks(range(len(channels)), channels)
        ax.set_yticks(range(len(grids)), [f"${n}^3$ · {n**3:,}" for n in grids])
        ax.set_xlabel("独立复通道数")
        ax.set_ylabel("正演网格边数 · 材料体素数")
        ax.set_title(heading, loc="left", pad=10)
    bar = fig.colorbar(image, ax=axs, shrink=.93, aspect=26)
    bar.set_ticks((-2., -1., 0., 1., 2.), labels=("0.01×", "0.1×", "1×", "10×", "100×"))
    bar.set_label("Woodbury 耗时 / Jacobi CG 耗时")
    fig.text(.02, -.045, "蓝色区域 Jacobi CG 更快。单斜线代表 CG 未达相对残差，交叉线代表 Woodbury 未达。"
                        " 每点三次轮转实测。端口子集、迟期阻尼和真实图表数值另见原表。", fontsize=9)
    save(fig, out, "crossover")


def pec_endpoints(rows, out):
    metrics = (("material_l2", r"连续材料相对 $L_2$"), ("h1_sigma", r"未见端口 H1 / $\sigma$"),
               ("h2_sigma", r"新频率 H2 / $\sigma$"))
    methods = tuple(m for m in STYLE if m != "zero_jacobi_loose")
    order = {m: i for i, m in enumerate(methods)}
    fig, axs = plt.subplots(4, 3, figsize=(14, 11), layout="constrained")
    fig.suptitle("六件单 PEC 目标的同机墙钟消融", x=.01, ha="left", fontsize=17, fontweight=600)
    for axes, (grid, budget) in zip(axs, ((14, 12.), (14, 20.), (20, 12.), (20, 20.)), strict=True):
        items = [r for r in rows if r["variant"].startswith("main") and r["domain"] == "3D PEC"
                 and r["grid"] == grid and r["budget_s"] == budget and "material_l2" in r]
        for ax, (key, label) in zip(axes, metrics, strict=True):
            for mother in sorted({r["mother"] for r in items}):
                one = sorted((v for v in items if v["mother"] == mother), key=lambda r: order[r["method"]])
                ax.plot([order[r["method"]] for r in one], [r[key] for r in one], color="#aab6c1",
                        lw=.75, marker=".", markersize=3, alpha=.7)
            for m in methods:
                values = [r[key] for r in items if r["method"] == m]
                if values:
                    ax.scatter(order[m], np.median(values), color=STYLE[m][1], zorder=3, s=45,
                               marker="D", edgecolors="white", linewidths=.7)
            ax.set_title(f"${grid}^3$ · {budget:g} 秒 · {label}", loc="left", fontsize=11)
            ax.set_xticks(range(len(methods)), [STYLE[m][0] for m in methods], rotation=25, ha="right", fontsize=8)
            ax.grid(axis="y")
    save(fig, out, "pec_endpoints")


def cost_and_eiv(rows, summary, out):
    colors = {"native": "#1c777c", "mid": "#cb9437", "high": "#a5373e"}
    fig, axs = plt.subplots(2, 2, figsize=(13., 9.2), layout="constrained")
    fig.suptitle("内层耗时与反馈噪声的配对证据", x=.01, ha="left", fontsize=17, fontweight=600)
    domains = [Line2D([0], [0], color=INK, lw=0, marker=m, label=l) for l, m in DOMAINS.values()]
    methods = [Line2D([0], [0], color=c, lw=0, marker="o", label=name) for name, c in STYLE.values()]
    for j, budget in enumerate((12., 20.)):
        ax = axs[0, j]
        for cell in (v for v in summary["main"] if v["budget_s"] == budget):
            for name, stat in cell["methods"].items():
                med = stat["median"]
                if med["material_l2"] is None:
                    continue
                ax.scatter(med["linear_completed_wall_s"], med["material_l2"], color=STYLE[name][1],
                           marker=DOMAINS[cell["domain"]][1], s=46,
                           edgecolors=INK if cell["grid"] == 20 else "white", linewidths=.85)
        ax.set_xscale("symlog", linthresh=.02)
        ax.set_title(f"{budget:g} 秒 · 全场对象", loc="left")
        ax.set_xlabel("已完成的内层线性步总耗时中位（秒）")
        ax.set_ylabel(r"连续材料相对 $L_2$ 中位")
        ax.grid()
        ax.legend(handles=domains if j == 0 else methods, loc="best", fontsize=8, ncol=2)
        ax = axs[1, j]
        by_cell = {}
        for row in rows:
            if row["grid"] != 20 and row["budget_s"] == budget and row["method"] in ("classic", "pf"):
                by_cell.setdefault((row["mother"], row["noise_lane"]), {})[row["method"]] = row
        for (mother, noise), pair in by_cell.items():
            if "classic" not in pair or "pf" not in pair:
                continue
            pf, born = pair["pf"], pair["classic"]
            if not pf.get("pf_feedback_eiv_ratio") or "material_l2" not in pf or "material_l2" not in born:
                continue
            ax.scatter(pf["pf_feedback_eiv_ratio"], 100*(pf["material_l2"]/born["material_l2"]-1),
                       marker=DOMAINS[pf["domain"]][1], color=colors[noise], alpha=.8,
                       s=36, edgecolors="white", linewidths=.65)
        ax.axvline(.5, color="#9ba8b2", linestyle="--", lw=1.)
        ax.axhline(0., color="#9ba8b2", lw=1.)
        ax.set_xscale("log")
        ax.set_title(f"{budget:g} 秒 · 暖启动噪声重放（主网格）", loc="left")
        ax.set_xlabel("反馈扰动 / 测得反馈信号（EIV）")
        ax.set_ylabel("相对 Classic-Born 材料误差变化（%）")
        ax.grid()
    markers = [Line2D([0], [0], color=colors[k], lw=0, marker="o", label=l)
               for k, l in (("native", "原档"), ("mid", "0.001"), ("high", "0.01"))]
    axs[1, 0].legend(handles=markers, title="训练复波 RMS", loc="best", fontsize=9)
    save(fig, out, "cost_eiv")


def volume_maps(rows, out):
    methods = ("zero_loose", "zero_tight4", "zero_woodbury")
    pec = [r for r in rows if r["variant"].startswith("main") and r["budget_s"] == 20.
           and r["domain"] == "3D PEC" and r.get("holdout_artifact")]
    for mother in sorted({r["mother"] for r in pec}):
        volumes = []
        for grid in (14, 20):
            for method in methods:
                row = next((r for r in pec if r["mother"] == mother and r["grid"] == grid and r["method"] == method), None)
                if row is None:
                    continue
                with np.load(ROOT / row["holdout_artifact"], allow_pickle=False) as score:
                    if not volumes:
                        volumes.append(("参考", score["truth"], "独立采样"))
                    volumes.append((f"${grid}^3$ · {STYLE[method][0]}", score["material"],
                                    rf"$L_2$ {row['material_l2']:.3f} · IoU {row['iou']:.3f}"))
        truth = volumes[0][1]
        mask = np.maximum(truth, 0.)
        center = [int(round(v)) for v in np.sum(np.indices(truth.shape) * mask, axis=(1, 2, 3)) / mask.sum()]
        fig, axs = plt.subplots(3, len(volumes), figsize=(2.22*len(volumes), 6.9), layout="constrained")
        fig.suptitle(f"{mother} · 20 秒后材料的三正交剖面", x=.01, ha="left", fontsize=17, fontweight=600)
        for j, (title, vol, subtitle) in enumerate(volumes):
            for i, axis in enumerate(("YZ", "XZ", "XY")):
                ax = axs[i, j]
                color = ax.imshow(np.take(vol, center[i], axis=i).T, cmap="viridis", vmin=0., vmax=7.,
                                  origin="lower", interpolation="nearest")
                if i == 0:
                    ax.set_title(title + "\n" + subtitle, fontsize=10)
                if j == 0:
                    ax.set_ylabel(axis)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.colorbar(color, ax=axs, label=r"$\mathrm{Re}(\mathrm{tr}\,\chi)/3$", shrink=.82)
        save(fig, out, f"cuts_{mother}")


def planar_maps(rows, out):
    methods = ("zero_loose", "zero_tight4", "zero_woodbury", "classic", "pf")
    for domain, tag in (("TM Classic", "tm_classic"), ("TM Strong", "tm_strong"), ("TE", "te")):
        items = {(r["mother"], r["method"]): r for r in rows if r["domain"] == domain
                 and r["variant"] == "main14/20s" and r.get("holdout_artifact")}
        mothers = sorted({m for m, _ in items})
        if not mothers:
            continue
        fig, axes = plt.subplots(len(mothers), 1 + len(methods),
                                figsize=(12.5, 1.85 * len(mothers) + 1.2), squeeze=False, layout="constrained")
        fig.suptitle(DOMAINS[domain][0] + " · 20 秒原始单频波", x=.01, ha="left", fontsize=16, fontweight=600)
        for i, mother in enumerate(mothers):
            for j, method in enumerate((None, *methods)):
                ax = axes[i, j]
                row = items.get((mother, method)) if method else next(v for (m, _), v in items.items() if m == mother)
                ax.set_xticks([])
                ax.set_yticks([])
                if row is None:
                    continue
                with np.load(ROOT / row["holdout_artifact"], allow_pickle=False) as result:
                    if domain == "TE":
                        field = result["material" if method else "truth"]
                    else:
                        field = np.abs(result["chi" if method else "truth_fine"])
                color = ax.imshow(field, origin="lower", cmap="viridis", interpolation="nearest",
                                  vmin=0., vmax=7. if domain == "TE" else 5.)
                if i == 0:
                    ax.set_title(STYLE[method][0] if method else "参考")
                if j == 0:
                    ax.set_ylabel(mother, fontsize=8)
                if method:
                    ax.set_xlabel(f'{row["material_l2"]:.3f} / {row["iou"]:.3f}', fontsize=8)
        fig.colorbar(color, ax=axes, shrink=.8, label=r"$\mathrm{Re}\,\chi$" if domain == "TE" else r"$|\chi|$")
        save(fig, out, f"maps_{tag}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="results", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    parser.add_argument("--crossover-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup()
    crossover(args.results / "crossover/crossover.csv", args.out)
    if args.crossover_only:
        return
    rows = json.loads((args.results / "solver_results.json").read_text())
    summary = json.loads((args.results / "solver_summary.json").read_text())
    pec_endpoints(rows, args.out)
    cost_and_eiv(rows, summary, args.out)
    volume_maps(rows, args.out)
    planar_maps(rows, args.out)


if __name__ == "__main__":
    main()

