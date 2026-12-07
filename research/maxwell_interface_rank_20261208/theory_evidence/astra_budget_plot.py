"""Plot the signed port-wave error budget from the archived integration results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
KEYS = ("bulk", "near", "tensor_trace", "propagation_remainder", "readout")
ZH = ("体相四阶修正", "近区与自项", "切胞本构迹", "剩余传播", "端口读出")
EN = ("Fourth-order bulk correction", "Near cells and self", "Cut-cell constitutive trace",
      "Remaining propagation", "Port readout")


def draw():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("PingFang SC", "Noto Sans CJK SC", "Heiti TC",
                                   "Arial Unicode MS", "WenQuanYi Zen Hei") if name in fonts), None)
    if cjk:
        plt.rcParams["font.family"] = cjk
    plt.rcParams["axes.unicode_minus"] = False
    rows = json.loads((HERE / "astra_volume_budget.json").read_text())["rows"]
    results = [r for r in rows if r["quad_order"] == 6 and r["bulk_degree"] == 4]
    if len(results) != 2:
        raise ValueError("Both fourth-order operational budgets at the final quadrature are needed.")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.17, right=.98, bottom=.19, top=.77, wspace=.17)
    title = "同一粗网下，体相修正与剩余传播会相消" if cjk else "Bulk and remaining propagation errors can cancel"
    fig.text(.04, .94, title, fontsize=18, weight="bold")
    note = ("24³ 母网，同一球几何，各分量沿 15 个留出复波总偏差的有符号投影"
            if cjk else "24³ parent grid, one sphere geometry, projection on the error of 15 complex held-out ports")
    fig.text(.04, .868, note, fontsize=10, color="#394454")
    y = np.arange(len(KEYS))
    for panel, row in zip(axes, results):
        value = [row["parts"][k]["signed_percent"] for k in KEYS]
        panel.barh(y, value, height=.55, color=["#2d7772" if v >= 0 else "#a9523e" for v in value])
        panel.axvline(0, color="#324454", lw=.9)
        panel.axvline(100, color="#7d8c97", lw=.8, ls="--", zorder=0)
        panel.set_xlim(-153, 230)
        panel.set_yticks(y, ZH if cjk else EN)
        panel.set_xticks((-100,0,100,200))
        panel.spines[["top","right","left"]].set_visible(False)
        panel.tick_params(axis="y", length=0, pad=7)
        panel.set_title(rf"$\epsilon_r={row['eps_real']:g}+0.26i$", loc="left", fontsize=13)
        for yi, v in zip(y, value):
            if v < -60:
                panel.text(v+5, yi, f"{v:+.2f}%", va="center", ha="left", fontsize=9, color="white")
            else:
                panel.text(v + (4 if v >= 0 else -4), yi, f"{v:+.2f}%",
                           va="center", ha="left" if v >= 0 else "right", fontsize=9, color="#283648",
                           bbox=dict(facecolor="white", edgecolor="none", pad=.2))
    axes[0].invert_yaxis()
    label = "占原始波总平方误差的百分比，每个材料条件合计 100%" if cjk else "Percent of original squared wave error, summing to 100% in each panel"
    fig.text(.5, .055, label, fontsize=10, ha="center")
    fig.savefig(HERE / "astra_budget.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
