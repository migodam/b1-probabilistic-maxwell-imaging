"""Plot persisted analytical Maxwell checks."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    font = Path("/System/Library/Fonts/STHeiti Light.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#253346",
                         "text.color": "#253346", "axes.edgecolor": "#81909c"})
    checks = json.loads((folder/"theory_checks.json").read_text())
    fig, (a,b) = plt.subplots(1,2,figsize=(10,3.9),gridspec_kw={"width_ratios":[1.6,1.]},
                              layout="constrained")
    navy, green, red = "#2a4863", "#0d736f", "#a74637"
    with np.load(folder/"cylinder_objective.npz") as obj:
        a.plot(obj["eps"],100*np.sqrt(2*obj["loss"]),color=navy,lw=1.9)
    marks = checks["one_coordinate"]["sampled_stationary_points"]
    for point in marks:
        if point["kind"] == "minimum":
            a.scatter(point["epsilon"],100*point["rel_ports"],
                      c=green if point["rel_ports"]<.01 else red,s=33,zorder=5,
                      edgecolor="white",lw=.8)
    low, high = marks[3]["epsilon"], marks[5]["epsilon"]
    a.axvspan(low,high,color=green,alpha=.09,zorder=0)
    a.text((low+high)/2,116,"真解的吸引区间",ha="center",color=green,fontsize=10)
    a.set(xlim=(1,8),ylim=(-3,126),xlabel="圆柱相对介电率",ylabel="复端口相对误差（%）")
    a.set_title("同一圆柱的四个局部极小",loc="left",fontsize=13)
    pair = checks["two_subcell_disks"]["pairs"]
    percentages = [r["midpoint_budget_first"]*100 for r in pair]
    x = np.arange(2)
    b.bar(x,percentages,width=.54,color=[navy,green],zorder=3)
    for i,v in enumerate(percentages):
        b.text(i,v+.22,f"{v:.2f}%",ha="center",color=navy,fontsize=11)
    b.axhline(5,color=red,lw=1.3,ls="--",zorder=2)
    b.text(-.36,5.18,"5% 噪声半径",ha="left",color=red,fontsize=9)
    b.set(xlim=(-.52,1.52),ylim=(0,10.6),xticks=x,xticklabels=["0.10 格","0.44 格"],
          xlabel="同一像元内两个候选圆心的间距",ylabel="中点观测到各候选的相对误差（%）")
    b.set_title("同一胞均可对应不同端口",loc="left",fontsize=13)
    for ax in (a,b):
        ax.grid(axis="y",alpha=.17,zorder=0)
        ax.tick_params(length=3,color="#81909c")
    fig.savefig(folder/"maxwell_counterexamples.png",dpi=160,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    main()
