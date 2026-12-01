"""Plot calibrated wave residuals against the instability of recovering impedance."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from gate1 import OUT

FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
if FONT.is_file():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams["font.weight"] = "light"
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "svg.fonttype":"path", "savefig.facecolor":"white"})
COLORS = {"direct":"#146b79", "virtual":"#be5727"}
SHAPES = {"calibrated_quiet":"o", "calibrated_stress":"^", "grade2_calibrated":"s"}

def main():
    g1=json.loads((OUT/"scores.json").read_text())["per_condition"]
    g2=json.loads((OUT.parent/"gate2_virtual"/"scores.json").read_text())["rows"]
    fig, axes=plt.subplots(1,2,figsize=(10,4.25),sharey=True,layout="constrained")
    for ax, rows in zip(axes,(g1,g2)):
        if ax==axes[0]:
            by_group = ((v["noise_case"], method, v["arms"][method]["held_receiver_noiseless"]["relative_complex_L2"],
                 v["arms"][method]["error_over_target_signal"]) for v in rows if v["noise_case"]!="ideal"
                 for method in COLORS)
            ax.set_title("第一关 · 完整八端口")
        else:
            by_group = ((m["mode"],m["arm"],m["held_clean"]["relative_complex_L2"],
                 m["target_normalized_reconstruction"])
                 for v in rows for m in v["fits"] if m["mode"]=="grade2_calibrated")
            ax.set_title("第二关 · 预选弱目标转移子集")
        for mode, method, x,y in by_group:
            ax.scatter(x*100,y,c=COLORS[method],marker=SHAPES[mode],alpha=.69,
                       s=27, linewidth=0)
        ax.set(xscale="log",yscale="log",xlim=(.00045,.25),ylim=(4e-5,24),
               xlabel="留出加载接收复波相对误差 (%)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.grid(which="major",color="#dfe4e7",linewidth=.55)
        ax.axhline(1,color="#6f7477",linestyle="--",linewidth=.75)
        ax.axhline(.2,color="#a8aeb0",linestyle=":",linewidth=.75)
        ax.text(.00055,1.17,"目标信号",color="#575d61")
    axes[0].set_ylabel("离对角阻抗恢复误差 / 目标信号")
    handles=[Line2D([],[],marker="o",linestyle="none",color=v,label=n,markersize=5)
             for n,v in [("直接八链",COLORS["direct"]),("虚拟三链",COLORS["virtual"])]]
    handles.extend(Line2D([],[],marker=t,linestyle="none",color="#52616a",label=n,markersize=5)
                   for t,n in [("o","较低接收噪声"),("^","压力噪声"),("s","转移子集完整误差")])
    fig.legend(handles=handles, loc="outside lower center",ncols=5,frameon=False,fontsize=9)
    for ext in ("svg","png"):
        fig.savefig(OUT/f"wave_error_vs_impedance.{ext}",dpi=190)
    plt.close(fig)

if __name__=="__main__":
    main()
