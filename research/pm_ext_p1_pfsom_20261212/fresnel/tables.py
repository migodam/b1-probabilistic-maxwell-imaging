"""Numeric report tables from the audited score exports. No direct observation access."""
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
DATA = HERE/"evidence"
NAMES = {"dbim":"DBIM–LM","som":"SOM","tsom":"FFT-TSOM"}
def rows(file):
    return list(csv.DictReader((DATA/(file+".csv")).open()))


def text(v,kind):
    if v=="":
        return "—"
    if kind=="p":
        return f"{100*float(v):.2f}%"
    if kind=="e":
        return f"{float(v):.2e}"
    return f"{float(v):.{kind}f}"


def table(infile,keys,fmt,labels):
    out = ["| 实物 | 方法 | "+" | ".join(labels)+" |","|:---|:---|"+"---:|"*len(keys)]
    for v in rows(infile):
        out.append(f'| {v["target"]} | {NAMES[v["method"]]} | '+
                   ' | '.join(text(v[k],d) for k,d in zip(keys,fmt,strict=True))+" |")
    return "\n".join(out)


def angular():
    r = rows("angles")
    parts = {g:{(v['target'],v['method']):v for v in r if v['group']==g}
             for g in ("receiver","source","both")}
    out = ["| 实物 | 方法 | 训练 PP | 未见接收 | 未见发射 | 双留出 | 墙钟 s |",
           "|:---|:---|---:|---:|---:|---:|---:|"]
    for tag,x in parts["receiver"].items():
        values = [x["fit_rel_l2"]]+[p[tag]["relative_l2"] for p in parts.values()]
        out.append(f"| {tag[0]} | {NAMES[tag[1]]} | "+
                   " | ".join(text(t,"p") for t in values)+f' | {text(x["fit_seconds"],2)} |')
    return "\n".join(out)


def build():
    chunks = [
        "## 原相位下的复波误差",
        table("main",["fit_rel_l2","cross_only_24","in_pp_24","in_tp_24","out_pp_24","out_tp_24","out_tp_48"],
              "p"*7,["训练 PP","同频 TP","5.25 PP","5.25 TP","带外 PP","带外 TP","带外 TP，48³"]),
        "## 发表几何上的名义材料误差",
        table("main",["contrast_rel_l2","inside_epsilon_rmse","outside_epsilon_rms_over_air","iou","iou_ceiling"],
              ("p",3,4,3,3),["对比度 Rel-L2","纯内部 RMSE","纯背景 RMS","体积 IoU","网格上限"]),
        "## 辅助拟合与物理重解",
        table("auxiliary_gap",["aux_data_rms_upper","physics_data_rms","physics_aux_gap_lower"],
              "ppp",["辅助误差上限","材料全波误差","预测差下限"]),
        "## 4 GHz 独立留角",
        angular(),
        "## 算力与审计",
        table("main",["selected_s","fit_seconds","fit_cpu_seconds","readout24_s","readout48_s","total_seconds"],
              (1,1,1,1,1,1),["接纳时刻","拟合墙钟","拟合 CPU","24³ 读出","48³ 读出","费用合计"])
    ]
    (DATA/"tables.md").write_text("\n\n".join(chunks)+"\n")


if __name__=="__main__":
    build()
