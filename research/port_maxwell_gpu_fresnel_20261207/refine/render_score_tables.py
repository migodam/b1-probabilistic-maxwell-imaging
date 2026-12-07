"""Render the sealed Fresnel scorecard as tables with direct links to slices."""

import argparse
import json
from pathlib import Path


METHODS={"dbim":"DBIM–LM 互易回收","cie":"3D FFT-CIE-I","chaumet":"Chaumet–Belkebir CG",
         "dbim_plain":"DBIM–LM 直接端口","dbim_continuation":"低频粗网 → DBIM–LM"}
GROUPS=("cross_only","in_pp","in_tp","out_pp","out_tp")


def percent(value):
    return f"{100*value:.1f}%" if value is not None else "NA"


def waves(row):
    return {(item["group"],item["frequency_MHz"]):item for item in row["complex_blind"]["groups"]}


def markdown(rows):
    lines=["# Fresnel 3D 的 5 组未见复波与体积", "",
           "复波误差越低越好。统计单位是三个真实物体。图示、体积 IoU 与材料误差相对发表资料的名义几何。总时间包括训练、拒绝的试探和封存波形重解。MVP 按一次三分量卷积所处理的列数计，双精度原残差列也计入。",""]
    for key,title in (("iop_processed","官方漂移校正"),("raw_difference","原始总场减空场")):
        chosen=[row for row in rows if row["view"]==key]
        lines.extend([f"## {title}","",
            "| 目标 | 方法 | PP 训练 | 13 频 TP | 5.25 PP | 5.25 TP | 带外 PP | 带外 TP | 材料误差 | 名义 IoU | 总秒数 | 总 MVP | 三切面 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for row in chosen:
            data=waves(row)
            rels=[percent(data[group,None]["rel_l2"]) for group in GROUPS]
            geo=row["geometry"]["geometry_variants"]["figure"]
            fields=[row["target"],METHODS[row["arm"]],percent(row["fit_rel_l2"]),*rels,
                    percent(geo["real_contrast_relative_l2"]),f"{geo['iou_whole_nominal']:.3f}",
                    f"{row['total_seconds']:.1f}",f"{row['overall_mvp']['total']:,}",f"[图]({row['slices']})"]
            lines.append("| "+" | ".join(fields)+" |")
        lines.extend(["", "### 带外 TP 的逐频结果", "",
                      "| 目标 | 方法 | 7.50 GHz | 7.75 GHz | 8.00 GHz | 带外绝对复 RMS |",
                      "|---|---|---:|---:|---:|---:|"])
        for row in chosen:
            data=waves(row)
            rels=[percent(data["out_tp",frequency]["rel_l2"]) for frequency in (7500,7750,8000)]
            fields=[row["target"],METHODS[row["arm"]],*rels,f"{data['out_tp',None]['absolute_complex_rms']:.4g}"]
            lines.append("| "+" | ".join(fields)+" |")
        lines.append("")
    fine_rows=[row for row in rows if "fine_readout" in row]
    if fine_rows:
        lines.extend(["## 同一材料在两种正演网格上的带外 TP", "",
                      "把每个材料体素原样展开成八个细体素后，用同一标定重新计算复波。墙钟为细网格的额外正演时间。", "",
                      "| 目标 | 方法 | 24³ 三频合计 | 48³ 三频合计 | 48³ 7.50 GHz | 48³ 7.75 GHz | 48³ 8.00 GHz | 额外秒数 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for row in fine_rows:
            fine=row["fine_readout"]
            scores=waves(fine)
            fine_rels=[percent(scores["out_tp",frequency]["rel_l2"]) for frequency in (None,7500,7750,8000)]
            fields=[row["target"],METHODS[row["arm"]],percent(waves(row)["out_tp",None]["rel_l2"]),
                    *fine_rels,f"{fine['seconds']:.1f}"]
            lines.append("| "+" | ".join(fields)+" |")
        lines.append("")
    lines.extend(["[逐组与逐频原始分数](scorecard.json) · [复波、材料与时间的冻结口径](../FREEZE_ZH.md)",""])
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.write_text(markdown(json.loads(args.scorecard.read_text())),encoding="utf-8")


if __name__=="__main__":
    main()
