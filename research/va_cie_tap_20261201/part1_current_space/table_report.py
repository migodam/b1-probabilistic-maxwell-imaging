"""Create article tables from the paired statistical and timing ledgers."""
from __future__ import annotations


from part1_io import HERE
from summarize_delivery import read_csv

GROUP = {"primary":"新 20 件","austria":"Austria","history":"历史 96 件","fresnel":"Fresnel 五件",
         "low_72":"R13/R14 低尺寸 72 件","history_srap":"SRAP 24 件",
         "fresnel_original":"Fresnel 2005 原六","fresnel_2001":"Fresnel 2001 配平",
         "fresnel_2005_balanced":"Fresnel 2005 配平"}
PAIR = {"dose_hard":"VL-Hard − Hard","dose_soft":"VL-Soft − Soft",
        "visibility_lossless":"Soft − Hard","dose_visibility_interaction":"剂量 × 可见交互"}
ARMS = {"hard_cie":"Hard","vl_hard_cie":"VL-Hard","soft_cie":"Soft","vl_soft_cie":"VL-Soft",
        "nie_common":"NIE 共同","nie_native":"NIE 原文 β","som":"SOM","csi":"CSI"}
DERIVATION={
    "dose_hard":("vl_hard_cie","hard_cie"),
    "dose_soft":("vl_soft_cie","soft_cie"),
    "visibility_lossless":("soft_cie","hard_cie"),
}
METRIC = {"rel_l2":"全图","int_l2":"内部","bg_l2":"背景","iou":"IoU",
          "held_source_primary":"未见源","held_receiver_res":"未见接收","held_field_res":"未见复场"}
MODES = {"full":"满 900 步","prefix_four":"四格同墙钟","prefix_eight":"八臂同墙钟"}


def z(value):
    return "—" if value in (None,"") else f"{float(value):+.4f}"


def difference(row, part="mean"):
    x=z(row[f"{part}_delta"])
    if row[f"{part}_CI_low"] not in (None,""):
        x+=f" [{z(row[f'{part}_CI_low'])}, {z(row[f'{part}_CI_high'])}]"
    return x


def cell_counts(q,a,b,field):
    if a not in q or b not in q:
        return "—"
    return q[a][field]+"/"+q[b][field]


def table_for(stats, counts, mode):
    lines=[f"### {MODES[mode]}","",
      "| 队列与主读数 | 对照 | 物体／观测 | 平均差与 95% CI | 中位差与 95% CI | 物体胜·负·平 | 观测胜·负·平 | 高质量观测 | 失控观测 |",
      "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    gs=("primary","austria","history","fresnel")
    for group in gs:
        metric="held_source_primary" if group=="fresnel" else "rel_l2"
        q={arm:r for (g,m,arm),r in counts.items() if g==group and m==mode}
        for label in DERIVATION:
            x=stats[group,mode,label,metric]
            a,b=DERIVATION[label]
            w="·".join(x[f"object_{k}"] for k in ("wins","losses","ties"))
            wo="·".join(x[f"observation_{k}"] for k in ("wins","losses","ties"))
            lines.append(f"| {GROUP[group]} {METRIC[metric]} | {PAIR[label]} | {x['objects']}／{x['observations']} | "
                         f"{difference(x)} | {difference(x,'median')} | {w} | {wo} | "
                         f"{cell_counts(q,a,b,'high_quality_views')} | {cell_counts(q,a,b,'runaway_views')} |")
    return lines+[""]


def derived_tables(output=HERE/"results"):
    file=read_csv(output/"PAIR_STATISTICS.csv")
    stats={(r["group"],r["mode"],r["contrast_id"],r["metric"]):r for r in file}
    counts={(r["group"],r["mode"],r["arm"]):r for r in read_csv(output/"QUALITY_COUNTS.csv")}
    lines=["## 四格配对结果","",
           "误差差值为第一臂减第二臂。负值有利于第一臂。IoU 的正值有利于第一臂。"
           "高质量与失控按表中两臂先后顺序展示。物体均值和中位数先汇总同一物体的条件。"
           "Austria 的一个模板无法拟合物体间区间，表中保留六条观测胜负。"
           "Fresnel 缺少逐格材料真值，高质量和失控栏留空。",""]
    for mode in ("full","prefix_four"):
        lines+=table_for(stats,counts,mode)
    lines+=["### 误差来自哪里","",
            "表中为独立物体配对均值和 95% 区间，完整中位数、胜负与八臂同墙钟见数据表。","",
            "| 队列 | 对照 | 内部相对 L₂ | 背景相对 L₂ | IoU |",
            "|---|---|---:|---:|---:|"]
    for group in ("primary","austria","low_72","history_srap"):
        for contrast in DERIVATION:
            values=[difference(stats[group,"full",contrast,metric]) for metric in ("int_l2","bg_l2","iou")]
            lines.append("| "+" | ".join([GROUP[group],PAIR[contrast],*values])+" |")
    lines+=["", "### 实测两个留出方向","",
            "| 队列 | 对照 | 物体 | 未见源均差 | 未见接收均差 |",
            "|---|---|---:|---:|---:|"]
    for g in ("fresnel_original","fresnel_2001","fresnel_2005_balanced","fresnel"):
        for c in DERIVATION:
            a,b=(stats.get((g,"full",c,m)) for m in ("held_source_primary","held_receiver_res"))
            lines.append(f"| {GROUP[g]} | {PAIR[c]} | {a['objects']} | {difference(a)} | "
                         f"{difference(b) if b else '—'} |")
    lines+=["", "### 经典强基线","",
            "各格为分组内的物体等权均差。合成比较全图，暗室比较去互易或配平的未见源。"
            "两列 NIE 采用共同先验与原频选点。原文 β 列采用文献给出的 β 或固定文献参考日程。","",
        "| 队列 | 方法 | 墙钟口径 | 对 NIE 共同 | 对 NIE 原文 β | 对 SOM | 对 CSI |",
        "|---|---|---|---:|---:|---:|---:|"]
    for g in ("primary","austria","history","fresnel"):
        metric="held_source_primary" if g=="fresnel" else "rel_l2"
        for method in ("vl_hard_cie","vl_soft_cie"):
            for mode in ("full","prefix_eight"):
                effects=[difference(stats[g,mode,f"{method}_minus_{other}",metric])
                         for other in ("nie_common","nie_native","som","csi")]
                lines.append("| "+" | ".join([GROUP[g],ARMS[method],MODES[mode],*effects])+" |")
    lines+=["","[逐条件完整得分](results/SCORES.csv) · [完整配对表](results/PAIR_STATISTICS.csv)"
            " · [全队列质量计数](results/QUALITY_COUNTS.csv)",""]
    return "\n".join(lines)


if __name__=="__main__":
    print(derived_tables())
