"""Build auditable Chinese tables from sealed trajectory and cost ledgers."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median, mean


HERE = Path(__file__).resolve().parent
METHODS = ("hard","p_hard","fft_hard","soft","p_soft","fft_soft","nie_native","som","dbim")
QUEUES = {"austria":"Austria 六条件","historical":"R13/R14/SRAP 历史队列",
          "p1":"Part 1 二十个独立材料","fresnel":"Institut Fresnel 实测"}


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def real(row,key):
    return float(row[key]) if row.get(key) else None


def med(rows,key):
    vals=[x for r in rows if (x:=real(r,key)) is not None]
    return median(vals) if vals else None


def object_values(rows, key):
    values=defaultdict(list)
    for r in rows:
        if (value:=real(r,key)) is not None:
            values[r["object_id"]].append(value)
    return [mean(group) for group in values.values()]


def material_stat(rows, key, queue, *, aggregate=median):
    values=object_values(rows,key) if queue in {"p1","historical"} else [
        value for r in rows if (value:=real(r,key)) is not None]
    return aggregate(values) if values else None


def fmt(x, digits=3):
    return "—" if x is None or x == "" else f"{float(x):.{digits}f}"


def tables_single(root, reconciled):
    descriptions={"full_paid":"全日程已付选点","common_wall":"共同实付墙钟","common_updates":"共同更新数"}
    render=[]
    for queue, title in QUEUES.items():
        render.append(f"## {title}\n")
        for phase, heading in (("fixed","固定日程"),("gate","实际开方门")):
            source=root/phase/queue
            if queue=="historical" and (reconciled/phase/queue/"summary.json").is_file():
                source=reconciled/phase/queue
            rows=read_csv(source/"selected_metrics.csv")
            costs=read_csv(source/"online_costs.csv")
            if not rows:
                render.append(f"{heading}等待封存。\n")
                continue
            cost=defaultdict(list)
            for row in costs:
                if row["status"]=="paid":
                    cost[row["arm"]].append(row)
            for criterion, heading2 in descriptions.items():
                if phase=="gate" and criterion!="full_paid":
                    continue
                scope="all" if criterion=="full_paid" else "causal"
                subset=[r for r in rows if r["criterion"]==criterion and r["comparison"]==scope]
                render.extend([f"### {heading} · {heading2}\n", 
                    "|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
                for arm in METHODS:
                    all_rows=[r for r in subset if r["arm"]==arm]
                    if not all_rows:
                        continue
                    r=[x for x in all_rows if x["status"]=="verified"]
                    object_ids={x["object_id"] for x in r}
                    all_quality = sum(all(x.get("high_quality")=="True"
                                          for x in all_rows if x["object_id"]==subject)
                                      for subject in object_ids) if queue!="fresnel" else "—"
                    metrics=[fmt(material_stat(r,"rel_l2",queue)),fmt(material_stat(r,"rel_l2",queue,aggregate=mean)),
                             fmt(material_stat(r,"int_l2",queue)),fmt(material_stat(r,"bg_l2",queue)),
                             fmt(material_stat(r,"iou",queue)),str(sum(x.get("high_quality")=="True" for x in r)),
                             str(all_quality),
                             str(sum(x.get("air_failure")=="True" for x in r)),fmt(med(r,"train_res")),
                             fmt(med(r,"held_source_rel")),fmt(med(r,"held_receiver_rel")),
                             fmt(med(cost[arm],"actual_wall_s"),2)]
                    render.append("|"+"|".join([arm,f"{len(r)}/{len(all_rows)}",str(len(object_ids)),*metrics])+"|")
                render.append("")
            summary=read_csv(source/"paired_summary.csv")
            subset=[r for r in summary if r["metric"] in ("rel_l2","int_l2","iou")
                    and ((r["scope"]=="all" and phase=="gate")
                         or (phase=="fixed" and (r["scope"]=="causal" or r["scope"]==r["comparison"])))
                    and (r["criterion"]=="full_paid" if phase=="gate" else r["criterion"]=="common_wall")
                    and r["comparison"] in {"p_hard:hard","p_soft:soft","p_hard:fft_hard","p_soft:fft_soft",
                                             "p_hard:dbim","p_soft:dbim"}]
            if subset:
                render.extend([f"### {heading} · 独立材料配对 95% CI\n",
                               "|对照|分组|指标|独立材料|均值差|95% CI|",
                               "|---|---|---|---:|---:|---:|"])
                for row in subset:
                    count=row.get("objects_scored", row.get("objects", row.get("object_count")))
                    lo=row.get("CI95_low")
                    hi=row.get("CI95_high")
                    interval="—" if not (lo and hi) else "["+fmt(lo)+", "+fmt(hi)+"]"
                    render.append(f"|{row['comparison']}|{row['queue']}|{row['metric']}|{count}|"
                                  f"{fmt(row.get('mean_delta'))}|{interval}|")
                render.append("")
    return render


def tables_fresnel_coarse(coarse):
    rows=read_csv(coarse/"fixed/fresnel/selected_metrics.csv")
    parts=["## Fresnel 受限成本的粗 Fourier 方向\n"]
    if not rows:
        return parts+["原全 Gram 的掩码与列数压力对照等待封存。\n"]
    parts.extend(["|测量族|方法|合格观测|训练复场|严格留源|独立留收|",
                  "|---|---|---:|---:|---:|---:|"])
    for family in ("2001_balanced","2005_original","2005_balanced"):
        for arm in METHODS[:6]:
            chosen=[r for r in rows if r["cohort"]==family and r["arm"]==arm and r["status"]=="verified"
                    and r["criterion"]=="common_wall" and r["comparison"]=="causal"]
            parts.append("|"+"|".join([family,arm,str(len(chosen)),fmt(med(chosen,"train_res")),
                                       fmt(med(chosen,"held_source_rel")),fmt(med(chosen,"held_receiver_rel"))])+"|")
    return parts+[""]


def tables_fixed(root):
    rows=[]
    for path in sorted(root.glob("*/*.json")):
        r=json.loads(path.read_text())
        if r["method"] not in {"native","ambient_wood","restricted_fd_fresh","restricted_fft_fresh","augmentation_fd"}:
            continue
        hit=r["time_to"].get("1e-06")
        rows.append((r["case"],r["space"],r["method"],None if hit is None else hit["step"],
                     None if hit is None else hit["wall_s"],r["final_gap"],r["counts"]))
    table=["## 独立固定材料电流回放\n",
           "每行采用相对于精确受限最小值的目标差门 (10^{-6})。配对的计时包含建基、建因子和在线目标检查。稠密参考解在计时区间外计算。空白表示 300 步内未达门。\n",
           "|材料|空间|更新|达门步|达门墙钟 s|末端相对目标差|稀疏 LU|",
           "|---|---|---|---:|---:|---:|---:|"]
    for case,space,method,step,wall,gap,ops in rows:
        table.append(f"|{case}|{space}|{method}|{step or '—'}|{fmt(wall,4)}|{gap:.2e}|{ops.get('sparse_LU',0)}|")
    table.append("")
    return table


def tables_large(root):
    parts=["## RTX 4060 多频 6λ 与 8λ\n"]
    for view in ("6_96","6_128","8_128"):
        source=root/view
        metrics=read_csv(source/"metrics.csv")
        scale,side=view.split("_")
        if not metrics:
            parts.append(f"{scale}λ/{side}² 的正式预测和独立留源复算等待封存。\n")
            continue
        parts.extend([f"### {scale}λ/{side}²\n",
                      "|频带|方法|末频合格/计划|高质量|空气|L2 中位|内部 L2 中位|IoU 中位|留源中位|墙钟中位 s|",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for schedule in ("dense","sparse"):
            for arm in dict.fromkeys(r["method"] for r in metrics):
                rows=[r for r in metrics if r["schedule"]==schedule and r["method"]==arm]
                accepted=[r for r in rows if r["terminal_selected"]=="True"]
                a=[int(sum(r["success"]=="True" for r in rows)),int(sum(r.get("air")=="True" for r in rows))]
                parts.append("|"+"|".join([
                    schedule,arm,f"{len(accepted)}/{len(rows)}",*map(str,a),
                    fmt(med(accepted,"rel_l2")),fmt(med(accepted,"int_l2")),fmt(med(accepted,"iou")),
                    fmt(med(accepted,"held_source_common_rx_clean")),fmt(med(rows,"run_wall_seconds"),2),
                ])+"|")
        paired=[r for r in read_csv(source/"paired_summary.csv")
                if r["metric"] in {"rel_l2","success"} and r["comparison"].startswith("r2_")]
        if paired:
            parts.extend(["","|频带|对照|口径|指标|配对物体|均值差|95% CI|",
                              "|---|---|---|---|---:|---:|---:|"])
            for row in paired:
                lo,hi=row.get("CI95_low"),row.get("CI95_high")
                interval="—" if not (lo and hi) else f"[{fmt(lo)}, {fmt(hi)}]"
                parts.append("|"+"|".join([row["schedule"],row["comparison"],row["criterion"],
                                            row["metric"],row["paired_objects"],
                                            fmt(row["mean_delta"]),interval])+"|")
        parts.append("")
    return parts


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--scoring",type=Path,default=HERE/"scoring")
    p.add_argument("--reconciled",type=Path,default=HERE/"scoring_reconciled")
    p.add_argument("--fresnel-coarse",type=Path,default=HERE/"scoring_fresnel_coarse")
    p.add_argument("--large",type=Path,default=HERE/"score_large")
    p.add_argument("--out",type=Path,default=HERE/"TABLES_PCIE_ZH.md")
    args=p.parse_args()
    parts=["# 冻结合同下的逐队列表\n",
           "材料高质量同时要求全图 L2 ≤ 0.5、内部 L2 ≤ 0.5、IoU ≥ 0.7 且结果非空气。组内比较按当时已付并通过原频资格检查的目标选点。Part 1 和历史队列先按独立材料对配对条件等权平均，再计算材料统计。Austria 六条件和 Fresnel 各观测的中位数为描述统计。配对置信区间统一按独立材料或实物重抽样。\n",
           *tables_fixed(HERE/"fixed_current"),*tables_single(args.scoring,args.reconciled),
           *tables_fresnel_coarse(args.fresnel_coarse),*tables_large(args.large)]
    args.out.write_text("\n".join(parts)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
