"""Compare the 10-second prefix and 30-second raw from the same trajectories."""
from collections import defaultdict
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = dict(soft_cie="Soft-CIE",hard_cie="Hard-CIE",nie="NIE",som="SOM")
VIEWS = {"raw10_prefix":"10 s prefix","raw":"30 s raw"}


def read_csv(name):
    with (HERE/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def select(row):
    return row["cohort"]=="dielectric" and row["split"]=="double" and row["calibration"]=="multipole"


def main():
    paired = [row for row in read_csv("PAIRED_SWEEP_SCORES.csv")
              if row["split"]=="double" and row["calibration"]=="multipole"]
    scored = [row for row in read_csv("PORT_SCORES.csv")
              if row["split"]=="double" and row["calibration"]=="multipole"]
    stats = [row for row in read_csv("PAIRED_STATISTICS.csv") if select(row)]
    pred = json.loads((HERE/"PREDICTION_SEAL.json").read_text())
    costs = json.loads((HERE/"COSTS.json").read_text())
    by_paired_case = defaultdict(dict)
    by_endpoint = defaultdict(dict)
    for row in paired:
        by_paired_case[(row["arm"],row["case"])][row["endpoint"]] = row
    for row in scored:
        by_endpoint[(row["arm"],row["case"],row["layout"])][row["endpoint"]] = row
    fields = ("arm","case","layout")
    hardware, = {r["hardware"] for r in scored}
    changepoints = []
    for identifier, pair in sorted(by_endpoint.items()):
        start, end = (pair[s] for s in VIEWS)
        row = dict(zip(fields,identifier,strict=True), cluster=start["cluster"],
                   short_selected_step=start["selected_step"], long_selected_step=end["selected_step"],
                   short_selected_stage=start["selected_stage"], long_selected_stage=end["selected_stage"],
                   long_last_stage=end["last_raw_stage"], long_status=end["raw_status"],
                   short_er=start["error"], long_er=end["error"], short_train=start["train_objective"],
                   long_train=end["train_objective"])
        if start["error"]!="" and end["error"]!="":
            row["delta10_30"] = float(start["error"])-float(end["error"])
        changepoints.append(row)
    changes = {}
    table = {(r["arm"],r["endpoint"]):r for r in stats}
    for arm in NAMES:
        paired_valid = [values for (a,_),values in by_paired_case.items() if a==arm and
                        all(r["delta"]!="" for r in values.values())]
        personal = [row for row in changepoints if row["arm"]==arm]
        changes[arm] = dict(
            flips=sum(float(row["raw10_prefix"]["delta"])*float(row["raw"]["delta"])<0 for row in paired_valid),
            stage_advances=sum(int(row["long_selected_stage"])>int(row["short_selected_stage"])
                               for row in personal if row["long_selected_stage"]!="" and row["short_selected_stage"]!=""),
            held_improves=sum(row.get("delta10_30",0)>1e-12 for row in personal),
            held_worsens=sum(row.get("delta10_30",0)<-1e-12 for row in personal))
    tradeoffs = sum(row.get("delta10_30",0)<-1e-12 and float(row["long_train"])<float(row["short_train"])
                    for row in changepoints)
    lines=[
        "# Fresnel 双留出｜同一轨迹 10 与 30 CPU 秒",
        "",
        f"主评分前登记的历史八频次控制包含五件介质配置。每个条件的连续和交错四算法均在同一主机（{hardware}）执行。"
        "10 秒列是这条 30 秒轨迹的已审计前缀。材料、预算之外的设置与主暗室比较相同。",
        "",
        "| 反演器 | 10 s 五配置差均值 | 30 s 五配置差均值 | 10 s 扫描胜/负/平 | 30 s 扫描胜/负/平 |"
        " 严格胜负翻转/8 | 更长的点来自更晚阶段/16 | 同布局留出改善/恶化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm,title in NAMES.items():
        short,end=(table[arm,view] for view in VIEWS)
        changes_arm=changes[arm]
        stats_cell=lambda r: "/".join(r[k] for k in ("sweep_wins","sweep_losses","sweep_ties"))
        lines.append(f"| {title} | {float(short['mean_delta']):.3f} | {float(end['mean_delta']):.3f} |"
                     f" {stats_cell(short)} | {stats_cell(end)} | {changes_arm['flips']} | {changes_arm['stage_advances']} |"
                     f" {changes_arm['held_improves']}/{changes_arm['held_worsens']} |")
    lines += [
        "",
        "正差表示交错布局预测更准。最后一列分别跟踪两个布局内延长预算对共同双留出的影响。"
        f"有 {tradeoffs} 个布局×反演器×频次的训练代价降低，同时双留出误差上升。",
        "",
        "| 反演器 | 完成阶段日程 | 到时 | 失败 | 30 s 最后阶段 1/2/3 | 30 s raw CPU 中位秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm,c in costs["arm"].items():
        lines.append(f"| {NAMES[arm]} | {c['schedule_finish']} | {c['time_limit']} | {c['failures']} |"
                     f" {c['last_stage_1']}/{c['last_stage_2']}/{c['last_stage_3']} | {c['raw_cpu_p50']:.2f} |")
    lines += [
        "",
        f"共封存 {len(pred['entries'])} 个独立运行，每个保存两种可用时刻的原频复场预测。"
        f"反演收费 {costs['totals']['raw_CPU']:.1f} CPU 秒，同轨迹前缀共用计算。"
        f"离线预测共 {pred['full_CPU_seconds']:.1f} CPU 秒。",
        "",
        "[预算冻结合同](FREEZE_ZH.md) · [各频次配对](PAIRED_SWEEP_SCORES.csv) ·"
        " [逐轨迹前缀变化](PREFIX_TRANSITIONS.csv) · [配置统计](PAIRED_STATISTICS.csv) · [成本](COSTS.json)",
    ]
    (HERE/"REPORT_LONG30_ZH.md").write_text("\n".join(lines)+"\n")
    (HERE/"BUDGET_SUMMARY.json").write_text(json.dumps(dict(stats=stats,changes=changes),ensure_ascii=False,indent=2)+"\n")
    fields = list(dict.fromkeys(key for row in changepoints for key in row))
    with (HERE/"PREFIX_TRANSITIONS.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        writer.writerows(changepoints)


if __name__=="__main__":
    main()
