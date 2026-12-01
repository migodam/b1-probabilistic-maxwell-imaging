"""Assemble the production count, paid costs, and article figures from sealed outputs."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path

import numpy as np

from part1_io import HERE, read_json, write_json
from score_part1 import verify_seals, choose, prediction_file

MODES = ("full","prefix_four","prefix_eight","terminal")
GROUPS = ("primary","austria","history","fresnel")
FORENSIC_ARMS = ("hard_cie","vl_hard_cie","soft_cie","vl_soft_cie")


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def count_predictions(run, roster, methods):
    raw=[]
    for obs,method in product(roster,methods):
        p=prediction_file(run,obs["id"],method)
        r=read_json(p.with_suffix(".json"))
        assert r["observation_id"]==obs["id"] and r["arm"]==method
        asserts = [r["updates"]==900, len(r["audits"])==19,
                   r["best_index"]==choose(r)["candidate_index"]]
        if not all(asserts):
            raise ValueError(f"Invalid paid trajectory {p}")
        r.update(block=obs["block"], observation_group=obs["group"])
        raw.append(r)
    return raw


def timing_stats(rows):
    evaluate=lambda k: float(sum(r[k] for r in rows))
    return dict(runs=len(rows), online_wall_s=evaluate("online_wall_s"),
                actual_job_wall_s=evaluate("actual_job_wall_s"), online_CPU_s=evaluate("online_CPU_s"),
                actual_job_CPU_s=evaluate("actual_job_CPU_s"), gpu_interval_s=evaluate("device_interval_s"),
                serialization_wall_s=evaluate("serialization_wall_s"),
                common_ingest_wall_repeated_s=evaluate("input_wall_s"),
                dose_wall_s=sum(r["dose"]["wall_s"] for r in rows if r["dose"]),
                all_19_audits=sum(len(r["audits"]) for r in rows),
                physically_qualified=sum(a["qualified"] for r in rows for a in r["audits"]),
                fp64_retries=sum(r["counts"].get("fp64_audit_retries",0) for r in rows),
                LU=int(evaluate("LU")), FFT_2D=int(evaluate("FFT_2D")),
                forward_rhs=sum(r["counts"].get("physical_forward_RHS",0) for r in rows),
                max_gpu_bytes=max(r["gpu_peak_bytes"] for r in rows),
                median_s=float(np.median([r["online_wall_s"] for r in rows])),
                graph_fallback_fits=sum(bool(r["graph_errors"]) for r in rows),
                gate_1e3_trigger=sum(r["first_delta_below_1e3"] is not None for r in rows),
                selected_in_first_600=sum(r["best_step"]<=600 for r in rows),
                selected_from_initial=sum(r["best_step"]==0 for r in rows))


def costs(root, rows, methods):
    run=read_json(root/"production/RUN_RECEIPT.json")
    score=read_json(root/"results/SCORING_RECEIPT.json")
    dev=read_json(root/"development/RUN_RECEIPT.json")
    probe=read_json(root/"development/audit_bench/ORIGINAL_AUDIT_PATH.json")
    fine={}
    for group in ("development","primary"):
        items=[read_json(f) for f in (root/"sealed"/group).glob("*.json")]
        fine[group]=dict(objects=len(items), qualified_forward_wall_s=sum(r["fine_solve"]["wall_s"] for r in items),
             qualified_forward_cpu_s=sum(r["fine_solve"]["cpu_s"] for r in items),
             failed_forward_wall_s=sum(r["fine_solve"].get("retained_original_failed_attempt",{}).get("wall_s",0.) for r in items),
             failed_forward_cpu_s=sum(r["fine_solve"].get("retained_original_failed_attempt",{}).get("cpu_s",0.) for r in items))
    groups={name:timing_stats([r for r in rows if r["observation_group"]==name]) for name in GROUPS}
    arms={name:timing_stats([r for r in rows if r["arm"]==name]) for name in methods}
    total=timing_stats(rows)
    audit=read_json(root/"audit/production/SUMMARY.json")
    stations=read_json(root/"results/DIAGNOSTIC_STATIONARITY_RECEIPT.json")
    cost=dict(production_total=total, production_groups=groups, production_methods=arms,
              production_dispatch_wall_s=run["elapsed_wall_s"], production_dispatch_CPU_s=run["elapsed_CPU_s"],
              unique_input_wall_s=sum(r["load_wall_s"] for r in run["ingestion"]),
              run_devices=dict(torch=run["torch_version"],GPU=run["gpu"],workers=run["worker_count"],math_threads=run["threads"]),
              finer_forward=fine, independent_replay=dict(wall_s=audit["wall_s"],cpu_s=audit["worker_cpu_s"],
                                                          workers=audit["workers"]),
              offline_scoring=score, original_cie_development_wall_s=dev["elapsed_wall_s"],
              original_cie_development_CPU_s=dev["elapsed_CPU_s"],
              audit_path_dev_total_wall_s=probe["total_wall_s"], audit_path_dev_total_CPU_s=probe["total_CPU_s"],
              original_objective_checkpoint_gradient=stations)
    write_json(root/"results/COST.json",cost)
    lines=["# 实付费用与停机", "",
           f"正式 208 套观测 × 8 方法。{run['gpu']} 单进程，PyTorch {run['torch_version']}。"
           f"调度完成于 {run['elapsed_wall_s']:.1f} 秒墙钟，进程 CPU {run['elapsed_CPU_s']:.1f} 秒。",
           "", "按臂计费含候选所需读入、物理剂量、迭代、全部已付费原频审计和回读。"
           "同一观测的训练读入实际只做一次，共同时间重放时对每个比较臂一致计入。"
           "实际作业计时还保存数组。CUDA 事件跨度包含主机准备或提交的空档。", "",
           "| 方法 | 完整轨迹 | 完整在线墙钟合计 s | 中位 s | 实际作业 CPU s | LU | 原频前向 RHS | 触发系数门 | 首选 ≤600 步 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,t in arms.items():
        lines.append(f"| {arm} | {t['runs']} | {t['online_wall_s']:.1f} | {t['median_s']:.2f} | "
                     f"{t['actual_job_CPU_s']:.1f} | {t['LU']} | {t['forward_rhs']} | "
                     f"{t['gate_1e3_trigger']} | {t['selected_in_first_600']} |")
    lines.extend(["", "开方系数门仅记录触发，所有主轨迹跑满 900 步。终点与此前按原目标选出的材料均保留。",
                  "", "| 部分 | 墙钟 s | CPU s |", "|---|---:|---:|"])
    for label,d in fine.items():
        lines.append(f"| {label} 合格细网正演 | {d['qualified_forward_wall_s']:.2f} | {d['qualified_forward_cpu_s']:.2f} |")
        if d["failed_forward_wall_s"]:
            lines.append(f"| {label} 未合格细网尝试 | {d['failed_forward_wall_s']:.2f} | {d['failed_forward_cpu_s']:.2f} |")
    lines.extend([
        f"| 七件开发四格反演 | {dev['elapsed_wall_s']:.2f} | {dev['elapsed_CPU_s']:.2f} |",
        f"| 同候选原频求解路径试验 | {probe['total_wall_s']:.2f} | {probe['total_CPU_s']:.2f} |",
        f"| 封存后的材料与端口评分 | {score['elapsed_wall_s']:.2f} | {score['summed_worker_CPU_s']:.2f} |",
        f"| 独立原频候选重放 | {audit['wall_s']:.2f} | {audit['worker_cpu_s']:.2f} |",
        f"| 诊断点原频梯度 | {stations['wall_s']:.2f} | {stations['cpu_s']:.2f} |",
        "", "正演表统计实际求解段，CPU 恢复、已知未达状态门的早先试次均在内。"
        "几何生成、证据传输、发布和交接不计入在线反演。独立复核的计算见对应统计。",
        "", "[完整逐臂费用](results/COST.json) · [物理与选点复核](ASTRA_FINAL_ZH.md)", ""])
    (root/"COST_LEDGER_ZH.md").write_text("\n".join(lines),encoding="utf-8")
    return cost


def main():
    out=HERE/"results"
    roster=[r for r in read_json(HERE/"ROSTER.json")["observations"] if r["group"]!="development"]
    run=HERE/"production"
    methods=verify_seals(run,roster)
    data=count_predictions(run,roster,methods)
    rows=read_csv(out/"SCORES.csv")
    assert len(rows)==208*(8+4+8+8)
    assert len({(r["observation_id"],r["method"],r["mode"]) for r in rows})==len(rows)
    scores=Counter(r["status"] for r in rows)
    parsed=read_csv(out/"PAIR_STATISTICS.csv")
    major = [r for r in parsed if r["group"] in (*GROUPS,"low_72","history_srap")
             and r["mode"] in ("full","prefix_four") and not "_minus_" in r["contrast_id"]]
    quality=[r for r in read_csv(out/"QUALITY_COUNTS.csv")
             if r["group"] in (*GROUPS,"low_72","history_srap") and r["arm"] in FORENSIC_ARMS]
    prefix_reach=[]
    for group,mode,arm in product(GROUPS,("prefix_four","prefix_eight"),FORENSIC_ARMS):
        subset=[r for r in rows if r["group"]==group and r["mode"]==mode and r["method"]==arm]
        data_steps=[int(r["last_paid_eligible_step"]) for r in subset if r["status"]=="SCORED"]
        prefix_reach.append(dict(group=group,mode=mode,arm=arm,observations=len(subset),
            zero_only=sum(s==0 for s in data_steps),post_anneal_audit=sum(s>600 for s in data_steps),
            no_candidate=len(subset)-len(data_steps)))
    cost=costs(HERE,data,methods)
    dose_ranges={}
    for group in (*GROUPS,"low_72","history_srap"):
        sub=[r for r in data if r["arm"]=="vl_hard_cie"
             and ((group==r["observation_group"]) or (group=="low_72" and r["block"] in ("r13","r14"))
                  or (group=="history_srap" and r["block"]=="srap"))]
        dose_ranges[group]=[min(r["dose"]["alpha0_L"] for r in sub),max(r["dose"]["alpha0_L"] for r in sub)]
    summary=dict(trajectories=len(data), observations=len(roster), independent_objects={
        g:len({r["object_id"] for r in roster if r["group"]==g}) for g in GROUPS},
        row_scores=scores, total_paid_candidates=cost["production_total"]["all_19_audits"],
        total_online_qualified_candidates=cost["production_total"]["physically_qualified"],
        dose_optical_depth=dose_ranges, principal_pair_rows=major, quality=quality,
        common_time_post_anneal_audits=prefix_reach)
    write_json(out/"SUMMARY.json",summary)
    print(f"{len(data)} sealed full trajectories, {len(rows)} score rows, {summary['total_paid_candidates']} original checkpoints")


if __name__=="__main__":
    main()
