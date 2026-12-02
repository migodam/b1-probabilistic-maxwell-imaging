"""Refresh delivery numbers using independent score and execution receipts."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

from routeb_tables import HERE, SCOPES, rows, markdown, compile_tables

LABELS={"austria":"Austria","part1":"Part 1","historical":"历史 96 件","fresnel":"Fresnel"}
EXPECTED={"austria":48,"part1":480,"historical":960,"fresnel":176}
PAIRS=("pde_hard:fourier_hard","pde_soft:fourier_soft")
RETURN=HERE/"dispatch/returned/routeb_narrowed_v1"


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def fmt(val):
    return f"{float(val):+.4f}" if val not in ("",None) else "—"


def receipt_matrix():
    out=[]
    for q in SCOPES:
        qdir=HERE/"scoring"/q
        score=read(qdir/"summary.json")
        mac=read(HERE/"online"/f"{q.upper()}_RECEIPT.json")
        ver=int(score.get("candidate_status",{}).get("verified",0))
        replay_max=None
        misses={}
        slots=rows(qdir/"selected_metrics.csv")
        closures=[float(r["eq135_training_closure"]) for r in slots if r.get("eq135_status")=="verified" and r.get("eq135_training_closure")]
        full_ok=sum(r["status"]=="verified" and r["comparison"]=="all" and r["criterion"]=="full_paid" for r in slots)
        if score:
            misses={k:v for k,v in score.get("candidate_status",{}).items() if k!="verified"}
            errs=[float(r["offline_state_max"]) for r in slots if r["status"]=="verified" and r.get("offline_state_max")]
            replay_max=max(errs,default=None)
        paid=mac.get("returned")
        if paid is None:
            roster=read(HERE/f"data/TRAINING_{q.upper()}.json")["rows"]
            paid=sum(len([x for x in (HERE/"online"/r["case_id"]).glob("*.json")
                          if not x.name.endswith(".error.json")]) for r in roster)
        out.append(dict(queue=q,returned=paid,expected=EXPECTED[q],
                        full_verified=full_ok,verified_replay_slots=ver,score_status=misses,
                        original_state_max=replay_max, verified_eq135_slots=len(closures),
                        eq135_max=max(closures,default=None),
                        batch_elapsed_s=mac.get("elapsed_wall_s")))
    return out


def pairs_matrix():
    table=[]
    for queue in SCOPES:
        ps=rows(HERE/"scoring"/queue/"paired_summary.csv")
        measure=("held_source_rel","held_receiver_rel") if queue=="fresnel" else ("rel_l2","int_l2","iou")
        for criterion in ("common_wall","common_updates"):
            for method in PAIRS:
                for metric in measure:
                    value=next((r for r in ps if (r["comparison"],r["scope"],r["criterion"],r["metric"],r["queue"])
                             ==(method,method,criterion,metric,queue) and r.get("mean_delta")),None)
                    if value:
                        table.append(value)
    return table


def large_progress():
    names=("routeb_6_96","routeb_6_128","routeb_8_128")
    scanned=[]
    for name in names:
        evidence=read(RETURN/name/"EXECUTION_COMPLETE.json")
        path=RETURN/name
        paid=len(list(path.glob("*/*/*/*.npz"))) if evidence else 0
        if evidence and paid==0:
            paid=len(list(path.rglob("*.npz")))
        scanned.append(dict(job=name,completed=bool(evidence),returned=paid,expected=14))
    return scanned


def article(status,pairs):
    f=HERE/"REPORT_ROUTE_B_ZH.md"
    raw=f.read_text()
    left,right="<!-- MAC_DATA_START -->","<!-- MAC_DATA_END -->"
    start,end=raw.index(left)+len(left),raw.index(right)
    metrics={"held_source_rel":"留源","held_receiver_rel":"留收","rel_l2":"全图 L2","int_l2":"内部 L2","iou":"IoU"}
    table=[]
    for p in pairs:
        scope="同墙钟" if p["criterion"]=="common_wall" else "同更新"
        methods="Hard" if starts_hard(p["comparison"]) else "Soft"
        ci=f'[{fmt(p["CI95_low"])}, {fmt(p["CI95_high"])}]' if p["CI95_low"] else "—"
        table.append((LABELS[p["queue"]],scope,methods,metrics[p["metric"]],p["observations"],p["objects"],fmt(p["mean_delta"]),ci))
    panel=[
        markdown(("队列","回传路线","独立合格末端","经复算前缀槽","原状态最大相对残差","式 (13.5) 核验槽"),
                 [(LABELS[d["queue"]],f'{d["returned"]}/{d["expected"]}',d["full_verified"],
                   d["verified_replay_slots"],d["original_state_max"],d["verified_eq135_slots"]) for d in status]),
        "严格共同前缀各自采用同观察的两个方法实付交集。差值为九点减同秩 Fourier。CI 以独立物体聚类。Austria 六条件为一个几何，CI 留空。",
        markdown(("队列","前缀","空间","指标","观测","物体","平均差","95% CI"),table),
        "全部臂、跨框架及共同预算内无合格候选的槽位见实验大表和独立评分回执。"
    ]
    f.write_text(raw[:start]+"\n\n"+"\n\n".join(panel)+"\n\n"+raw[end:],encoding="utf-8")


def starts_hard(pair):
    return pair.startswith("pde_hard")


def main():
    compile_tables()
    s=receipt_matrix()
    p=pairs_matrix()
    published={"mac_queues":s,"gpu_views":large_progress(),
               "independent_double":read(HERE/"verification/independent_double.json").get("max_error"),
               "gate":read(HERE/"LAYER2_DECISION.json")}
    (HERE/"DELIVERY_STATUS.json").write_text(json.dumps(published,ensure_ascii=False,indent=2)+"\n")
    article(s,p)
    print(json.dumps({"mac":s,"gpu":published["gpu_views"]},ensure_ascii=False))


if __name__=="__main__":
    main()
