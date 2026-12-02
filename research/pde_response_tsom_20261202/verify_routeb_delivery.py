"""Reconcile final coverage and independent numerical receipts with the frozen campaign."""
from __future__ import annotations

import argparse
from collections import Counter
import json

from routeb_tables import HERE, rows, SCOPES
from refresh_routeb_summary import large_progress


def verify():
    expected=json.loads((HERE/"FROZEN_MAC.json").read_text())
    arms=expected["arms"]
    delivery={}
    paid=total=0
    for queue in SCOPES:
        manifest=json.loads((HERE/"data"/f"TRAINING_{queue.upper()}.json").read_text())
        required={(r["case_id"],arm) for r in manifest["rows"] for arm in arms}
        total+=len(required)
        verified=Counter()
        missing=[]
        malformed=[]
        max_anchor=max_lock=max_basis_leak=0.
        fulls=set()
        for source,arm in sorted(required):
            f=HERE/"online"/source/(arm+".json")
            if not f.is_file() or not f.with_suffix(".npz").is_file():
                missing.append((source,arm))
                continue
            paid+=1
            p=json.loads(f.read_text())
            if (p.get("observation_id"),p.get("arm"),p.get("dtype"))!=(source,arm,"complex128"):
                malformed.append((source,arm,"identity_precision"))
            if not p.get("audits"):
                malformed.append((source,arm,"no_physical_audit"))
                continue
            verified[p["stop_reason"]]+=1
            if arm not in arms[:4]:
                continue
            for stage in p["stages"]:
                index=stage["stage"]
                if (stage["rank"],stage["protected"],stage["gate"])!=(expected["ranks"][index],
                        expected["protected"][index],expected["delta_gate"]):
                    malformed.append((source,arm,"stage_rank_or_stop"))
                max_anchor=max(max_anchor,stage["anchor_zero_jump"])
                if stage.get("hard_lock_relative_error") is not None:
                    max_lock=max(max_lock,stage["hard_lock_relative_error"])
                for group in stage["group_diagnostics"]:
                    if group["effective_rank"]!=stage["rank"]:
                        malformed.append((source,arm,"post_basis_rank"))
                    max_basis_leak=max(max_basis_leak,group.get("visible_leak",0.))
        outcome=rows(HERE/"scoring"/queue/"selected_metrics.csv")
        failures=Counter()
        eq_values=[]
        eq_receiver=[]
        for r in outcome:
            if (r["comparison"],r["criterion"])==("all","full_paid") and r["status"]=="verified":
                fulls.add((r["observation_id"],r["arm"]))
            if r["status"]!="verified":
                failures[r["status"]]+=1
            if r.get("eq135_status")=="verified" and r.get("eq135_training_closure"):
                eq_values.append(float(r["eq135_training_closure"]))
            if r.get("eq135_status")=="verified" and r.get("eq135_receiver_closure"):
                eq_receiver.append(float(r["eq135_receiver_closure"]))
        delivery[queue]={"expected":len(required),"returned":len(required)-len(missing),
                         "missing":missing,"format_errors":malformed,"stop_reason_counts":verified,
                         "max_affine_jump":max_anchor,"max_Hard_relative_leak":max_lock,
                         "max_dark_basis_visible_overlap":max_basis_leak,
                         "full_selected_verified":len(fulls),"replay_slots":len(outcome),
                         "replay_slot_status":failures,"eq135_train_max":max(eq_values,default=None),
                         "eq135_held_receiver_max":max(eq_receiver,default=None)}
    numeric=json.loads((HERE/"verification/independent_double.json").read_text())
    contract=[f for f in ("REPORT_ROUTE_B_ZH.md","THEORY_REFINEMENT_B_ZH.md","REPRODUCE_ZH.md",
                           "COST_LEDGER.csv","LAYER2_MATCHED_RATIOS.csv","ROUTE_B_TABLES_ZH.md")
             if not (HERE/f).is_file()]
    issue=bool(contract or not numeric["passed"] or any(
        v["format_errors"] or v["max_affine_jump"]>1e-10 or v["max_Hard_relative_leak"]>1e-8 for v in delivery.values()))
    return dict(issue=issue,mac_returned=paid,mac_expected=total,unwritten_deliverables=contract,
                mac=delivery,gpu=large_progress(),double_precision_max_error=numeric["max_error"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-mac",action="store_true")
    args=parser.parse_args()
    doc=verify()
    path=HERE/"verification"/"delivery_reconciliation.json"
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n")
    brief={k:v for k,v in doc.items() if k!="mac"}
    print(json.dumps(brief,ensure_ascii=False))
    if doc["issue"] or (args.require_mac and doc["mac_returned"]!=doc["mac_expected"]):
        raise SystemExit(1)
