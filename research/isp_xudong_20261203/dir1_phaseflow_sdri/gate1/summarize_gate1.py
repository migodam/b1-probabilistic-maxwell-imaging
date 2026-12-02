"""Summarize paired, independently verified Gate-1 endpoints."""
import argparse
import csv
import json
from pathlib import Path

from inputs import HERE

CLASSICAL = ("dbim_tv", "soft_cie", "hard_cie")
ARMS = (*CLASSICAL, "rytov_unwrapped", "phase_flow")
MEASURED = ("source_only", "receiver_only", "double")


def number(row, key):
    value = row.get(key, "")
    return float(value) if value else None


def formal_row(case_rows, info):
    records = []
    for arm in ARMS:
        row = case_rows.get(arm)
        if row is None:
            continue
        records.append(dict(arm=arm, audited=row["audit_check"] == "verified",
                            l2=number(row,"relative_l2"), source_only=number(row,"source_only"),
                            receiver_only=number(row,"receiver_only"), double=number(row,"double"),
                            train=number(row,"train"), negative_to_positive=number(row,"negative_to_positive"),
                            cavity_fill=number(row,"cavity_fill"), background_rms=number(row,"background_rms"),
                            online_seconds=number(row,"online_wall_s"), cpu_seconds=number(row,"online_cpu_s"),
                            online_stop=row["online_stop"]))
    check = dict(id=info["id"], group=info["group"], cluster=info["cluster"], records=records,
                 qualification=info["phaseflow_qualification"], assessment="incomplete")
    if info["phaseflow_qualification"] != "qualified":
        check["assessment"] = "diagnostic"
        return check
    if not all(arm in case_rows and case_rows[arm]["audit_check"] == "verified"
               for arm in (*CLASSICAL,"phase_flow")):
        return check
    method = next(record for record in records if record["arm"] == "phase_flow")
    controls = [record for record in records if record["arm"] in CLASSICAL]
    if "_null__" in info["id"]:
        false_amplitude = method["negative_to_positive"]
        check.update(assessment="null_guard", false_amplitude_ratio=false_amplitude,
                     null_guard_pass=false_amplitude is not None and false_amplitude < .25)
        return check
    keys = MEASURED if info["group"] == "fresnel" else ("l2", "double")
    contrasts = {}
    for key in keys:
        value = method[key]
        reference = min((record for record in controls if record[key] is not None),
                        key=lambda record: record[key], default=None)
        if value is None or reference is None:
            return check
        standard = reference[key]
        contrasts[key] = dict(method=value, baseline=standard, baseline_arm=reference["arm"],
                              fractional_reduction=(standard-value)/standard if standard else None,
                              pass_10pct=standard > 0 and value <= .9*standard)
    check.update(assessment="measured_holdout" if info["group"] == "fresnel" else "synthetic_joint",
                 metric_comparison=contrasts, combined_pass=all(x["pass_10pct"] for x in contrasts.values()))
    return check


def stage_receipts(directory, ids):
    stages = []
    for ident in ids:
        file = directory/ident/"phase_flow.json"
        if not file.is_file():
            continue
        record = json.loads(file.read_text())
        boundary = next((row for row in record["history"] if row["event"] == "original_continuation_start"), {})
        counts = record["counts"]
        transformed = counts.get("transformed_updates", 0)
        dbim = counts.get("inverse_updates", 0) - transformed
        stages.append(dict(id=ident, qualification=record["input_qualification"], transformed_updates=transformed,
                           original_updates=dbim, original_start_wall_s=boundary.get("wall_s"),
                           original_start_cpu_s=boundary.get("cpu_s"),
                           original_start_nonzero=boundary.get("initial_nonzero"),
                           wall_s=record["elapsed_wall_s"], cpu_s=record["elapsed_cpu_s"],
                           transformed_stop=record["transformed_stop"], final_stop=record["stop"]))
    return stages


def all_arm_cost(directory):
    receipts = [json.loads(path.read_text()) for path in directory.glob("*/*.json")]
    statuses = sorted({row["input_qualification"] for row in receipts})
    by_status = {}
    for status in statuses:
        rows = [r for r in receipts if r["input_qualification"] == status]
        by_status[status] = {"arms":len(rows),
                             "sum_wall_s":sum(r["elapsed_wall_s"] for r in rows),
                             "sum_cpu_s":sum(r["elapsed_cpu_s"] for r in rows)}
    return by_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring", type=Path, default=HERE/"scoring")
    parser.add_argument("--runs", type=Path, default=HERE/"runs")
    args = parser.parse_args()
    registry = json.loads((HERE/"input_audit.json").read_text())["cases"]
    selected = {}
    with (args.scoring/"metrics.csv").open() as f:
        for r in csv.DictReader(f):
            if r["band"] == "pooled" and r["endpoint"] == "selected":
                selected.setdefault(r["case"], {})[r["arm"]] = r
    output = [formal_row(selected.get(c["id"],{}),c) for c in registry.values()]
    clusters = sorted({(x["group"],x["cluster"]) for x in output if x.get("combined_pass")})
    group_counts = {group:sum(g==group for g,_ in clusters) for group in ("basin","weak","fresnel","multiring")}
    guards = {x["cluster"]:x["null_guard_pass"] for x in output if x["assessment"]=="null_guard"}
    for r in output:
        if r["assessment"] in ("measured_holdout","synthetic_joint","null_guard"):
            print(r["id"],r["assessment"],r.get("combined_pass",r.get("null_guard_pass")))
    (args.scoring/"gate1_comparisons.json").write_text(json.dumps(
        dict(cases=output, cluster_counts=group_counts, null_guards=guards,
             phaseflow_stages=stage_receipts(args.runs, registry), arm_costs=all_arm_cost(args.runs)), indent=2)+"\n")


if __name__ == "__main__":
    main()
