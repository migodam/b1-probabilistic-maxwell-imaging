"""Compact paired evidence and charged work for the report."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
VIEWS = ("nominal", "equal_CPU", "equal_wall", "equal_FFT")
SUITES = ("long", "basin", "measured", "archive")
MEAS = "heldout_relative_complex_L2"


def read(file):
    with (RESULTS/file).open() as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["case"], row["arm"], row["initial"], int(row["steps_per_stage"])


def num(row, field):
    value = row.get(field)
    return float(value) if value not in (None, "") else None


def outcomes(rows, view, arm, control, metric):
    left = {(r["case"], r["initial"], r["steps_per_stage"]): r
            for r in rows if r["view"] == view and r["arm"] == arm and r.get(metric)}
    right = {(r["case"], r["initial"], r["steps_per_stage"]): r
             for r in rows if r["view"] == view and r["arm"] == control and r.get(metric)}
    keys = sorted(left.keys() & right.keys())
    dif = [(k, num(left[k], metric) - num(right[k], metric)) for k in keys]
    out = {
        "arm": arm, "control": control, "metric": metric, "view": view,
        "pairs": len(keys), "smaller_error": sum(delta < 0 for _, delta in dif),
        "larger_error": sum(delta > 0 for _, delta in dif),
        "median_difference": median(delta for _, delta in dif) if dif else None,
    }
    if dif and all(left[k].get("success") and right[k].get("success") for k in keys):
        out.update(added_successes=sum(right[k]["success"] == "0" and left[k]["success"] == "1" for k in keys),
                   lost_successes=sum(right[k]["success"] == "1" and left[k]["success"] == "0" for k in keys))
        by_case = defaultdict(list)
        for k,_ in dif:
            by_case[k[0]].append((int(left[k]["success"]),int(right[k]["success"])))
        out["by_case_successes"] = {c:[sum(a for a,b in pairs),sum(b for a,b in pairs)]
                                   for c,pairs in by_case.items()}
    return out


def total_cost(rows):
    return {field: sum(float(r.get(field) or 0) for r in rows) for field in
            ("paid_CPU_s", "paid_wall_s", "paid_FFT_2D", "paid_LU", "physical_audits",
             "material_inner_evaluations", "material_inner_iterations")}


def table(rows, fields, view="nominal"):
    selected=[]
    for r in rows:
        if r["view"]==view:
            row={f:r[f] if f in ("case","arm","initial","status") else num(r, f) for f in fields}
            selected.append(row)
    return selected


def main():
    all_rows = {s:read(f"{s}_scores.csv") for s in SUITES}
    all_costs = {s:read(f"{s}_costs.csv") for s in SUITES}
    unique = {key(r):r for s in SUITES for r in all_costs[s]}
    basins=all_rows["basin"]
    measured=all_rows["measured"]
    success = {v:{a:sum(int(r["success"] or "0") for r in basins if r["view"]==v and r["arm"]==a and r["status"]=="completed")
                  for a in sorted({r["arm"] for r in basins})} for v in VIEWS}
    pair = [outcomes(basins,v,a,c,"relative_L2") for v in VIEWS
            for a,c in (("d1","f1"),("d1","soft"),("d1","nfft"),("d2","f1"),
                        ("d2","soft"),("f1","soft"),("f1_pc","f1"))]
    heldout_pair = [outcomes(measured,v,a,c,MEAS) for v in ("nominal","equal_CPU")
                    for a,c in (("d1","f1"),("d1","soft"),("d1","nfft"),("d2","soft"),("d2","f1"),("f1","soft"))]
    base=("case","arm","steps_per_stage","step","physical_relative_error",
          "physical_objective","CPU_s","wall_s","FFT_2D","LU")
    report = {
        "completed": {s:sum(r["status"]=="completed" for r in all_costs[s]) for s in SUITES},
        "unique_main_and_archive_runs":len(unique),
        "charged_unique":total_cost(unique.values()),
        "charged_by_suite_shared_runs_in_long_and_basin":{s:total_cost(all_costs[s]) for s in SUITES},
        "basin_successes_out_of_90":success, "basin_l2_paired":pair,
        "measured_paired":heldout_pair,
        "long_nominal": table(all_rows["long"],base+("relative_L2","interior_L2","IoU","true_air_leakage")),
        "long_terminal": table(all_rows["long"],base+("relative_L2","interior_L2","IoU","true_air_leakage"),"terminal"),
        "measured_nominal":table(measured,base+(MEAS,"peak","heldout_channels")),
        "measured_equal_CPU":table(measured,base+(MEAS,"peak","heldout_channels"),"equal_CPU"),
        "max_fixed_beta_current_delta":max(float(r["max_current_block_delta"]) for r in unique.values()),
        "max_fixed_beta_material_delta":max(float(r["max_material_block_delta"]) for r in unique.values()),
        "max_objective_replay_error":max(float(r["max_train_objective_replay_error"]) for r in unique.values()),
    }
    (RESULTS/"evidence_summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:report[k] for k in ("completed","charged_unique","basin_successes_out_of_90")},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
