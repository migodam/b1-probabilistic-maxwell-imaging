"""Combine independent blind starts and adjacent relays for the high-size fail grid."""
from __future__ import annotations

import argparse
from collections import Counter

from experiment_io import HERE, save_record, write_csv
from summarize import read_rows


def number_list(seq):
    return " ".join(f"{v:g}" for v in seq)


def joint(r):
    return r["pass_joint"]=="True"


def combine(result_root):
    by_id = {}
    # Identical routes from the two batches retain the earlier long-ladder
    # result. The complete individual logs are preserved for accounting.
    for path in (result_root/"relay_stages.csv",result_root/"relay_direct/relay_stages.csv"):
        for row in read_rows(path):
            if float(row["size"]) in (4.,6.):
                by_id.setdefault(row["obs_id"],{}).setdefault(row["route"],row)
    rows = []
    for p in read_rows(result_root/"phase_map.csv"):
        if p["all_baselines_failed"]!="True" or float(p["size"]) not in (4.,6.):
            continue
        all_trials=list(by_id.get(p["obs_id"],{}).values())
        d=float(p["size"])
        direct=sorted((r for r in all_trials if r["direct"]=="True"),key=lambda r:float(r["start_size"]))
        passed=[r for r in direct if joint(r)]
        maximum=max((float(r["last_ratio"]) for r in passed),default=None)
        failure_above=min((float(r["last_ratio"]) for r in direct if not joint(r)
                           and maximum is not None and float(r["last_ratio"])>maximum),default=None)
        failure_below=sum(maximum is not None and float(r["last_ratio"])<maximum and not joint(r) for r in direct)
        anchored=[r for r in all_trials if r["anchor"]=="True" and r["adjacent"]=="True"]
        relay=[r for r in all_trials if not r["target_only"]=="True" and int(r["stages"])>2]
        overall=sorted((r for r in all_trials if joint(r)),key=lambda r:float(r["relative_l2"]))
        rows.append(dict(obs_id=p["obs_id"],specimen=p["specimen"],size=d,aperture=int(p["aperture"]),
                         noise_pct=int(p["noise_pct"]),any_observed_recovery=bool(overall),
                         number_of_routes=len(all_trials),ordered_direct_starts=number_list(float(r["start_size"]) for r in direct),
                         direct_starts_passed=number_list(float(r["start_size"]) for r in passed),
                         direct_pass_count=len(passed),max_tested_direct_ratio=max((d/float(r["start_size"]) for r in direct),default=None),
                         max_passing_direct_ratio=maximum,lowest_tested_fail_ratio_above_pass=failure_above,
                         failures_at_smaller_ratio=failure_below,adjacent_anchored_completed=bool(anchored),
                         adjacent_anchored_passed=any(joint(r) for r in anchored),
                         other_multistep_routes_tested=len(relay),
                         other_multistep_routes_passed=sum(joint(r) for r in relay),
                         best_passing_path=overall[0]["route"] if overall else None,
                         best_passing_port_error=overall[0]["rel_y_fit"] if overall else None,
                         best_passing_material_error=overall[0]["relative_l2"] if overall else None))
    return rows


def summary(rows):
    r={
        "cases":len(rows),
        "direct_tested":sum(bool(x["ordered_direct_starts"]) for x in rows),
        "direct_passed":sum(x["direct_pass_count"]>0 for x in rows),
        "anchored_completed":sum(x["adjacent_anchored_completed"] for x in rows),
        "anchored_passed":sum(x["adjacent_anchored_passed"] for x in rows),
        "any_recovered":sum(x["any_observed_recovery"] for x in rows),
        "nonmonotone_direct":sum(x["failures_at_smaller_ratio"]>0 for x in rows),
        "number_of_high_targets_with_routes":sum(x["number_of_routes"]>0 for x in rows),
        "unique_high_routes":sum(x["number_of_routes"] for x in rows),
    }
    r["by_aperture_and_size"] = {
        f"{a}_{d:g}":{
            "denominator":sum(x["size"]==d and x["aperture"]==a for x in rows),
            "recovered":sum(x["size"]==d and x["aperture"]==a and x["any_observed_recovery"] for x in rows),
            "direct":sum(x["size"]==d and x["aperture"]==a and x["direct_pass_count"]>0 for x in rows),
            "anchored":sum(x["size"]==d and x["aperture"]==a and x["adjacent_anchored_passed"] for x in rows),
        } for a in (360,180,90) for d in (4.,6.)
    }
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=type(HERE),default=HERE/"results")
    a=p.parse_args()
    rows=combine(a.results)
    write_csv(a.results/"relay_boundary_grid.csv",rows)
    save_record(a.results/"relay_boundary_summary.json",summary(rows))


if __name__=="__main__":
    main()
