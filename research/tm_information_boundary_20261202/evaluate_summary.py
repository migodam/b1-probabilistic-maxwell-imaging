"""Recompute chapter-level counts, medians and paired contrasts from published tables."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from baseline_methods import ARMS
from experiment_io import APERTURES, HERE, NOISES, SIZES, SPECIMENS, save_record
from summarize import read_rows


def values(rows,key):
    return [float(r[key]) for r in rows if r.get(key)]


def middle(rows,key):
    v=values(rows,key)
    return median(v) if v else None


def minimum(rows,key):
    return min(values(rows,key),default=None)


def maximum(rows,key):
    return max(values(rows,key),default=None)


def yes(rows,key):
    return sum(r.get(key)=="True" for r in rows)


def selected(rows,role=None,arm=None):
    return [r for r in rows if r["endpoint"]=="selected" and (role is None or r["role"]==role)
            and (arm is None or r["arm"]==arm)]


def cell(rows,aperture=None,noise=None,size=None):
    return [r for r in rows if (aperture is None or int(r["aperture"])==aperture)
            and (noise is None or int(r["noise_pct"])==noise)
            and (size is None or float(r["size"])==size)]


def stage_summary(table):
    active=[r for r in table if r["baselines_finished"]=="6"]
    return dict(total_phase_cells=len(table),fully_sealed_six=len(active),
                initialization_classes=dict(Counter(r["paired_state"] for r in table)),
                local_recovered=yes(table,"local_recovered"),oracle_joint=yes(table,"local_joint"),
                blind_recovered=yes(table,"dbim_recovered"),all_baselines_failed=yes(table,"all_baselines_failed"),
                high_all_baselines_failed=sum(r["all_baselines_failed"]=="True" for r in active if float(r["size"])>=4),
                high_only_oracle=[r["obs_id"] for r in table if float(r["size"])>=4 and r["paired_state"]=="initialization_gap"],
                any_joint=sum(int(r["baseline_pass_count"])>0 for r in active),
                target_region_completely_zero=yes(table,"visible_info_target_zero"))


def method_summary(table,verification_dir):
    shadow=read_rows(verification_dir/"baseline_diagnostics.csv")
    dpcs=read_rows(verification_dir/"dpcs_noise.csv")
    stops=read_rows(verification_dir/"baseline_stationarity.csv")
    out={}
    for name in ARMS:
        lane=selected(table,"main",name)
        low, high=[cell(lane,size=d) for d in SIZES[:2]],[cell(lane,size=d) for d in SIZES[2:]]
        sector={str(a): [cell(lane,a,noise=25,size=d) for d in SIZES] for a in (180,90)}
        out[name]=dict(
            total=len(lane),joint=yes(lane,"pass_joint"),material=yes(lane,"pass_material"),
            passes_by_size=[yes(x,"pass_joint") for x in (*low,*high)],
            data_by_size=[yes(x,"pass_data") for x in (*low,*high)],
            corrected_joint=yes(selected(table,"corrected",name),"pass_joint"),
            median_cpu_s=middle(lane,"cpu_s"), summed_cpu_s=sum(values(lane,"cpu_s")),
            stop=dict(Counter(r["stop"] for r in lane)),
            high_noise_limited={
                ang:[dict(size=d,total=len(s),passes=yes(s,"pass_joint"),
                          median_fit=middle(s,"rel_y_fit"),median_strong_rms=middle(s,"strong_rms"),
                          median_weak_rms=middle(s,"weak_rms"),median_cavity_rms=middle(s,"cavity_rms"),
                          median_background_rms=middle(s,"background_rms"),
                          median_held=middle(s,"held_dual"),median_held_sector=middle(s,"held_dual_visible"),
                          median_native_vie_gap=middle(s,"native_vie_gap")) for d,s in zip(SIZES,lane_set,strict=True)]
                for ang,lane_set in sector.items()})
    return dict(methods=out,trajectory_rows=len(shadow),dpcs_noise_rows=len(dpcs),stationarity_rows=len(stops))


def rank_summary(ranks,angular):
    row={
        "regional_rows":len(ranks),"angular_rows":len(angular),"max_80_held":maximum(angular,"p80_holdout_both"),
        "max_40_held":maximum(angular,"p40_holdout_both"),"max_20_held":maximum(angular,"p20_holdout_both"),
    }
    for a in APERTURES:
        for n in NOISES:
            filt=cell(ranks,a,n)
            row[f"{a}_{n}"]={r:dict(count=len(v),fixed=middle(v,"visible_fixed"),
                                   conditional=middle(v,"visible_conditional"),
                                   zero_conditional=sum(x["visible_conditional"]=="0" for x in v))
                             for r in ("strong","weak","cavity","background")
                             if (v:=[x for x in filt if x["region"]==r])}
    row["80_40_20_by_size"]={str(d):{str(p):maximum([x for x in angular if float(x["size"])==d],
                                                  f"p{p}_holdout_both") for p in (80,40,20)}
                             for d in SIZES}
    return row


def ray_summary(path):
    ray=read_rows(path)
    endpoint=[r for r in ray if r["target"]=="fine_clean"]
    first=[r for r in endpoint if r.get("ka_beta_chi_first_positive")]
    return dict(total_profiles=len(ray),
                near_truth_case=max((int(r["minima_count"]) for r in endpoint),default=None),
                first_ka_min=minimum(first,"ka_beta_chi_first_positive"),
                first_ka_max=maximum(first,"ka_beta_chi_first_positive"),
                first_count=len(first),positive_at_full_true=sum(float(r["a0_slope"])>0 for r in endpoint),
                max_spectral_vs_lu=maximum(endpoint,"spectral_check"),
                all_by_size={str(d):dict(cases=len(x),minima_min=minimum(x,"minima_count"),
                                          minima_max=maximum(x,"minima_count"),
                                          positive=sum(float(r["a0_slope"])>0 for r in x))
                             for d in SIZES if (x:=cell(endpoint,size=d))})


def finite_summary(rows):
    targets=[r for r in rows if r["region"] in ("weak","cavity") and float(r["region_rms_delta"])>.40]
    return dict(records=len(rows),actual_any=yes(rows,"alternate_fits_actual_fixed_radius"),
                region_gt_two_gates_records=len(targets),
                shared_any=yes(targets,"fixed_radius_balls_intersect"),
                actual_large=yes(targets,"alternate_fits_actual_fixed_radius"),
                actual_cases=sorted({r["obs_id"] for r in targets if r["alternate_fits_actual_fixed_radius"]=="True"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=HERE/"results")
    p.add_argument("--baseline",type=Path,default=HERE/"baseline_results")
    o=p.parse_args()
    b=o.results
    phase=read_rows(b/"phase_map.csv")
    full=read_rows(b/"endpoint_scores.csv") or read_rows(b/"endpoint_scores_train.csv")
    relays=read_rows(b/"relay_boundaries.csv")
    relay_stages=read_rows(b/"relay_stages.csv")
    summary=dict(
        phase=stage_summary(phase), methods=method_summary(full,o.baseline),
        info=rank_summary(read_rows(b/"info/regional_tiles12.csv"),read_rows(b/"info/angular.csv")),
        phase_ray=ray_summary(b/"phase/summary_n48.csv"),
        phase_ray_refined=ray_summary(b/"phase/summary_n64.csv"),
        finite=finite_summary(read_rows(b/"finite_witnesses.csv")),
        relay=dict(stage_rows=len(relay_stages),focal_targets=len(relays),
                   anchors_completed=yes(relays,"anchor_chain_completed"),anchors_passed=yes(relays,"anchor_chain_pass"),
                   cases_with_jump=sum(float(r["jumps_tested"])>0 for r in relays),
                   cases_with_successful_jump=sum(float(r["jumps_passed"])>0 for r in relays),
                   successful_max_ratio=maximum(relays,"max_jump_pass"),
                   nonmonotone_cases=[r["obs_id"] for r in relays if r["pass_after_failed_ratio"]=="True"],
                   successful_cases=[r for r in relays if int(r["jumps_passed"])>0 or r["start_passed"]])
    )
    save_record(b/"summary.json",summary)


if __name__=="__main__":
    main()
