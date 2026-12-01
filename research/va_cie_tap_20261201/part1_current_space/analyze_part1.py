"""Analyze matched contrasts using independent-material resampling."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path

import numpy as np

from part1_io import HERE, read_json, write_json

FACTORIAL = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie")
CONTRASTS = {
    "dose_hard": {"vl_hard_cie": 1, "hard_cie": -1},
    "dose_soft": {"vl_soft_cie": 1, "soft_cie": -1},
    "visibility_lossless": {"soft_cie": 1, "hard_cie": -1},
    "dose_visibility_interaction": {"vl_soft_cie": 1, "soft_cie": -1,
                                    "vl_hard_cie": -1, "hard_cie": 1},
}
for candidate, classical in product(("vl_hard_cie","vl_soft_cie"),
                                     ("nie_common","nie_native","som","csi")):
    CONTRASTS[f"{candidate}_minus_{classical}"] = {candidate: 1, classical: -1}
METRICS = ("rel_l2","int_l2","bg_l2","iou","train_res","physical_objective",
           "held_field_res","held_source_primary","held_receiver_res")
GROUPS = {
    "primary": ("primary",),
    "austria": ("austria",),
    "history": ("r13","r14","srap"),
    "fresnel": ("fresnel_original","fresnel_2001","fresnel_2005_balanced"),
    "low_72": ("r13","r14"),
    "history_r13": ("r13",),
    "history_r14": ("r14",),
    "history_srap": ("srap",),
    "fresnel_original": ("fresnel_original",),
    "fresnel_2001": ("fresnel_2001",),
    "fresnel_2005_balanced": ("fresnel_2005_balanced",),
}
MODES = ("full","prefix_four","prefix_eight","terminal")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if fields:
        with path.open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def wlt(values, metric, tolerance):
    x=np.asarray(values)
    gain=x if metric=="iou" else -x
    return (int(np.sum(gain>tolerance)),int(np.sum(gain< -tolerance)),
            int(np.sum(np.abs(gain)<=tolerance)))


def paired(lookup, weights, metric, tolerance, bootstrap):
    by_unit=defaultdict(list)
    output=[]
    for obs, rows in lookup.items():
        if not all(arm in rows and rows[arm]["status"]=="SCORED" and rows[arm].get(metric)
                   for arm in weights):
            continue
        x=sum(factor*float(rows[arm][metric]) for arm,factor in weights.items())
        object_id=next(iter(rows.values()))["object_id"]
        by_unit[object_id].append(x)
        output.append(dict(observation_id=obs, object_id=object_id, delta=x))
    if not by_unit:
        return None, [], []
    unit_rows=[dict(object_id=o, conditions=len(values), mean_delta=float(np.mean(values)),
                    median_delta=float(np.median(values))) for o,values in sorted(by_unit.items())]
    unit_values=np.array([row["mean_delta"] for row in unit_rows])
    obs_values=np.array([row["delta"] for row in output])
    sample_index=bootstrap(len(unit_rows))
    if sample_index is None:
        limits=[None]*4
    else:
        sample=unit_values[sample_index]
        limits=[*np.quantile(sample.mean(axis=1),[.025,.975]),
                *np.quantile(np.median(sample,axis=1),[.025,.975])]
    nwin,nloss,ntie=wlt(unit_values,metric,tolerance)
    owin,oloss,otie=wlt(obs_values,metric,tolerance)
    result=dict(objects=len(unit_values), observations=len(obs_values),
        mean_delta=float(np.mean(unit_values)),median_delta=float(np.median(unit_values)),
        mean_CI_low=limits[0],mean_CI_high=limits[1],median_CI_low=limits[2],median_CI_high=limits[3],
        object_wins=nwin,object_losses=nloss,object_ties=ntie,
        observation_wins=owin,observation_losses=oloss,observation_ties=otie,
        raw_observation_mean_delta=float(np.mean(obs_values)))
    return result, unit_rows, output


def material_counts(lookup, arm):
    rows=[value[arm] for value in lookup.values() if arm in value and value[arm].get("rel_l2")]
    if not rows:
        return None
    objs=defaultdict(list)
    for value in rows:
        objs[value["object_id"]].append(value)
    quality = [(o,np.mean([float(r["rel_l2"]) for r in rs])<=.5
                and np.mean([float(r["iou"]) for r in rs])>=.7,
                all(r["high_quality"]=="True" for r in rs)) for o,rs in objs.items()]
    return dict(arm=arm, objects=len(objs), views=len(rows),
                high_quality_views=sum(r["high_quality"]=="True" for r in rows),
                runaway_views=sum(r["runaway"]=="True" for r in rows),
                high_quality_object_averages=sum(int(q[1]) for q in quality),
                high_quality_all_views=sum(q[2] for q in quality),
                runaway_object_averages=sum(int(np.mean([float(r["rel_l2"]) for r in rs])>1.5)
                                          for rs in objs.values()))


def phase_rows(rows, tolerance):
    out=[]
    for method,control in (("vl_hard_cie","hard_cie"),("vl_soft_cie","soft_cie")):
        select=[r for r in rows if r["group"]=="primary" and r["mode"]=="full"
                and r["method"] in (method,control)]
        control_by_obs={r["observation_id"]:r for r in select if r["method"]==control}
        for row in select:
            if row["method"]!=method or not row.get("rel_l2"):
                continue
            a=control_by_obs[row["observation_id"]]
            delta=float(row["rel_l2"])-float(a["rel_l2"])
            out.append(dict(observation_id=row["observation_id"], object_id=row["object_id"],
                method=method, control=control, wavelengths=float(row["wavelengths"]),
                support_diameter_wavelengths=float(row["diameter_wavelengths"]),
                shape_family=row["shape_family"], contrast=float(row["fine_peak_chi"]),
                noise=float(row["relative_noise"]), aperture=row["aperture"],
                alpha0_L=float(row["alpha0_L"]), snr_dB=float(row["snr_dB"]),
                delta_full_L2=delta, delta_inside=float(row["int_l2"])-float(a["int_l2"]),
                delta_background=float(row["bg_l2"])-float(a["bg_l2"]),
                delta_IoU=float(row["iou"])-float(a["iou"]),
                delta_unseen_field=float(row["held_field_res"])-float(a["held_field_res"]),
                delta_train_field=float(row["train_res"])-float(a["train_res"]),
                lossless_quality=a["high_quality"]=="True", virtual_quality=row["high_quality"]=="True",
                direction="positive" if delta < -tolerance else "negative" if delta > tolerance else "tie"))
    return out


def select_examples(phase, margin):
    """Just illustrations selected after sealing, kept out of the uncertainty analysis."""
    ordered=sorted(phase,key=lambda r:(r["delta_full_L2"],r["observation_id"],r["method"]))
    output=[]
    used=set()
    for sign,count,candidates in (("positive",3,ordered),("negative",2,list(reversed(ordered)))):
        available=[r for r in candidates if r["direction"]==sign]
        joint=[r for r in available if sign=="negative" or r["delta_inside"] < -margin]
        by_quality=joint+[r for r in available if r not in joint]
        for r in by_quality:
            if r["object_id"] not in used:
                output.append(dict(r,id=r["observation_id"],vl=r["method"]))
                used.add(r["object_id"])
                if sum(x["direction"]==sign for x in output)==count:
                    break
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=HERE/"results")
    p.add_argument("--contract",type=Path,default=HERE/"FROZEN_CONTRACT.json")
    args=p.parse_args()
    data=args.results
    frozen=read_json(args.contract)
    with (data/"SCORES.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    nboot=frozen["physical_CI_resamples"]
    tie=frozen["WLT_absolute_tie"]
    boot_cache={}
    def bootstrap(n):
        if n<2:
            return None
        if n not in boot_cache:
            rng=np.random.default_rng(np.random.SeedSequence([frozen["physical_CI_seed"],n]))
            boot_cache[n]=rng.integers(0,n,size=(nboot,n))
        return boot_cache[n]

    paired_table=[]; unit_table=[]; observation_table=[]; counts=[]
    for group, mode in product(GROUPS,MODES):
        view=[r for r in rows if r["block"] in GROUPS[group] and r["mode"]==mode]
        lookup=defaultdict(dict)
        for r in view:
            if r["method"] in lookup[r["observation_id"]]:
                raise ValueError("A paired observation contains a second result for the same method and mode")
            lookup[r["observation_id"]][r["method"]]=r
        for method in sorted({r["method"] for r in view}):
            one=material_counts(lookup,method)
            if one:
                counts.append(dict(group=group,mode=mode,**one))
        for label, metric in product(CONTRASTS,METRICS):
            result, units, observations=paired(lookup,CONTRASTS[label],metric,tie,bootstrap)
            if result is None:
                continue
            source=dict(group=group,mode=mode,contrast_id=label,metric=metric)
            paired_table.append(dict(source,**result))
            unit_table.extend(dict(source,**x) for x in units)
            if group in ("primary","austria","history","fresnel"):
                observation_table.extend(dict(source,**x) for x in observations)

    phase=phase_rows(rows,tie)
    if len(phase)!=120:
        raise ValueError("Fresh phase analysis needs all 60 observations in both current spaces")
    examples=select_examples(phase,frozen["noninferiority_absolute"])
    write_csv(data/"PAIR_STATISTICS.csv",paired_table)
    write_csv(data/"PAIRED_OBJECTS.csv",unit_table)
    write_csv(data/"PAIRED_OBSERVATIONS.csv",observation_table)
    write_csv(data/"QUALITY_COUNTS.csv",counts)
    write_csv(data/"PHASE_POINTS.csv",phase)
    write_json(data/"DIAGNOSTIC_SELECTION.json",dict(
        rule="Largest full-image paired changes in each direction across the new cohort. "
        "Favorable examples preferentially also improve internal L2 by >0.02. One view and "
        "one current space per distinct object. Used for illustrations only.",
        requested=[3,2], entries=examples))
    print(f"Aggregated {len(paired_table)} matched statistics, {len(unit_table)} object-delta rows")


if __name__=="__main__":
    main()
