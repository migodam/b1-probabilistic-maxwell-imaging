"""Recompute offline pathology scores from saved arrays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label

from basins import physical_loss_key
from design import (C0, DELTA_LEVELS, FREQ, NAMES, REAL, SCALE_X, SIGMA_LEVELS, TRAIN_R, TRAIN_S,
                    ImageBasis, make_waves, material, material_columns, observation_id, score_material)
from observe import B_LEVELS, C, ENDPOINT_FLAT, delta_key, write_json


def load(path):
    return json.loads(path.read_text())


def image_path(out, name, key, grid, arm):
    return out / "images" / observation_id(name, key, grid) / f"{arm}.json"


def measures(out, name, key, grid, arm, wave, basis):
    path = image_path(out, name, key, grid, arm)
    fit = load(path)
    with np.load(path.with_suffix(".npz")) as data:
        weight = np.zeros((2, wave.n))
        q = np.zeros(wave.n, complex)
        truth = np.zeros(wave.n, complex)
        q[basis.ids], truth[basis.ids], weight[:, basis.ids] = data["q"][-1], data["truth"][-1], data["weights"]
        coefficients = data["stage_coef"][-1]
    current = score_material(wave, basis, weight, truth, q)
    fixed = score_material(wave, basis, weight, truth, q, peak=REAL[0])
    record = {"material": current, "fixed_peak": fixed, "ports": fit["ports"],
              "prefix_ports": fit["prefix_ports"], "work": fit["work"],
              "stop": [s["stop"] for s in fit["stages"]]}
    if name in ("separated","multibody_3p5l"):
        xs,ys = wave.xy[basis.ids].T
        raster = len(np.unique(ys)),len(np.unique(xs))
        record["solid_interior"] = interior_voids(q[basis.ids].real.reshape(raster),
                                                  weight[0,basis.ids].reshape(raster))
    if arm == "joint_debye":
        with np.load(out / "observations" / f"{observation_id(name,key,grid)}.npz") as obs:
            regions = obs["region_q"]
        record["debye_parameters"] = parameter_scores(basis, weight, regions, coefficients)
    return record


def interior_voids(predicted, strong):
    """Exploratory filled-disk shell check across relative display thresholds."""
    components,count=label(strong>=.5)
    thresholds=(.4,.5,.6,.7,.8)
    rows=[]
    for i in range(1,count+1):
        support=components==i
        inward=distance_transform_edt(support)
        inward/=np.max(inward)
        rim=np.mean(predicted[(inward>.32)&(inward<.67)])
        center=np.mean(predicted[inward>=.70])
        scale=np.percentile(predicted[support],95)
        areas=[]
        for threshold in thresholds:
            high=(predicted>=threshold*scale)&support
            holes=binary_fill_holes(high)&~high&support
            areas.append(float(np.sum(holes)/np.sum(support)))
        rows.append({"core_to_inner_rim":float(center/rim) if rim>0 else None,
                     "enclosed_dark_area_by_fraction_of_p95":areas})
    return {"thresholds":thresholds,"components":rows}


def parameter_scores(basis, weight, regions, coefficients):
    transform = np.array([material_columns(f, "debye") for f in FREQ])
    region_param = np.linalg.lstsq(np.r_[transform.real,transform.imag],
                                   np.r_[regions.real,regions.imag],rcond=None)[0]
    np.testing.assert_allclose(transform @ region_param, regions, atol=1e-12)
    ref = region_param @ weight[:,basis.ids]
    got = (basis.basis @ coefficients.reshape(3,-1).T).T
    scale = SCALE_X["debye"]
    result = {}
    ws,ww = weight[:,basis.ids]
    for j,name in enumerate(("epsilon_infty_minus_one","delta_eps","sigma_sm")):
        d = scale[j]*(got[j]-ref[j])
        dn = np.linalg.norm(scale[j]*ref[j])
        result[name] = {"rms":float(np.sqrt(np.mean(d*d))),
                        "relative_l2":float(np.linalg.norm(d)/dn) if dn>1e-10 else None,
                        "strong_rms":float(np.sqrt(np.average(d*d,weights=ws))),
                        "weak_rms":float(np.sqrt(np.average(d*d,weights=ww))),
                        "background_rms":float(np.sqrt(np.average(d*d,weights=1-ws-ww)))}
    return result


def lies_pareto(a, b, x, y):
    return not any((i >= a and j >= b and (i > a or j > b)) for i, j in zip(x, y, strict=True))


def collapse(now, base):
    iou, iou0 = now["strong_iou"], base["strong_iou"]
    rim, rim0 = now["rim_fraction"], base["rim_fraction"]
    shift, shift0 = now["centroid_max_mm"], base["centroid_max_mm"]
    return {
        "new_false_rim": rim >= .25 and rim-rim0 >= .15,
        "new_shift": shift is not None and shift0 is not None and shift >= 20 and shift-shift0 >= 10,
        "new_iou_collapse": iou <= .55 and iou0-iou >= .20,
        "new_dropout": now["components_dropped"] > base["components_dropped"],
    }


def band_drop(delta):
    return float(material(FREQ[0], .15, delta)[0].real-material(FREQ[-1], .15, delta)[0].real)


def crossing(rows, key):
    values = np.array([any(row[key][rule] for rule in ("new_false_rim", "new_shift", "new_iou_collapse"))
                       for row in rows])
    indices = np.flatnonzero(values[1:])+1
    def bracket(i):
        return [rows[i-1]["band_drop"], rows[i]["band_drop"]]
    persistent = [int(i) for i in indices if i < len(values)-1 and values[i:].all()]
    return {"crossing_brackets": [bracket(i) for i in indices if not values[i-1]],
            "first_persistent_bracket": bracket(persistent[0]) if persistent else None,
            "first_point_and_next": [[rows[i]["band_drop"], bool(values[i+1]) if i+1<len(values) else None]
                                     for i in indices]}


def refined(items):
    groups = []
    for item in items:
        if not item["success"]:
            continue
        existing = next((group for group in groups if np.linalg.norm(np.subtract(group["x"], item["x"])) < .012),
                        None)
        if existing:
            existing["seed_share"] += item["discrete_share"]
        else:
            groups.append({"x": item["x"], "near_truth": item["near_truth"],
                           "objective": item["objective"], "seed_share": item["discrete_share"]})
    return {"confirmed_clusters": groups, "successful_refinements": sum(x["success"] for x in items),
            "far_distinct": sum(not p["near_truth"] for p in groups),
            "refined_true_seed_share": sum(p["seed_share"] for p in groups if p["near_truth"])}


def phase_result(out, name):
    path = out / "basins"
    collected = []
    for sigma in SIGMA_LEVELS:
        item = load(path / f"{name}_{physical_loss_key(sigma)}.json")
        probe = item["probes"]["freq"][-1]
        eps = 1+material(FREQ[-1],sigma)[0]
        attenuation = float(2*np.pi*FREQ[-1]*1e9/C0*np.sqrt(eps).imag)
        row = {"sigma": float(sigma), "high_true_share": item["high"]["true_share"],
               "band_true_share": item["band"]["true_share"], "high_false": item["high"]["far_minima"],
               "band_false": item["band"]["far_minima"], "weak_real_rms_over_noise": probe["weak_real_rms_over_noise"],
               "weak_full_rms_over_noise": probe["weak_full_rms_over_noise"],
               "weak_conditional_rms_over_noise": probe["weak_conditional_rms_over_noise"],
               "weak_white_norm": probe["weak_white_norm"], "weak_field": probe["weak_local_field"],
               "max_internal_gain": item["max_internal_gain_f"][-1], "field_gain_at_truth": item["truth_internal_gain_f"][-1],
               "band_conditional_rms_over_noise": item["probes"]["band_conditional_rms_over_noise"],
               "band_white_norm": item["probes"]["band_white_norm"],
               "strong_attenuation_np_m": attenuation,
               "strong_plane_wave_efold_mm": 1000/attenuation if attenuation>0 else None}
        for scope in ("high", "band"):
            if "verified_minima" in item[scope]:
                row[f"{scope}_continuous"] = refined(item[scope]["verified_minima"])
        collected.append(row)
    first = collected[0]
    for row in collected:
        row["retained_weak_3g"] = row["weak_conditional_rms_over_noise"]/first["weak_conditional_rms_over_noise"]
        row["retained_weak_band"] = row["band_conditional_rms_over_noise"]/first["band_conditional_rms_over_noise"]
        for band in ("high", "band"):
            flag = "retained_weak_3g" if band == "high" else "retained_weak_band"
            visible = "weak_conditional_rms_over_noise" if band == "high" else "band_conditional_rms_over_noise"
            row[f"{band}_qualified"] = (row[f"{band}_true_share"] >= first[f"{band}_true_share"] + .15
                                        and row[flag] >= .5 and row[visible] >= 1)
            row[f"{band}_tradeoff"] = row[f"{band}_true_share"]*min(1., row[flag])
            row[f"{band}_pareto"] = lies_pareto(row[f"{band}_true_share"], row[flag],
                                               [s[f"{band}_true_share"] for s in collected],
                                               [s[visible]/first[visible] for s in collected])
    return {"curve": collected, **{
        band: {"qualifying_sigma": [s["sigma"] for s in collected if s[f"{band}_qualified"]],
               "best_tradeoff_sigma": max(collected, key=lambda s: s[f"{band}_tradeoff"])["sigma"],
               "worst_tradeoff_sigma": min(collected, key=lambda s: s[f"{band}_tradeoff"])["sigma"]}
        for band in ("high", "band")
    }}


def virtual_result(out, name):
    found = {}
    for key in ("B_mid", "B_high"):
        path = out / "basins" / f"{name}_virtual_{key}.json"
        if key == "B_high" and name not in ("closed_shell", "open_cavity"):
            continue
        item = load(path)
        true = load(out / "basins" / f"{name}_{key}.json")
        with np.load(path.with_suffix(".npz")) as arrays:
            dvirtual = arrays["virtual_clean"]
        with np.load(out / "observations" / f"{observation_id(name, key)}.npz") as arrays:
            physical = arrays["clean"][:, TRAIN_R][:, :, TRAIN_S]
        shape_mismatch = []
        for a, b in zip(dvirtual, physical, strict=True):
            g = np.vdot(a,b)/np.vdot(a,a)
            shape_mismatch.append(float(np.linalg.norm(g*a-b)/np.linalg.norm(b)))
        h = item["homotopy"]["restarts"]
        equal = load(out/"basins"/f"{name}_direct_work_{key}.json")
        paired_equal = list(zip(h,equal["restarts"],strict=True))
        assert all(a["seed"] == b["seed"] for a,b in paired_equal)
        wins_equal = sum(a["virtual_to_original"]["near_truth"] and not b["near_truth"] for a,b in paired_equal)
        loss_equal = sum(not a["virtual_to_original"]["near_truth"] and b["near_truth"] for a,b in paired_equal)
        near_arms = ("original", "virtual_to_original")
        residuals = {k: float(np.median([x[k]["physical_objective"] for x in h])) for k in near_arms}
        calls = {k: sum(sum(s["calls"] for s in x[k]["trace"]) for x in h) for k in near_arms}
        found[key] = {"matched_sigma": item["matched_physical_sigma_sm"], "alphas": item["alpha_np_m"],
                      "ten_cm_field_factor": item["background_oneway_10cm"],
                      "port_mismatch_over_noise": item["port_mismatch_rms_over_noise_by_f"],
                      "after_scalar_complex_calibration_rel_mismatch": shape_mismatch,
                      "true_loss_high_share": true["high"]["true_share"],
                      "virtual_high_share": item["high"]["true_share"],
                      "true_loss_high_weak": true["probes"]["freq"][-1]["weak_real_rms_over_noise"],
                      "virtual_high_weak": item["probes"]["freq"][-1]["weak_real_rms_over_noise"],
                      "homotopy_counts": item["homotopy"]["counts"], "homotopy_actual_total_calls": calls,
                      "equal_actual_work_original": {k:equal[k] for k in ("counts","actual_calls","caps")},
                      "paired_gain_vs_equal_work": wins_equal, "paired_loss_vs_equal_work": loss_equal,
                      "homotopy_physical_median_sse": residuals,
                      "paired_gain": sum(x["virtual_to_original"]["near_truth"] and not x["original"]["near_truth"] for x in h),
                      "paired_loss": sum(x["original"]["near_truth"] and not x["virtual_to_original"]["near_truth"] for x in h)}
    return found


def run(out):
    wave = make_waves(frequencies=[FREQ[-1]])[0]
    basis = ImageBasis(wave)
    rows, cases = [], {}
    for name in NAMES:
        selected = {}
        for key in ("A", *B_LEVELS, C):
            selected[key] = {arm: measures(out,name,key,"primary",arm,wave,basis)
                             for arm in ("ind", "hop", "joint_debye")}
        for key in (C, delta_key(6.), ENDPOINT_FLAT):
            variants = {C: ("ind","hop","joint_debye"), delta_key(6.):("hop","joint_debye","joint_flat"),
                        ENDPOINT_FLAT:()}[key]
            if key != ENDPOINT_FLAT:
                selected[f"{key}_h50"] = {arm: measures(out,name,key,"h50",arm,wave,basis) for arm in variants}
            else:
                selected[key] = {"hop": measures(out,name,key,"primary","hop",wave,basis)}
        for delta in DELTA_LEVELS:
            key = delta_key(delta)
            selected.setdefault(key,{})
            arms = ["hop"] if delta not in (0.,2.4,6.) else ["hop","joint_flat","joint_debye"]
            for arm in arms:
                if arm not in selected[key]:
                    selected[key][arm] = measures(out,name,key,"primary",arm,wave,basis)
        base = selected["B_mid"]["hop"]
        drows = []
        for delta in DELTA_LEVELS:
            key = delta_key(delta)
            score = selected[key]["hop"]
            flags = collapse(score["material"], base["material"])
            fixed_flags = collapse(score["fixed_peak"], base["fixed_peak"])
            drows.append({"delta": float(delta), "band_drop": band_drop(delta), "case": key,
                          **score, "relative_flags": flags, "fixed_flags": fixed_flags})
            rows.append({"name":name,"delta":float(delta),"drop":band_drop(delta),
                         **score["material"], "fixed_rim":score["fixed_peak"]["rim_fraction"], "fixed_iou":score["fixed_peak"]["strong_iou"],
                         "held_source":score["ports"]["held_source_clean"], "held_receiver":score["ports"]["held_receiver_clean"],
                         "prefix_held_source":score["prefix_ports"]["held_source_clean"],
                         **flags, **{f"fixed_{k}":v for k,v in fixed_flags.items()}})
        cases[name] = {"images": selected, "D": drows, "D_boundary": crossing(drows,"relative_flags"),
                       "D_fixed_boundary":crossing(drows,"fixed_flags"), "loss":phase_result(out,name),
                       "virtual":virtual_result(out,name)}
    output = {"by_specimen":cases,
              "scope":"Four independent synthetic geometries; all frequencies, grids and physics manipulations paired within specimen.",
              "window_rule":"A >=0.15 absolute gain in grid-descent truth basin, >=0.50 baseline conditional weak sensitivity, and >=1 complex per-channel RMS/noise. Tradeoff index = basin share × min(1, relative conditional sensitivity)."}
    write_json(out / "summary.json",output)
    with (out / "dispersion_thresholds.csv").open("w", newline="",encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(cases)} specimens, {len(rows)} paired hopping thresholds summarized", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
