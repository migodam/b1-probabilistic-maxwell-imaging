"""Recompute gate thresholds and the indistinguishable gauge using frozen arrays."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gate1 import OUT, record
from measurement import RECEIVER_SIGMAS, predict

def audit(out=OUT):
    ledger = json.loads((out/"ledger.json").read_text())
    scores = json.loads((out/"scores.json").read_text())["per_condition"]
    common = ledger["common_total_incident_J"]
    records = [row for groups in ledger["acquisitions"].values() for a in groups.values() for row in a]
    by_arm = {}
    for arm, arr in next(iter(ledger["acquisitions"].values())).items():
        by_arm[arm] = dict(states=len(arr), shots=sum(r["shots"] for r in arr),
                          dwell_s=sum(r["dwell_s"] for r in arr), incident_energy_J=sum(r["incident_J"] for r in arr))
    per_object = {}
    for level in ("calibrated_quiet","calibrated_stress"):
        t = [v for v in scores if v["noise_case"]==level]
        per_arm={}
        for arm in ("direct","virtual"):
            t1 = {}
            for r in t:
                v=r["arms"][arm]
                valid=v["error_over_target_signal"]<=.20 and v["standard_hold_noiseless"]["relative_complex_L2"]<=.002
                t1.setdefault(r["tag"][:-2],[]).append(bool(valid))
            per_arm[arm]=dict(n_passing=sum(all(a) for a in t1.values()),by_object={k:all(v) for k,v in t1.items()})
        per_object[level]=per_arm
    model_rows = [v for v in scores if v["noise_case"]=="ideal"]
    local_gap = max(v["exact_offdiag_repeat_ohm"] for v in model_rows)
    ideal_relative = max(v["arms"]["virtual"]["S_relative_error"] for v in model_rows)
    gates = {
        "legacy_open_probe_sqrtW": ledger["legacy_open_probe_max_abs_sqrtW"],
        "independent_joint_current_material_max_abs_sqrtW": max(a.get("independent_block_wave_max_abs",0) for a in records),
        "incident_radiation_ohmic_dielectric_load_balance_max_W": max(a["power_balance_max_W"] for a in records),
        "max_antenna_reciprocity_rel": max(a["antenna_reciprocity_rel"] for a in records),
        "max_load_reciprocity_abs": max(a["load_reciprocity_abs"] for a in records),
        "min_impedance_dissipation_ohm": min(a["min_impedance_real_eig_ohm"] for a in records),
        "max_load_singular_value": max(a["load_norm"] for a in records),
        "max_system_dimless_conditioning": max(a["loaded_system_cond"] for a in records),
        "max_material_equation_abs_residual": max(a["material_residual_abs"] for a in records),
        "max_wave_boundary_abs_residual_sqrtW": max(a["wave_boundary_residual_abs"] for a in records),
        "min_observed_radiation_power_W": min(min(a["radiated_W"]) for a in records),
        "max_source_feedback_cross_W": max(max(abs(np.asarray(a["source_feedback_overlap_W"]))) for a in records),
        "maximum_exact_offdiag_drift_ohm": local_gap,
        "maximum_ideal_S_relative_error": ideal_relative,
    }
    passed = (max(gates[k] for k in ("independent_joint_current_material_max_abs_sqrtW",
                  "incident_radiation_ohmic_dielectric_load_balance_max_W","max_antenna_reciprocity_rel")) < 1e-10
              and min(gates["min_impedance_dissipation_ohm"], gates["min_observed_radiation_power_W"]) >= 0
              and gates["max_load_singular_value"]<=1 and local_gap<1e-8 and ideal_relative<1e-8)
    gauge = []
    with (np.load(out/"public_protocol.npz") as p, np.load(out/"scoring_truth.npz") as truth,
          np.load(out/"fits.npz") as fit_data):
        train = p["calibrated"][p["train"]]
        held = p["calibrated"][p["held"]]
        mt,mh = p["active_train"],p["active_held"]
        def max_gap(s1,s2,gs,ms,a):
            return float(a*max(np.max(abs(predict(s1,g,active=m)-predict(s2,g,active=m)))
                         for g,m in zip(gs,ms)))
        for v in model_rows:
            tag=v["tag"]
            exact=truth[tag+"_s"]
            d=np.ones(len(exact)); d[np.setdiff1d(np.arange(len(d)),p["chains"])]=-1
            global_pair=d[:,None]*exact*d[None,:]
            d[:]=1; d[1]=-1
            single_pair=d[:,None]*exact*d[None,:]
            anchor_fit=fit_data[tag+"_ideal_virtual"]
            gauge.append(dict(tag=tag,
                independent_flip_abs_sqrtW=max_gap(exact,single_pair,train[:36],mt[:36],p["amp_virtual"]),
                outside_coupling_discriminates_single_flip_abs_sqrtW=max_gap(exact,single_pair,train[36:46],mt[36:46],p["amp_virtual"]),
                all_unanchored_states_global_flip_abs_sqrtW=max(
                    max_gap(exact,global_pair,train[:46],mt[:46],p["amp_virtual"]),
                    max_gap(exact,global_pair,held[:6],mh[:6],p["amp_held"])),
                anchor_hold_global_flip_abs_sqrtW=max_gap(exact,global_pair,held[6:],mh[6:],p["amp_held"]),
                correct_anchor_gauge_by_z=bool(np.linalg.norm(anchor_fit-exact)<np.linalg.norm(anchor_fit-global_pair))))
    gauge_pass = all(r["independent_flip_abs_sqrtW"]<1e-10 and
                     r["all_unanchored_states_global_flip_abs_sqrtW"]<1e-10 and
                     min(r["outside_coupling_discriminates_single_flip_abs_sqrtW"],
                         r["anchor_hold_global_flip_abs_sqrtW"])>5*RECEIVER_SIGMAS[1]
                     and r["correct_anchor_gauge_by_z"] for r in gauge)
    record(out/"gate_decision.json",dict(model_pass=bool(passed),quiet_engineering_pass=(
        per_object["calibrated_quiet"]["virtual"]["n_passing"]>=5),
        gauge_pass=bool(gauge_pass), comparisons=per_object, audits=gates,
        acquisition_by_arm=by_arm, gauge=gauge, common_energy_J=common))


if __name__=="__main__":
    with threadpool_limits(1):
        audit()
