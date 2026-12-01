"""Freeze the dose and run contract after the independent development matrix."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from part1_io import HERE, read_json, write_json
from run_part1 import ARMS, FACTORIAL, paths
from cpu_reference import score_material


def main():
    dev = HERE/"development"
    run = read_json(dev/"RUN_RECEIPT.json")
    expected = {r["id"]:r for r in read_json(HERE/"ROSTER.json")["observations"]
                if r["group"]=="development"}
    if run["status"]!="SEALED" or set(run["ids"])!=set(expected) or tuple(run["arms"])!=FACTORIAL:
        raise ValueError("Development experiment did not finish the full independent matrix")
    rows = []
    for key, obs in expected.items():
        with np.load(HERE/"sealed/development"/(obs["object_id"]+".npz"), allow_pickle=False) as raw:
            truth = raw["material_coarse"].ravel()
        for arm in FACTORIAL:
            p, q = paths(dev, key, arm)
            metadata = read_json(q)
            if metadata["updates"]!=900 or metadata["status"]!="SEALED":
                raise ValueError(q)
            values = metadata["dose"]
            with np.load(p, allow_pickle=False) as z:
                scores = score_material(z["material"].reshape(-1), truth)
            rows.append(dict(
                observation_id=key, method=arm, full_L2=scores["rel_l2"],
                internal_L2=scores["int_l2"], background_L2=scores["bg_l2"], IoU=scores["iou"],
                alpha0_L=None if values is None else values["alpha0_L"],
                rho=None if values is None else values["rho"],
                window_width_lambda=None if values is None else values["wavelengths"],
                physical_objective=metadata["phi"], training_field_relative_L2=metadata["train_res"],
                best_step=metadata["best_step"], wall_s=metadata["online_wall_s"],
                qualified_audits=sum(a["qualified"] for a in metadata["audits"]),
                allocated_audits=len(metadata["audits"])))
    doses = {r["observation_id"]:r for r in rows if r["method"]=="vl_hard_cie"}
    low = [r["alpha0_L"] for r in doses.values() if r["window_width_lambda"]<1.1]
    medium = [r["alpha0_L"] for r in doses.values() if 2<=r["window_width_lambda"]<=4.001]
    if len(low)!=2 or max(low)>=.05 or len(medium)!=4 or min(medium)<.25:
        raise ValueError(f"Development did not validate the intended dose span: {low}, {medium}")
    with (dev/"DEVELOPMENT_RESULTS.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    freeze = HERE/"FROZEN_CONTRACT.json"
    if freeze.exists():
        raise FileExistsError(f"Refusing to overwrite the recorded freeze: {freeze}")
    bench = read_json(dev/"audit_bench/ORIGINAL_AUDIT_PATH.json")
    schedule = dict(run["schedule"], dense_original_audit=bench["prefer_original_dense_auditor"])
    write_json(freeze, dict(
        state="FROZEN_AFTER_DEVELOPMENT", frozen_utc=datetime.now(timezone.utc).isoformat(),
        hypothesis="A finite complex-wavenumber internal-kernel perturbation may change the set "
                   "of lossless original-objective candidates attainable by the same FFT-TSOM engine.",
        arm_order=ARMS, schedule=schedule, audit_path_dev_benchmark=bench,
        development_ids=list(expected), development_qualified_audits=sum(r["qualified_audits"] for r in rows),
        development_total_audits=sum(r["allocated_audits"] for r in rows),
        development_optical_depth_low=low, development_optical_depth_mid=medium,
        dose=dict(law="electrical_window_capped_reillumination_v1", ridge_trace_fraction=.0025,
                  lower_window_center_wavelengths=1.75, lower_window_power=8,
                  upper_window_center_wavelengths=4.75, upper_window_power=10,
                  anneal=[1,.25,0]),
        new_cohort=dict(wavelengths=[2.,2.7,3.5,4.], independent_per_band=5, fine_to_inverse=[[128,32],[160,48]],
                        conditions=["full10","full20","half10"]),
        archived_same_grid_replay=dict(raw_noise_and_aperture="same entries as frozen archive",
                                      inverse_side=16, forward_side=24, number_of_observations=56,
                                      reference_grid=24),
        noninferiority_absolute=.02, physical_CI_resamples=20000, physical_CI_seed=261201563,
        WLT_absolute_tie=1e-8, high_quality=dict(full_L2_max=.5, IoU_min=.7),
        runaway_full_L2_threshold=1.5, production_group_counts=dict(
            primary=60, austria=6, history=120, fresnel=22)))
    print(f"Frozen from {len(rows)} development runs, low doses {low}, medium doses {medium}")


if __name__=="__main__":
    main()
