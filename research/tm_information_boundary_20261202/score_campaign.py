"""Offline material gates, true port prediction and convergence/information phase labels."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from baseline_methods import ARMS
from experiment_io import (
    APERTURES, ARTIFACT, HERE, NOISES, SIZES, SPECIMENS,
    angular_indices, load_observation, material_metrics, obs_id, prefix, relative,
    save_record, score_endpoint, truth_from_id, write_csv,
)


@lru_cache(maxsize=4)
def reference(artifact, case, side, full_id):
    obs = load_observation(artifact, full_id)
    truth = truth_from_id(full_id, side)
    master = obs.op(side)
    coarse = master.state(truth.m, need_rx=False).data
    with np.load(artifact / "truth" / f"{case}.npz") as a:
        tx, rx, fine = a["tx_angles"], a["rx_angles"], a["Y_clean"]
    with np.load(artifact / "heldout" / f"{case}.npz") as held:
        data, htx, hrx = held["Y"], held["tx_held_angles"], held["rx_held_angles"]
    assert coarse.shape == fine.shape
    return truth, coarse, fine, tx, rx, data, htx, hrx


def checks(obs, master_tx, master_rx, htx, hrx, held_y, side, m, op_holder):
    ix, iy = angular_indices(master_tx, obs.tx), angular_indices(master_rx, obs.rx)
    nt, nr = len(obs.tx), len(obs.rx)
    jx = len(master_tx) + np.arange(len(htx))
    jy = len(master_rx) + np.arange(len(hrx))
    if op_holder[0] is None:
        op_holder[0] = obs.op(side, tx=np.r_[obs.tx,htx], rx=np.r_[obs.rx,hrx])
    predicted = op_holder[0].state(m, need_rx=False).data
    fit = held_y[np.ix_(np.r_[ix,jx], np.r_[iy,jy])]
    ptx = np.abs(htx) < (np.pi * float(obs.id.split("__a")[1].split("__")[0]) / 360)
    prx = np.abs(hrx) < (np.pi * float(obs.id.split("__a")[1].split("__")[0]) / 360)
    metrics = {}
    for name, select in {
        "source": (slice(nt,None),slice(0,nr)),
        "receiver": (slice(0,nt),slice(nr,None)),
        "dual": (slice(nt,None),slice(nr,None)),
        "source_visible": (nt+np.where(ptx)[0],slice(0,nr)),
        "receiver_visible": (slice(0,nt),nr+np.where(prx)[0]),
        "dual_visible": np.ix_(nt+np.where(ptx)[0],nr+np.where(prx)[0]),
    }.items():
        truth = fit[select]
        metrics[f"held_{name}"] = relative(predicted[select]-truth, truth)
    return metrics


def stage_record(out, identifier, label):
    arm = out / identifier / label
    data, receipt = arm.with_suffix(".npz"), arm.with_suffix(".json")
    if data.is_file() and receipt.is_file():
        return data, json.loads(receipt.read_text())
    return None


def score_job(job):
    artifact, study, specimen, size, aperture, heldout, cache = job
    rows = []
    for noise in NOISES:
        identifier = obs_id(specimen, size, aperture, noise)
        if not (artifact / "online" / f"{identifier}.npz").is_file():
            continue
        obs = load_observation(artifact, identifier)
        paths_to_score = []
        for role in ("main","corrected"):
            for arm in ARMS:
                files = stage_record(study / "baseline_results" / role, identifier, arm)
                if files:
                    paths_to_score.append((role, arm, files))
        for arm in ("oracle","oracle_micro","oracle1","oracle2","blind_extended"):
            files = stage_record(study / "oracle_results", identifier, arm)
            if files:
                paths_to_score.append(("local_control", arm, files))
        model = {}
        for role, arm, (arrays, log) in paths_to_score:
            cached=None if cache is None else cache/identifier/f"{role}_{arm}.json"
            signature=[arrays.stat().st_mtime_ns,arrays.stat().st_size,
                       arrays.with_suffix(".json").stat().st_mtime_ns,heldout]
            if cached is not None and cached.is_file():
                stored=json.loads(cached.read_text())
                if stored["signature"]==signature:
                    rows.extend(stored["score"])
                    continue
            first_row=len(rows)
            side = int(log["side"])
            case = prefix(specimen,size)
            if side not in model:
                master_id = obs_id(specimen,size,360,1)
                t, coarse, fine, tx, rx, val, htx, hrx = reference(artifact,case,side,master_id)
                ids = np.ix_(angular_indices(tx,obs.tx), angular_indices(rx,obs.rx))
                model[side] = t, coarse[ids], fine[ids], tx, rx, val, htx, hrx, [None]
            truth, coarse, fine, tx, rx, val, htx, hrx, op_holder = model[side]
            floor = float(np.linalg.norm(coarse - fine))
            with np.load(arrays) as a:
                if "start_m" in a:
                    init = material_metrics(a["start_m"], truth)
                    delta0 = init["relative_l2"]
                else:
                    delta0 = None
                mats = {key: (a[key + "_m"], a[key + "_data"]) for key in ("raw", "selected")}
                if "raw_native_data" in a:
                    native_fit = relative(a["raw_native_data"]-obs.y,obs.y)
                    native_gap = relative(a["raw_native_data"]-a["raw_data"],obs.y)
                else:
                    native_fit, native_gap = None, None
            audit_cache = None
            for endpoint, (m, data) in mats.items():
                row = score_endpoint(m, data, truth, obs, fine, floor)
                row["truth_grid_floor_relative"] = relative(coarse-fine,fine)
                row["local_start_rel_l2"] = delta0
                row["fraction_error_recovered"] = 1-row["relative_l2"]/delta0 if delta0 else None
                if heldout:
                    if audit_cache is not None and np.array_equal(audit_cache[0], m):
                        row.update(audit_cache[1])
                    else:
                        pred = checks(obs,tx,rx,htx,hrx,val,side,m,op_holder)
                        audit_cache = m,pred
                        row.update(pred)
                rows.append(dict(obs_id=identifier, specimen=specimen, size=size, aperture=aperture,
                                 noise_pct=noise, role=role, arm=arm, endpoint=endpoint, side=side,
                                 cpu_s=log.get("elapsed_cpu",log.get("cpu_s")),
                                 wall_s=log.get("elapsed_wall",log.get("wall_s")),
                                 updates=log["updates"], stop=log["stop"],
                                 selected_step=log["selected_step"], native_fit=native_fit,
                                 native_vie_gap=native_gap, **row))
            if cached is not None:
                save_record(cached,dict(signature=signature,score=rows[first_row:]))
    return rows


def phase_rows(mats, info_file, out):
    info = {}
    if info_file.is_file():
        with info_file.open() as f:
            for row in csv.DictReader(f):
                info.setdefault(row["obs_id"],{})[row["region"]]=row
    designs = {}
    for row in mats:
        if row["endpoint"] == "selected":
            designs.setdefault(row["obs_id"], {})[(row["role"],row["arm"])] = row
    rows = []
    for s in SPECIMENS:
        for d in SIZES:
            for a in APERTURES:
                for n in NOISES:
                    identifier = obs_id(s,d,a,n)
                    run = designs.get(identifier,{})
                    raw = {arm: run["main",arm] for arm in ARMS if ("main",arm) in run}
                    scores = {arm: raw[arm]["pass_joint"] if arm in raw else None for arm in ARMS}
                    oracle = run.get(("local_control","oracle"))
                    micro = run.get(("local_control","oracle_micro"))
                    micro_recovers = (micro["pass_joint"] and micro["fraction_error_recovered"] >= .20) if micro else None
                    coherent = bool(oracle and oracle["pass_joint"] and oracle["fraction_error_recovered"] >= .20)
                    actual = bool(coherent or micro_recovers)
                    local = actual if oracle is not None else None
                    blind = scores["dbim"]
                    floor = oracle["truth_grid_floor_over_noise"] if oracle else None
                    result = "incomplete"
                    if local is not None and blind is not None:
                        if blind:
                            result = "blind_recovered"
                        elif local:
                            result = "initialization_gap" if floor <= 1 else "gap_with_grid_mismatch"
                        elif oracle["pass_joint"] or (micro and micro["pass_joint"]):
                            result = "local_gate_from_prior_only"
                        else:
                            result = "no_recovery_in_budget"
                    extended = run.get(("local_control","blind_extended"))
                    rinfo = info.get(identifier,{})
                    target_ranks = [int(rinfo[r]["visible_conditional"]) for r in ("weak","cavity") if r in rinfo]
                    rank_flags = {f"{r}_rank": int(rinfo[r]["visible_conditional"]) if r in rinfo else None
                                  for r in ("strong","weak","cavity")}
                    rows.append(dict(obs_id=identifier, specimen=s,size=d,aperture=a,noise_pct=n,
                                     paired_state=result, local_recovered=local, local_joint=oracle and oracle["pass_joint"],
                                     dbim_recovered=blind, model_floor_over_noise=floor,
                                     oracle_gain=oracle and oracle["fraction_error_recovered"],
                                     oracle_coherent_recovered=coherent if oracle else None,
                                     oracle_micro_recovered=micro_recovers, oracle_micro_joint=micro and micro["pass_joint"],
                                     oracle_micro_gain=micro and micro["fraction_error_recovered"],
                                     extended_blind_recovered=extended and extended["pass_joint"],
                                     visible_info_target_zero=(all(x==0 for x in target_ranks) if target_ranks else None),
                                     **rank_flags, baselines_finished=len(raw),
                                     baseline_pass_count=sum(bool(x) for x in scores.values()),
                                     all_baselines_failed=(len(raw)==len(ARMS) and not any(scores.values())),
                                     **{f"{arm}_pass": x for arm,x in scores.items()}))
    write_csv(out / "phase_map.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", type=Path, default=ARTIFACT)
    p.add_argument("--study", type=Path, default=HERE)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--no-heldout", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--cache", type=Path, help="Optional cache for incremental offline full-wave scoring.")
    o = p.parse_args()
    jobs = [(o.artifact, o.study, s,d,a,not o.no_heldout,o.cache)
            for s in SPECIMENS for d in SIZES for a in APERTURES]
    rows = []
    with ProcessPoolExecutor(max_workers=o.jobs) as pool:
        for data in pool.map(score_job, jobs):
            rows.extend(data)
            if data:
                print(data[0]["obs_id"],len(data),"scores",flush=True)
    write_csv(o.out / ("endpoint_scores_train.csv" if o.no_heldout else "endpoint_scores.csv"), rows)
    phase_rows(rows, o.out/"info/regional_tiles12.csv",o.out)
    print(f"{len(rows)} endpoint scores",flush=True)


if __name__ == "__main__":
    main()
