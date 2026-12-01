"""Score all material and unseen-port predictions after the complete batch is sealed."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
import csv
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from part1_io import HERE, read_json, save_npz, write_json
from campaign_inputs import load_case, load_truth
from cpu_reference import score_material

FACTORIAL = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie")


def prediction_file(run, key, arm):
    return run/"predictions"/f"{key}__{arm}.npz"


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compact(row):
    return {k: None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v
            for k,v in row.items()}


@lru_cache(maxsize=8)
def pixel_overlap(source_side, target_side):
    a = np.linspace(0.,1.,source_side+1)
    b = np.linspace(0.,1.,target_side+1)
    lo = np.maximum(b[:-1,None],a[None,:-1])
    hi = np.minimum(b[1:,None],a[None,1:])
    return np.maximum(hi-lo,0.)*target_side


def as_reference_grid(material, reference_side):
    source_side = int(round(np.sqrt(material.size)))
    if source_side==reference_side:
        return material.reshape(-1)
    matrix = pixel_overlap(source_side, reference_side)
    return (matrix@material.reshape(source_side,source_side)@matrix.T).ravel()


def choose(receipt, limit=None):
    choices = [r for r in receipt["audits"] if r["qualified"] and r["within_wall_budget"]
               and (limit is None or r["online_wall_s"] <= limit)]
    return min(choices, key=lambda r: r["phi"]) if choices else None


def known_truth(key, sealed):
    material_cache = sealed/"archive_truth.npz"
    if material_cache.is_file():
        with np.load(material_cache,allow_pickle=False) as values:
            return values[key]
    return load_truth(key)


def common_contract(rows):
    for arm in FACTORIAL:
        r = rows[arm]
        assert r["updates"]==900 and len(r["audits"])==19
        assert [a["step"] for a in r["audits"]] == list(range(0,901,50))
        assert [s["alpha"] for s in r["stages"]] == r["planned_alpha"]
        assert r["planned_alpha"][-1]==0.
        for k in ("planned_mf","planned_beta_current","planned_beta_material"):
            assert r[k] == rows[FACTORIAL[0]][k], (arm,k)
    assert rows["vl_hard_cie"]["dose"]["alpha0_L"]==rows["vl_soft_cie"]["dose"]["alpha0_L"]
    for r in rows.values():
        shared_prior = r.get("prior",{})
        classical_prior = (shared_prior.get("smooth")==1e-4 and shared_prior.get("tv")==1e-4)
        assert r.get("prior_in_original_frequency_selection",classical_prior)
        assert r.get("prior_in_material_updates",classical_prior)


def score_one(obs, run, inputs, sealed, output, arms):
    from heldout import score_generated, score_measured

    begin,cpu=perf_counter(),process_time()
    key = obs["id"]
    record = output/"per_observation"/f"{key}.json"
    if record.is_file():
        return read_json(record)
    cfg = obs["block"]
    case = load_case(key, bundle=inputs/obs["bundle"])
    rec = {arm: read_json(prediction_file(run,key,arm).with_suffix(".json")) for arm in arms}
    common_contract(rec)
    limit4 = min(rec[a]["online_wall_s"] for a in FACTORIAL)
    limit8 = min(r["online_wall_s"] for r in rec.values())
    generated = cfg in ("primary","development")
    is_legacy = cfg in ("r13","r14")
    ground = None
    generate_json = None
    ground_path = None
    if generated:
        ground_path = sealed/cfg/(obs["object_id"]+".npz")
        with np.load(ground_path,allow_pickle=False) as g:
            ground = g["material_coarse"].ravel()
        generate_json = read_json(ground_path.with_suffix(".json"))
    elif not obs["measured"]:
        ground = np.asarray(known_truth(key,sealed)).ravel()
    noise = next((case.metadata[k] for k in ("noise_relative","noise_rms")
                  if k in case.metadata),None)
    aperture = case.metadata.get("aperture",case.metadata.get("array"))
    if aperture is None:
        aperture = case.metadata.get("layout")
    ref_side = int(round(np.sqrt(len(ground)))) if ground is not None else None
    kwargs = dict(observation_id=key, object_id=obs["object_id"], group=obs["group"],
        block=cfg, measured=obs["measured"], wavelengths=float(case.k0*case.roi_L/(2*np.pi)),
        k0L=float(case.k0*case.roi_L), frequency_Hz=case.metadata.get("frequency_Hz",
        case.metadata.get("frequency")), inverse_side=case.shape[0], scoring_side=ref_side,
        forward_side=next((case.metadata[k] for k in ("fine_side","fine","forward_side")
                          if k in case.metadata),None),
        relative_noise=noise, aperture=aperture, view=key.split("__",1)[-1],
        snr_dB=None if noise is None else float(-20*np.log10(noise)),
        actual_peak_chi=None if ground is None else float(ground.max()),
        fine_peak_chi=None if generate_json is None else generate_json["actual_peak_fine"],
        diameter_wavelengths=None if generate_json is None else generate_json["fine_support_diameter_in_wavelengths"],
        shape_family=None if generate_json is None else generate_json["recipe"]["family"],
        train_channels=obs["channels"], common_wall4_s=limit4, common_wall8_s=limit8)
    rows = []
    for arm in arms:
        r = rec[arm]
        p = prediction_file(run,key,arm)
        picks = {
            "full": choose(r),
            "prefix_four": choose(r,limit4),
            "prefix_eight": choose(r,limit8),
            "terminal": r["audits"][-1],
        }
        with np.load(p,allow_pickle=False) as f:
            detail = f["candidate_chi"]
            selected = f["material"].reshape(-1)
            material_last = f["material_final"].reshape(-1)
        if (picks["full"] is None or picks["full"]["candidate_index"] != r["best_index"]
                or not np.array_equal(detail[r["best_index"]].reshape(-1),selected)):
            raise ValueError(f"Online seal does not equal replayed best: {key}/{arm}")
        held_cache = {}
        for mode,candidate in picks.items():
            if mode=="prefix_four" and arm not in FACTORIAL:
                continue
            base=dict(kwargs, method=arm, mode=mode, updates=r["updates"], best_step=None,
                alpha0_L=0. if r["dose"] is None else r["dose"]["alpha0_L"],
                load_rho=None if r["dose"] is None else r["dose"]["rho"],
                online_wall_s=r["online_wall_s"], core_wall_s=r["wall_s"],
                cpu_s=r["online_CPU_s"], gpu_event_interval_s=r["device_interval_s"],
                gpu_peak_bytes=r["gpu_peak_bytes"], LU=r["LU"], FFT_2D=r["FFT_2D"],
                audits=len(r["audits"]), qualified_audits=sum(a["qualified"] for a in r["audits"]),
                stop_reason=r["stop_reason"], first_delta_below_1e3=r["first_delta_below_1e3"],
                terminal_gate_qualified=r["audits"][-1]["qualified"])
            if candidate is None:
                rows.append(dict(base,status="NO_PAID_CANDIDATE"))
                continue
            c = candidate
            idx = c["candidate_index"]
            cutoff={"prefix_four":limit4,"prefix_eight":limit8}.get(mode,r["online_wall_s"])
            last_eligible=max(a["step"] for a in r["audits"] if a["qualified"]
                              and a["within_wall_budget"] and a["online_wall_s"]<=cutoff)
            m = material_last if mode=="terminal" else detail[idx].reshape(-1)
            accord = dict(base,status="SCORED", best_step=c["step"], candidate_index=idx,
                            selected_wall_s=c["online_wall_s"], physical_objective=c["phi"],
                            train_res=c["train_res"], qualified=c["qualified"],
                            last_paid_eligible_step=last_eligible,
                            eligible_post_anneal_audit=(last_eligible>600))
            if ground is not None:
                metrics = score_material(as_reference_grid(m,ref_side),ground,host=.1 if is_legacy else 0.)
                good = metrics["rel_l2"]<=.5 and metrics["iou"]>=.7
                accord.update(metrics, high_quality=good, runaway=metrics["rel_l2"]>1.5)
            if mode!="terminal" and (generated or obs["measured"]):
                if idx not in held_cache:
                    held, arrays = (score_measured(key,m) if obs["measured"]
                                    else score_generated(case,m,ground_path))
                    predname=f"{key}__{arm}__step_{c['step']:03}.npz"
                    save_npz(output/"heldout_predictions"/predname, **arrays)
                    held_cache[idx] = dict(held,held_prediction=predname)
                accord.update(held_cache[idx])
            rows.append(compact(accord))
    payload=dict(id=key, rows=rows, wall_s=perf_counter()-begin, cpu_s=process_time()-cpu)
    write_json(record,payload)
    return payload


def verify_seals(run, roster, *, require_state_witnesses=True):
    receipt = read_json(run/"RUN_RECEIPT.json")
    ids = [r["id"] for r in roster]
    arms = receipt["arms"]
    if (receipt["status"]!="SEALED" or set(ids)!=set(receipt["ids"])
            or len(arms)!=8 or len(set(arms))!=8):
        raise ValueError("The complete production matrix must seal before any test truth access")
    for case, arm in product(ids, arms):
        p = prediction_file(run,case,arm)
        meta = read_json(p.with_suffix(".json"))
        state_missing = require_state_witnesses and not (run/meta["state_file"]).is_file()
        if (not p.is_file() or meta["status"]!="SEALED" or meta["requested_device"]!="cuda"
                or state_missing):
            raise FileNotFoundError(f"Production matrix is incomplete: {p}")
    return arms


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=HERE/"production")
    p.add_argument("--roster",type=Path,default=HERE/"ROSTER.json")
    p.add_argument("--output",type=Path,default=HERE/"results")
    p.add_argument("--inputs",type=Path,default=HERE/"inputs")
    p.add_argument("--sealed",type=Path,default=HERE/"sealed")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    begin,cpu=perf_counter(),process_time()
    roster=[r for r in read_json(args.roster)["observations"] if r["group"]!="development"]
    methods=verify_seals(args.run,roster,require_state_witnesses=False)
    all_results={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(score_one,r,args.run,args.inputs,args.sealed,args.output,methods): r["id"]
                 for r in roster}
        for i, f in enumerate(as_completed(pending),1):
            result=f.result()
            all_results[result["id"]]=result
            if i%20==0 or i==len(roster):
                print(f"Scored {i}/{len(roster)} observations",flush=True)
    ordered=[all_results[r["id"]] for r in roster]
    rows=[r for obs in ordered for r in obs["rows"]]
    table(args.output/"SCORES.csv",rows)
    write_json(args.output/"SCORING_RECEIPT.json",dict(methods=methods, rows=len(rows),
        observations=len(roster), workers=args.workers,
        summed_worker_wall_s=sum(r["wall_s"] for r in ordered), summed_worker_CPU_s=sum(r["cpu_s"] for r in ordered),
        elapsed_wall_s=perf_counter()-begin, parent_CPU_s=process_time()-cpu))


if __name__=="__main__":
    main()
