"""Seal online predictions, score separately, and evaluate the frozen physics gate."""
from __future__ import annotations

import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
import traceback

import numpy as np

from campaign_inputs import (
    AUSTRIA_IDS, FRESNEL_2001_IDS, FRESNEL_2005_BALANCED_IDS, FRESNEL_2005_IDS,
    HERE, INHERITED_IDS, PREPARED_NOISE_IDS, R13_IDS, R14_IDS, STAGE1_IDS,
    load_case, load_heldout, load_truth,
)
import cpu_reference as reference

PHYSICS_ARMS = ("soft_cie", "vl_03", "vl_10", "adaptive_open", "fixed_guard", "avl_cie")
ARCHIVE = HERE.parent / "hc_cie_vl_benchmark_20261129" / "all_results.csv"
TRAINING_ARMS = ("bp_unet", "soft_postunet", "avl_cie_net")
DIRECT_NETWORK_CONTROLS=TRAINING_ARMS[:2]


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def prediction_paths(directory, obs, arm, backend):
    key = f"{obs}__{arm}__{backend}"
    return directory / (key + ".json"), directory / (key + ".npz")


def _suite(args):
    if args.ids:
        return tuple(args.ids.split(","))
    if args.suite == "stage1":
        return STAGE1_IDS
    if args.suite == "balanced":
        return FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS
    if args.suite == "supplement":
        assigned = tuple(k for k in INHERITED_IDS if k not in STAGE1_IDS and "__noise" not in k)
        return assigned + PREPARED_NOISE_IDS + FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS
    if args.suite == "full":
        return STAGE1_IDS + _suite(argparse.Namespace(ids=None, suite="supplement"))
    if not args.generated:
        raise ValueError("Specify a sealed generated-case directory")
    return tuple(json.loads((args.generated / "manifest.json").read_text())["ids"])


def read_online(key, args):
    if args.generated and (args.generated / "online" / (key+".npz")).is_file():
        from synthetic_forward import load_generated
        return load_generated(args.generated, key)
    return load_case(key, bundle=args.bundle)


def solve(args):
    backend = args.backend
    if backend != "legacy_cpu":
        import torch
        from physics_avl_cie import Budget, run_timed
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        dtype = torch.complex64 if args.precision == "fp32" else torch.complex128
        device = "cuda" if backend.startswith("cuda") else "cpu"
        started = perf_counter()
        if device == "cuda":
            torch.cuda.init()
            torch.cuda.synchronize()
        startup = perf_counter() - started
    else:
        startup = 0.0
    arms = tuple(args.arms.split(","))
    observations = _suite(args)
    args.out.mkdir(parents=True, exist_ok=True)
    done, failed, reused = 0, 0, 0
    t0 = perf_counter()
    for index, key in enumerate(observations):
        # Rotate arm order by observation to reduce runtime-order bias.
        offset = index % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            receipt, prediction = prediction_paths(args.out, key, arm, backend)
            if receipt.is_file() and prediction.is_file():
                previous = json.loads(receipt.read_text(encoding="utf-8"))
                if (previous["per_stage"], previous["audit_stride"], previous["gamma"]) != (
                        args.steps, args.stride, args.gamma):
                    raise ValueError(f"Refusing to mix run contracts at {receipt}")
                if previous.get("precision",args.precision) != args.precision:
                    raise ValueError(f"Precision differs from sealed receipt at {receipt}")
                reused += 1
                continue
            started, cpu0 = perf_counter(), process_time()
            try:
                case = read_online(key, args)
                input_wall = perf_counter() - started
                if backend == "legacy_cpu":
                    result = reference.run_solver(case, arm, per_stage=args.steps, audit_stride=args.stride)
                elif arm in {"avl_repaired","avl_repaired_warm"}:
                    from repair_dr import run_unified_timed
                    result=run_unified_timed(case,arm,device=device,dtype=dtype,
                        budget=Budget(per_stage=args.steps,audit_stride=args.stride,gamma=args.gamma,
                                      use_graph=backend=="cuda_graph"))
                elif arm.startswith("repair_dr_"):
                    from repair_dr import run_dr_timed
                    result=run_dr_timed(case,arm,device=device,dtype=dtype,iterations=args.steps,
                                        stride=args.stride,gamma=args.gamma)
                elif arm in TRAINING_ARMS:
                    if args.weights is None:
                        raise ValueError("Sealed checkpoints are required for learned inference")
                    from cascade_unet import run_learned_timed
                    result = run_learned_timed(case, arm, args.weights, device=device, dtype=dtype,
                                               gamma=args.gamma)
                else:
                    result = run_timed(case, arm, device=device, dtype=dtype,
                                       budget=Budget(per_stage=args.steps, audit_stride=args.stride,
                                                     gamma=args.gamma, use_graph=backend == "cuda_graph"))
                elapsed = perf_counter() - started
                cpu_elapsed = process_time() - cpu0
                arrays = {k: result.pop(k) for k in tuple(result)
                          if isinstance(result[k], np.ndarray)}
                if "material" not in arrays or not np.isfinite(arrays["material"]).all():
                    raise ValueError("Missing or nonfinite sealed material")
                result["core_wall_s"] = result["wall_s"]
                result["core_CPU_s"] = result["CPU_s"]
                result.update(
                    arm=arm, backend=backend, obs_key=key, case_id=case.case_id,
                    side=case.shape[0], tx=case.ns, rx=case.nr, channels=int(case.mask.sum()),
                    suite=case.suite, cohort=case.cohort, k0L=case.k0*case.roi_L,
                    noise_override=case.metadata.get("noise_override"), gamma=args.gamma,
                    host=case.metadata.get("host",.1 if key.startswith(("r13_","r14_")) else 0.),
                    per_stage=args.steps, audit_stride=args.stride, measured=case.measured,
                    precision=args.precision if backend != "legacy_cpu" else "fp64",
                    actual_dtype=result.get("dtype","complex128"),
                    wall_s=elapsed, CPU_s=cpu_elapsed, input_wall_s=input_wall,
                    cuda_context_s_if_first=startup if done == 0 else 0.0,
                    dispatcher_workers=args.dispatch_workers,
                )
                optical=result.get("optical_routing")
                if optical is not None:
                    result.update(physics_branch=optical["branch"],routing_fallback=optical["fallback"],
                                  propagation_upper=optical["upper"])
                visibility=result.get("visibility")
                if visibility is not None:
                    result.update(visibility_score=visibility["score"],visibility_retained=visibility["retained"])
                tmp = prediction.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **arrays)
                tmp.replace(prediction)
                dump(receipt, result)
                done += 1
                print(f"{done+failed+reused}/{len(observations)*len(arms)} {key} {arm} "
                      f"{result['wall_s']:.3f}s phi={result['phi']:.7g} "
                      f"guard={result.get('guard_reason')}", flush=True)
            except Exception as error:
                failed += 1
                dump(args.out / "failures" / receipt.name, {
                    "obs_key": key, "arm": arm, "backend": backend, "error": str(error),
                    "traceback": traceback.format_exc(), "wall_s": perf_counter()-started,
                    "CPU_s": process_time()-cpu0,
                })
                print(f"FAILED {key} {arm}: {error}", file=sys.stderr, flush=True)
                if args.fail_fast:
                    raise
    suffix=f"_{args.dispatch_tag}" if args.dispatch_tag else ""
    dump(args.out / f"dispatch_{backend}{suffix}.json", dict(
         complete=done, failed=failed, reused=reused, wall_s=perf_counter()-t0,
         arms=arms, ids=observations, startup_s=startup,dispatcher_workers=args.dispatch_workers))
    return 1 if failed else 0


def score_measured(key, material, prediction_path=None):
    control = key in FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS
    manifest = {}
    prediction_arrays = {}
    for split in ("source", "receiver") if control else ("source",):
        case = load_heldout(key, split)
        counts = Counter()
        started = perf_counter()
        green=case.green(0.0,counts)
        solver = reference.PhysicalAudit(case, green, counts)
        state, _ = solver.state(material)
        rhs=material[:,None]*case.B
        r=state-material[:,None]*green.apply(state)-rhs
        denom=np.linalg.norm(rhs,axis=0)
        rel_state=float(np.max(np.linalg.norm(r,axis=0)/np.where(denom>0,denom,1.)))
        if not np.isfinite(rel_state) or rel_state > 5e-8:
            raise ValueError(f"Offline Maxwell solve for {key}/{split} has state residual {rel_state:g}")
        pred = reference.Ports(case, counts).apply(state)
        if prediction_path is not None:
            prediction_arrays.update({f"{split}_pred":pred,f"{split}_mask":case.mask,
                                      f"{split}_source_ids":case.source_ids,
                                      f"{split}_receiver_ids":case.receiver_ids})
        error = float(np.linalg.norm(pred-case.Y) / np.linalg.norm(case.Y))
        manifest[f"held_{split}_res"] = error
        manifest[f"held_{split}_channels"] = int(case.mask.sum())
        manifest[f"held_{split}_offline_wall_s"] = perf_counter()-started
        manifest[f"held_{split}_state_res"] = rel_state
        if key in FRESNEL_2005_IDS:
            # Historical source splits are retained for exact archive comparison.
            # Also remove any held edge whose reversed orientation was observed.
            train = load_case(key)
            nt = int(max(np.max(train.source_ids),np.max(case.source_ids)))+1
            def edges(port_case):
                tx = (np.asarray(port_case.source_ids)*360//nt)[None,:]
                rx = np.asarray(port_case.receiver_ids)[:,None]
                return np.minimum(tx,rx)*360+np.maximum(tx,rx)
            keep = case.mask & ~np.isin(edges(case),edges(train)[train.mask])
            manifest["held_source_reciprocal_res"] = float(
                np.linalg.norm((pred-case.Y)[keep])/np.linalg.norm(case.Y[keep]))
            manifest["held_source_reciprocal_channels"] = int(keep.sum())
            if prediction_path is not None:
                prediction_arrays["source_reciprocal_mask"] = keep
    if prediction_path is not None:
        prediction_path.parent.mkdir(parents=True,exist_ok=True)
        temp=prediction_path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,**prediction_arrays)
        temp.replace(prediction_path)
    return manifest


def score(args):
    arms = tuple(args.arms.split(","))
    obs = _suite(args)
    requested = [(key, arm, *prediction_paths(args.out, key, arm, args.backend)) for key in obs for arm in arms]
    absent = [p.name for _, _, p, m in requested if not p.is_file() or not m.is_file()]
    if absent:
        raise ValueError(f"Prediction cohort not sealed: {len(absent)} missing, first five {absent[:5]}")
    rows = []
    for key, arm, receipt, prediction in requested:
        row = json.loads(receipt.read_text(encoding="utf-8"))
        with np.load(prediction, allow_pickle=False) as arrays:
            material = np.array(arrays["material"], dtype=np.float64).reshape(-1)
            terminal = np.array(arrays.get("material_final", material), dtype=np.float64).reshape(-1)
            raw = arrays.get("material_raw")
            short = arrays.get("material_physics_only")
            first_network=arrays.get("material_first_network")
            middle_physics=arrays.get("material_middle_physics")
            stage0_material = arrays.get("material_stage0")
        guarded_control=None
        if arm in DIRECT_NETWORK_CONTROLS:
            if raw is None:
                raise ValueError(f"Direct network control is missing its raw material at {prediction}")
            guarded_control=material
            material=np.asarray(raw,dtype=np.float64).reshape(-1)
            fit=row["raw_nn_fit"]
            row.update(score_selection="raw_network",guarded_phi=row["phi"],
                       guarded_train_res=row["train_res"],phi=fit.get("phi"),
                       train_res=fit.get("train_res"),raw_training_audit_qualified=fit["qualified"])
        if row["measured"]:
            proof=args.out.parent/"heldout_predictions"/f"{prediction.stem}.npz"
            primary=score_measured(key, material, proof)
            row.update(primary)
            audit_cache=[(material,primary)]
            def same_case_audit(state):
                for visited,fields in audit_cache:
                    if np.array_equal(visited,state):
                        return fields
                fields=score_measured(key,state)
                audit_cache.append((state,fields))
                return fields
            if raw is not None:
                audit=same_case_audit(raw)
                row.update({f"raw_{k}":v for k,v in audit.items() if k.endswith("_res")})
            if short is not None:
                for label,state in (("candidate",terminal),("short",short)):
                    audit=same_case_audit(state)
                    row.update({f"{label}_{k}":v for k,v in audit.items() if k.endswith("_res")})
            if guarded_control is not None:
                audit=same_case_audit(guarded_control)
                row.update({f"guarded_{k}":v for k,v in audit.items() if k.endswith("_res")})
            if first_network is not None:
                for label,state in (("first_network",first_network),("middle_physics",middle_physics)):
                    audit=same_case_audit(state)
                    row.update({f"{label}_{k}":v for k,v in audit.items() if k.endswith("_res")})
        else:
            if args.generated and (args.generated / "truth" / (key+".npz")).is_file():
                with np.load(args.generated / "truth" / (key+".npz"), allow_pickle=False) as tr:
                    truth = tr["material"]
            else:
                truth = load_truth(key)
            host = row.get("host",.1 if key.startswith(("r13_", "r14_")) else 0.0)
            row.update(reference.score_material(material, truth, host))
            row.update({f"terminal_{k}": v for k,v in reference.score_material(terminal, truth, host).items()})
            if stage0_material is not None:
                row.update({f"stage0_{k}": v for k,v in reference.score_material(stage0_material,truth,host).items()})
            if raw is not None:
                row.update({f"raw_{k}": v for k,v in reference.score_material(raw, truth, host).items()})
            if short is not None:
                row.update({f"short_{k}":v for k,v in reference.score_material(short,truth,host).items()})
            if guarded_control is not None:
                row.update({f"guarded_{k}":v for k,v in reference.score_material(guarded_control,truth,host).items()})
            if first_network is not None:
                for label,state in (("first_network",first_network),("middle_physics",middle_physics)):
                    row.update({f"{label}_{k}":v for k,v in reference.score_material(state,truth,host).items()})
        audits=row.get("audits",[])
        if audits:
            row["qualified_audits"] = sum(bool(a.get("qualified")) for a in audits)
            row["failed_audits"] = len(audits)-row["qualified_audits"]
            row["terminal_audit_qualified"] = bool(audits[-1].get("qualified"))
            row["last_qualified_step"] = max(a["step"] for a in audits if a.get("qualified"))
        rows.append(row)
        print(f"SCORED {key} {arm}", flush=True)
    write_csv(args.csv, rows)
    return 0


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    scalar = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in rows]
    fields = tuple(dict.fromkeys(k for row in scalar for k in row))
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(scalar)
    tmp.replace(path)


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def gate(args):
    actual = _read_csv(args.csv)
    old = _read_csv(ARCHIVE)
    arch = {(r["obs_key"], r["arm"]):r for r in old}
    main = {(r["obs_key"], r["arm"]):r for r in actual}
    method = args.method
    if any((key, method) not in main for key in STAGE1_IDS):
        raise ValueError("All 84 gate predictions must be scored with the frozen method")
    thresholds = {k: float(arch[k, "soft_cie"]["rel_l2"]) for k in AUSTRIA_IDS}
    thresholds[AUSTRIA_IDS[0]], thresholds[AUSTRIA_IDS[1]] = .33, .30
    austria = []
    for key in AUSTRIA_IDS:
        val = float(main[key, method]["rel_l2"])
        strict = key in AUSTRIA_IDS[:2]
        austria.append(dict(
            obs_key=key, l2=val, threshold=thresholds[key],
            passed=val < thresholds[key] if strict else val <= thresholds[key],
            soft_l2=float(arch[key, "soft_cie"]["rel_l2"]),
        ))
    risk = {}
    for arm, table in [(method, main)] + [(a, arch) for a in ("soft_cie", "hard_cie", "vl_03", "vl_10", "d2_cont")]:
        rows = [table[key, arm] for key in R13_IDS + R14_IDS]
        high = [r["obs_key"] for r in rows if float(r["rel_l2"]) <= .5 and float(r["iou"]) >= .7]
        runaway = [r["obs_key"] for r in rows if float(r["rel_l2"]) > 1.5]
        risk[arm] = dict(hq=len(high), runaway=len(runaway), hq_ids=high, runaway_ids=runaway)
    risk_pass = risk[method]["runaway"] <= 3 and risk[method]["hq"] >= 17
    held = [float(main[k, method]["held_source_res"]) for k in FRESNEL_2005_IDS]
    held_reciprocal = [float(main[k, method]["held_source_reciprocal_res"]) for k in FRESNEL_2005_IDS]
    twin_max = float(arch[FRESNEL_2005_IDS[1], "hard_cie"]["heldout_res"])
    median = float(np.median(held))
    measured_pass = median <= .29 and held[1] <= twin_max
    empirical = all(r["passed"] for r in austria) and risk_pass and measured_pass
    dump(args.gate_json, dict(
        method=method, physics_gate_passed=empirical, austria=austria,
        r13_r14=risk, r13_r14_passed=risk_pass,
        fresnel_gate={"median_threshold": .29, "twin6_threshold": twin_max},
        fresnel={k:v for k,v in zip(FRESNEL_2005_IDS, held)}, fresnel_median=median,
        fresh_reciprocal_source={k:v for k,v in zip(FRESNEL_2005_IDS, held_reciprocal)},
        fresnel_reciprocal_median=float(np.median(held_reciprocal)),
        fresnel_twin6=held[1], fresnel_passed=measured_pass,
        authorizes_network_training=bool(empirical),
    ))
    print(f"Stage 1 physical gate {'PASS' if empirical else 'FAIL'}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("solve", "score", "gate"))
    parser.add_argument("--suite", choices=("stage1", "supplement", "balanced", "full", "generated"), default="stage1")
    parser.add_argument("--ids")
    parser.add_argument("--arms", default=",".join(PHYSICS_ARMS))
    parser.add_argument("--backend", choices=("cuda", "cuda_graph", "torch_cpu", "legacy_cpu"), default="cuda")
    parser.add_argument("--precision", default="fp32", choices=("fp32", "fp64"))
    parser.add_argument("--out", type=Path, default=HERE/"results/predictions")
    parser.add_argument("--csv", type=Path, default=HERE/"results/stage1.csv")
    parser.add_argument("--gate-json", type=Path, default=HERE/"results/stage1_gate.json")
    parser.add_argument("--method", default="avl_cie")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=10.)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dispatch-tag")
    parser.add_argument("--dispatch-workers",type=int,default=1)
    args = parser.parse_args()
    return {"solve": solve, "score": score, "gate": gate}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())
