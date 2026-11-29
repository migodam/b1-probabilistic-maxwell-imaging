"""Run the preregistered B0/B1/B2/B3 paired experiment using training only."""
from __future__ import annotations

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from model import Acquisition, DiskPhysics, MaterialReadout, start_material
from subspaces import FourierSpan, ThreeSpace, TimedReciprocity, grow_spans, relative, relative_defect

ROOT = Path(__file__).resolve().parent
ARMS = ("B0", "B1", "B2", "B3")


def load_contract():
    return json.loads((ROOT / "contract.json").read_text())


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def power(x):
    return float(np.vdot(x, x).real)


def invert(training, arm, initial, contract, timeout):
    started, started_cpu = perf_counter(), process_time()
    B, S, Y, mask = training.B, training.S, training.Y, training.mask
    SH = np.ascontiguousarray(S.conj().T)
    physics = DiskPhysics(training.shape, training.kdx, contract)
    three = ThreeSpace(S, B)
    rec = TimedReciprocity(three) if arm in ("B2", "B3") else None
    material = start_material(initial, training, contract)
    J = physics.current(material, B)
    seed_digest = hashlib.sha256(np.ascontiguousarray(material).view(np.uint8)).hexdigest()
    traces, materials, stages = [], [], []
    winner, best_j = None, None
    step = 0
    wd = (10.0 / B.shape[1]) / np.maximum(np.sum(np.abs(Y) ** 2, axis=0), 1e-300)
    ws = (10.0 / B.shape[1]) / np.maximum(np.sum(np.abs(B) ** 2, axis=0), 1e-300)
    fitter = MaterialReadout(physics.reg, contract, B.shape[0], physics.counts)
    bm = contract["beta_j"]
    span_seconds = 0.0
    audit_seconds = 0.0
    initialization_seconds = perf_counter() - started
    has_mask = not mask.all()

    def masked(matrix):
        return np.where(mask, matrix, 0) if has_mask else matrix

    def audit(mf, delta, is_locked):
        nonlocal winner, best_j, audit_seconds
        t = perf_counter()
        value, residual, solve_defect, physical_reciprocity = physics.physical_audit(material, training)
        current_skew = relative_defect(J, B)
        current_state = relative(J - material[:, None] * Q, J)
        completed = perf_counter()
        audit_seconds += completed - t
        if is_locked and current_skew > 5e-9:
            raise FloatingPointError(f"Reciprocity lost in locked stage mf={mf}: {current_skew:.3g}")
        traces.append({
            "step": step, "mf": mf, "physical_objective": value,
            "physical_training_relative_l2": residual, "physical_state_error": solve_defect,
            "physical_reciprocity": physical_reciprocity, "aux_reciprocity": current_skew,
            "aux_constitutive_relative_l2": current_state, "current_delta2": delta,
            "audited_at_wall_s": completed - started,
            "audited_at_cpu_s": process_time() - started_cpu,
        })
        materials.append(material.copy())
        if winner is None or value < traces[winner]["physical_objective"]:
            winner, best_j = len(traces) - 1, J.copy()

    Q = B + physics.apply(J)
    audit(0, None, False)
    status = "fixed_update_budget"
    previous = (None, None)
    for spec in contract["stages"]:
        stage_start = perf_counter()
        mf, beta, n_steps = spec["mf"], spec["beta_m"], spec["steps"]
        locked = arm == "B2" or (arm == "B3" and mf in (3, 5))
        t = perf_counter()
        tolerance = contract["basis_relative_tolerance"]
        if arm == "B0":
            extra = three.V if previous[0] is None else np.column_stack((three.V, previous[0].extra))
            span = FourierSpan(training.shape, mf, extra, tolerance)
            previous = (span, None)
        else:
            previous = grow_spans(training.shape, mf, three, tolerance, previous)
            span = previous[1]
        span_seconds += perf_counter() - t

        def project(x):
            nonlocal span_seconds
            t_span = perf_counter()
            y = span(x)
            span_seconds += perf_counter() - t_span
            return rec(y, mf) if locked else y

        previous_J = J
        J = project(J)
        stage_shift = relative(J - previous_J, previous_J)
        if mf == 10 and arm == "B3" and stage_shift > 5e-9:
            raise FloatingPointError(f"Current changed at B3 release: {stage_shift:.3g}")
        old_g = old_d = None
        Q = B + physics.apply(J)
        D = masked(S @ J - Y)
        delta2, completed_here = None, 0
        for _ in range(n_steps):
            if perf_counter() - started >= timeout:
                status = "wall_budget"
                break
            m = material[:, None]
            p = bm / (1.0 + bm * m)
            v = p ** 2 * (J - m * Q) * ws
            raw = SH @ (D * wd) + v - physics.apply(m * v, adjoint=True)
            g = project(raw)
            d = -g
            if old_g is not None:
                pr = max(0.0, float(np.vdot(g, g - old_g).real) / max(power(old_g), 1e-300))
                d = d + pr * old_d
            gtd = float(np.vdot(g, d).real)
            if gtd >= 0.0:
                d, gtd = -g, -power(g)
            dQ = physics.apply(d)
            dD = masked(S @ d)
            dR = p * (d - m * dQ)
            den = float(np.sum(wd * np.sum(np.abs(dD) ** 2, axis=0)) +
                        np.sum(ws * np.sum(np.abs(dR) ** 2, axis=0)))
            change = -gtd / max(den, 1e-300)
            delta2 = (change ** 2 * power(d)) / max(power(J), 1e-300) if np.any(J) else None
            J = J + change * d
            Q = Q + change * dQ
            D = D + change * dD
            material = fitter(J, Q, material, beta, ws)
            old_g, old_d = g, d
            completed_here += 1
            step += 1
            if completed_here % contract["checkpoint_every"] == 0 or completed_here == n_steps:
                # Re-anchor exact forward operations at common paid audits.
                Q = B + physics.apply(J)
                D = masked(S @ J - Y)
                audit(mf, delta2, locked)
        stages.append({
            "mf": mf, "steps": completed_here, "rank": span.rank,
            "M": int(span.mask.sum()), "locked": locked,
            "entry_transport_relative_l2": stage_shift,
            "wall_s": perf_counter() - stage_start,
        })
        if status == "wall_budget":
            break

    elapsed_wall = perf_counter() - started
    result = {
        "arm": arm, "initial": initial, "seed_digest": seed_digest,
        "source_count": B.shape[1], "receiver_rows": S.shape[0],
        "V_rank": three.V.shape[1], "U_rank": three.U.shape[1],
        "status": status, "steps": step, "winner": winner, "traces": traces, "stages": stages,
        "wall_s": elapsed_wall, "cpu_s": process_time() - started_cpu, "initialization_wall_s": initialization_seconds,
        "span_wall_s": span_seconds, "audit_wall_s": audit_seconds,
        "counts": dict(physics.counts), "reciprocity": None if rec is None else rec.receipt(),
    }
    return result, {
        "materials": np.array(materials), "material": materials[winner],
        "material_final": material, "current": best_j, "current_final": J,
    }


def choose_initials(domain, observation, subset, contract):
    if subset == "main":
        return ["zero"]
    if domain != "synthetic":
        return [] if subset == "basin" else ["zero"]
    ns = int(observation.rsplit("__s", 1)[-1])
    strong = not observation.startswith("austria") or observation.startswith("austria_eps7")
    geom = observation.rsplit("__", 2)[1]
    multi = ns in contract["basin_source_counts"] and geom in contract["basin_geometries"] and strong
    choices = contract["basin_initials"] if multi else ["zero"]
    return choices[1:] if subset == "basin" else choices


def run_pair(job):
    path, domain, initial, out, arms, contract, timeout = job
    case = path.stem
    training = Acquisition.training(path)
    out.mkdir(parents=True, exist_ok=True)
    rotate = int.from_bytes(hashlib.sha256(f"{case}/{initial}".encode()).digest()[:2], "big") % len(arms)
    order = arms[rotate:] + arms[:rotate]
    results = []
    for arm in order:
        basename = f"{case}__{initial}__{arm}"
        output = out / f"{basename}.npz"
        if output.exists():
            results.append((arm, "cached", 0.0))
            continue
        start, start_cpu = perf_counter(), process_time()
        try:
            result, arrays = invert(training, arm, initial, contract, timeout)
            result.update(case=case, domain=domain, arm_order=list(order))
            save_npz(output, **arrays, receipt=np.array(json.dumps(result, allow_nan=False)))
            results.append((arm, result["status"], result["wall_s"]))
        except Exception:
            save_json(out / f"{basename}.failure.json", {
                "case": case, "initial": initial, "arm": arm,
                "wall_s": perf_counter() - start, "cpu_s": process_time() - start_cpu,
                "traceback": traceback.format_exc(),
            })
            results.append((arm, "FAILED", perf_counter() - start))
    return domain, case, initial, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("synthetic", "measured", "all"), default="all")
    parser.add_argument("--subset", choices=("all", "main", "basin"), default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", default="", help="Substring in a frozen observation ID")
    parser.add_argument("--limit", type=int, help="Use only for independently labelled smoke tests")
    parser.add_argument("--steps", type=int, nargs=3, help="Separate sensitivity replay, three per-stage caps")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    if args.steps is not None and args.out == ROOT / "runs":
        parser.error("Separate replay budgets require a distinct --out")
    contract = load_contract()
    if args.steps is not None:
        for spec, steps in zip(contract["stages"], args.steps):
            spec["steps"] = steps
    domains = ("synthetic", "measured") if args.domain == "all" else (args.domain,)
    jobs = []
    for domain in domains:
        for path in sorted((ROOT / "data" / domain / "train").glob("*.npz")):
            if args.only not in path.stem:
                continue
            for initial in choose_initials(domain, path.stem, args.subset, contract):
                jobs.append((path, domain, initial, args.out / domain, tuple(args.arms),
                             contract, contract[f"{domain}_time_budget_seconds_per_arm"]))
    jobs = jobs[:args.limit]
    if not jobs:
        parser.error("No matching frozen training files")
    print(f"{len(jobs)} acquisition/initial pairs, {len(args.arms)} arms", flush=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_pair, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            domain, case, initial, results = future.result()
            summary = " ".join(f"{arm}:{status}:{s:.3f}s" for arm, status, s in results)
            print(f"{i}/{len(jobs)} {domain}/{case}/{initial} {summary}", flush=True)
    print(f"Batch wall {perf_counter() - start:.3f}s", flush=True)


if __name__ == "__main__":
    main()
