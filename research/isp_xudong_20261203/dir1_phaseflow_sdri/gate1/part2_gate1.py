"""Qualification, air-start search, and separate scoring for the frozen 2->6λ split."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from inputs import HERE, PART2, PART2_IDS, load_bands
from exact import Ports, norm2
from features import build_grid
from run_gate1 import ARMS, deny_scoring_reads, run_arm
from score_gate1 import Band, legacy


OUTPUT = HERE / "part2"
LIMIT = 55.
ARCHIVE_FIT_LIMIT = .25
ORDINARY_REPLAY = legacy.original_current
MAX_DENSE_REPLAY_SUPPORT = 6000


def part2_cases():
    return [dict(id=ident, group="multiring", cluster=ident, bands=["2", "6"],
                 wall_cap_s=75., source="tap") for ident in PART2_IDS]


def dump(path, ob):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(ob, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def score_training(ops, point):
    fits, defects = [], []
    for op in ops:
        j, _, _, defect = op.forward(point)
        fits.append(norm2(op.receive(j) - op.Y) / op.scale)
        defects.append(defect)
    return fits, defects


def witness(ops, truth, deadline):
    """Parent 90% support-restart condition on the two-band mean normalized SSE."""
    support = np.flatnonzero(truth)
    material = .90 * truth
    upper = ops[0].upper[support]
    initial_fits, final_fits, final_defects = None, None, None
    updates = 0
    reason = "step_cap"
    solves = dict(tangent_calls=0, forward_calls=0)
    for _ in range(4):
        if perf_counter() >= deadline:
            reason = "restart_budget"
            break
        knots = []
        for op in ops:
            current, total, effective, error = op.forward(material, tangent=True)
            solves["tangent_calls"] += 1
            residue = op.receive(current) - op.Y
            knots.append((op, residue, total[support], effective[:, support], error))
        fits = [norm2(item[1]) / item[0].scale for item in knots]
        errors = [item[-1] for item in knots]
        if initial_fits is None:
            initial_fits = final_fits = fits
            final_defects = errors
        base = float(np.mean(fits))
        if max(errors) > 1e-8 or perf_counter() >= deadline:
            reason = "uncertified_or_late_state"
            break
        scales = [(abs(rx)**2).T @ op.mask * abs(e)**2
                  for op, _, e, rx, _ in knots]
        damping = float(.02 * max(np.mean([w.sum() / len(support) / op.scale
                                          for w, op in zip(scales, ops, strict=True)]), 1e-20))

        def local(delta):
            value = damping * norm2(delta)
            gradient = 2 * damping * delta
            for op, residue, e, rx, _ in knots:
                r = residue + np.where(op.mask, rx @ (e * delta[:, None]), 0)
                value += norm2(r) / (len(ops) * op.scale)
                direction = rx.conj().T @ np.where(op.mask, r, 0)
                gradient += 2 * np.sum((direction.conj() * e).real, axis=1) / (len(ops) * op.scale)
            return float(value), gradient

        optimized = minimize(local, np.zeros(len(support)), jac=True, method="L-BFGS-B",
                             bounds=list(zip(-material[support], upper-material[support], strict=True)),
                             options=dict(maxiter=10, maxfun=28, gtol=1e-9))
        for level in (1., .5, .25):
            if perf_counter() >= deadline:
                break
            point = material.copy()
            point[support] = np.clip(material[support] + level * optimized.x, 0, upper)
            candidate_fits, defects = score_training(ops, point)
            solves["forward_calls"] += len(ops)
            if max(defects) <= 1e-8 and np.mean(candidate_fits) < base and perf_counter() <= deadline:
                material = point
                final_fits, final_defects = candidate_fits, defects
                updates += 1
                break
        else:
            reason = "nondecreasing"
            break
        if perf_counter() >= deadline:
            reason = "restart_budget"
            break
    l2 = float(np.linalg.norm(material - truth) / np.linalg.norm(truth))
    ratio = float(np.sqrt(np.mean(final_fits) / np.mean(initial_fits)))
    passed = (updates > 0 and max(final_defects) <= 1e-8 and l2 <= .25
              and (l2 <= .09 or (l2 <= .12 and ratio <= .8)))
    return material, dict(qualified=bool(passed), updates=updates, stop=reason, selected_l2=l2,
                          initial_fit_by_band=np.sqrt(initial_fits).tolist(),
                          selected_fit_by_band=np.sqrt(final_fits).tolist(),
                          selected_over_initial=ratio, selected_vie_error_by_band=final_defects, **solves)


def qualify(case):
    timing, cpu = perf_counter(), process_time()
    bands = list(load_bands(case))
    ops = [Ports(a) for a, *_ in bands]
    graph = build_grid(case, bands)
    archive = PART2 / "dataset_multiband" / "offline" / (case["id"] + ".npz")
    with np.load(archive, allow_pickle=False) as offline:
        truth = offline["material_96"].ravel()
    if not len(graph.edges.frequency):
        raise ValueError("The declared frequency pair has no legal matched source-receiver edges.")
    if not all(op.loss == 0 and op.shape == (96, 96) and np.all(truth <= op.upper) for op in ops):
        raise ValueError("The frozen 96² truth lies outside its shared lossless box.")
    t0 = perf_counter()
    material, result = witness(ops, truth, t0 + LIMIT)
    folder = OUTPUT / "upper_material"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"{case['id']}.npy", material)
    result.update(id=case["id"], bands=case["bands"], budget_s=LIMIT, online_budget_s=case["wall_cap_s"],
                  wall_s=perf_counter()-timing, cpu_s=process_time()-cpu,
                  angular_edges=len(graph.edges.angular), frequency_edges=len(graph.edges.frequency))
    dump(OUTPUT / f"{case['id']}_upper.json", result)
    print(case["id"], "upper", result, flush=True)


def archived_upper(case):
    """Re-audit archived Part 2 DBIM endpoints in the current two-band training fold."""
    started, cpu = perf_counter(), process_time()
    archive = PART2 / "dataset_multiband" / "offline" / (case["id"] + ".npz")
    with np.load(archive, allow_pickle=False) as offline:
        truth = offline["material_96"].ravel()
    target = truth > .5 * truth.max()
    ops = [Ports(a) for a, *_ in load_bands(case)]
    root = PART2 / "results" / "inverse_r07" / "6_96" / case["id"] / "96sq"
    rows = []
    for route in ("dense", "sparse"):
        branch = root / route / "dbim.npz"
        with np.load(branch, allow_pickle=False) as old:
            point = old["f6_material"].ravel()
        mask = point > .5 * truth.max()
        difference = point - truth
        row = dict(route=route, path=str(branch.relative_to(PART2)),
                   l2=float(np.linalg.norm(difference) / np.linalg.norm(truth)),
                   interior_l2=float(np.linalg.norm(difference[target]) / np.linalg.norm(truth[target])),
                   iou=float((mask & target).sum() / (mask | target).sum()))
        if (row["l2"] <= .50 and row["interior_l2"] <= .50 and row["iou"] >= .70
                and all(np.all(point >= -1e-12) and np.all(point <= op.upper + 1e-12) for op in ops)):
            try:
                train_fits, errors, solvers = [], [], []
                for op in ops:
                    current, error, solver = legacy.original_current(
                        op, point, op.B, perf_counter() + LIMIT)
                    train_fits.append(float(np.sqrt(norm2(op.receive(current) - op.Y) / op.scale)))
                    errors.append(float(error))
                    solvers.append(solver)
                row.update(fit_by_band=train_fits, vie_error_by_band=errors, solvers=solvers,
                           fit_over_noise=[fit * np.sqrt(op.scale) / op.delta
                                           for fit, op in zip(train_fits, ops, strict=True)],
                           qualified=bool(max(errors) <= 1e-8 and max(train_fits) <= ARCHIVE_FIT_LIMIT))
            except legacy.REPLAY_ERRORS as issue:
                row.update(qualified=False, error=str(issue))
        else:
            row.update(qualified=False, reason="archived_material_outside_quality_or_box")
        rows.append(row)
    result = dict(id=case["id"], bands=case["bands"], cases=rows,
                  qualified=any(row["qualified"] for row in rows),
                  wall_s=perf_counter()-started, cpu_s=process_time()-cpu)
    dump(OUTPUT / f"{case['id']}_archive_upper.json", result)
    print(case["id"], "historical endpoint upper", result, flush=True)


def evaluate_eligibility(selected):
    content = {}
    for case in selected:
        ident = case["id"]
        evidence = [(key, OUTPUT / f"{ident}_{file}.json") for key, file in (
            ("support_restart", "upper"), ("historical_same_fold_audit", "archive_upper"))]
        passes = [key for key, path in evidence if path.is_file()
                  and json.loads(path.read_text())["qualified"]]
        content[ident] = {"bands": case["bands"], "qualified": bool(passes), "witness": passes}
    dump(OUTPUT / "online_eligibility.json", content)


def read_upper(case):
    ledger = OUTPUT / "online_eligibility.json"
    data = json.loads(ledger.read_text()).get(case["id"], {})
    return data.get("qualified", False) and data["bands"] == case["bands"]


def no_offline_access(event, args):
    deny_scoring_reads(event, args)
    if event == "open" and "/inverse_r07/" in str(args[0]):
        raise PermissionError("Online execution attempted to open an archived material.")


def online(case):
    if not read_upper(case):
        print(case["id"], "upper incomplete or failed", flush=True)
        return
    folder = OUTPUT / "runs" / case["id"]
    arms = list(ARMS)
    Random("2to6-20261203-" + case["id"]).shuffle(arms)
    case = case | {"qualification": "qualified", "phaseflow_qualification": "qualified"}
    for arm in arms:
        if not (folder / f"{arm}.json").is_file():
            run_arm(case, arm, folder)


def replay_with_direct_fallback(op, material, incident, deadline):
    try:
        return ORDINARY_REPLAY(op, material, incident, deadline)
    except (TimeoutError, ArithmeticError):
        active = np.count_nonzero(material)
        if not 4096 < active <= MAX_DENSE_REPLAY_SUPPORT:
            raise
        current, _, _, backward = op.forward(material, incident=incident)
        if backward > 1e-8:
            raise ArithmeticError(f"Independent exact-support LU residual {backward:g} exceeded its gate.")
        return current, backward, "direct_support_after_iterative_stop"


def keep_other_cases(path, selected):
    if not path.is_file():
        return []
    ids = {case["id"] for case in selected}
    with path.open(newline="") as existing:
        return [row for row in csv.DictReader(existing) if row["case"] not in ids]


def score(selected, *, recovery=False):
    if not selected:
        raise ValueError("No known Part 2 observation selected for scoring.")
    start, cpu = perf_counter(), process_time()
    legacy.Band = Band
    legacy.original_current = replay_with_direct_fallback
    legacy.ARMS = ARMS
    legacy.LABELS = ("DBIM+TV", "Soft-Visible CIE", "Hard CIE", "Direct Rytov", "Phase-Flow")
    figures = OUTPUT / "scoring" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metrics = keep_other_cases(figures.parent / "metrics.csv", selected)
    statuses = keep_other_cases(figures.parent / "coverage.csv", selected)
    for case in selected:
        upper = {(case["id"], band): read_upper(case) for band in case["bands"]}
        rows, status = legacy.score_case(case, OUTPUT / "runs", upper, figures, 90., True)
        metrics.extend(rows)
        statuses.extend(status)
        print(case["id"], "offline", len(rows), flush=True)
    legacy.write_csv(figures.parent / "metrics.csv", metrics)
    legacy.write_csv(figures.parent / "coverage.csv", statuses)
    phase = "recovery_cost.json" if recovery else "cost.json"
    dump(figures.parent / phase, dict(wall_s=perf_counter()-start, cpu_s=process_time()-cpu,
                                    scored_cases=[case["id"] for case in selected]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualify", "archived", "online", "score"))
    parser.add_argument("--case", action="append")
    options = parser.parse_args()
    all_cases = part2_cases()
    selected = [case for case in all_cases if not options.case or case["id"] in options.case]
    OUTPUT.mkdir(exist_ok=True)
    if options.stage == "online":
        sys.addaudithook(no_offline_access)
    with threadpool_limits(limits=1, user_api="blas"):
        if options.stage == "score":
            score(selected, recovery=bool(options.case))
        else:
            work = {"qualify": qualify, "archived": archived_upper, "online": online}[options.stage]
            for case in selected:
                work(case)
            if options.stage in ("qualify", "archived"):
                evaluate_eligibility(all_cases)


if __name__ == "__main__":
    main()
