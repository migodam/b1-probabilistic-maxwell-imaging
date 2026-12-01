"""Execute Track 3's online, per-object, original-physics comparisons."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from carve_methods import METHODS, CarvingConfig, compensate, run_carving
from carve_physics import ExactTM
from controls_track3 import ARMS, ControlConfig, run_control
from inputs_track3 import FRESH_IDS, FRESNEL_IDS, LARGE_IDS, load_online, stage1_ids, stage2_ids


HERE = Path(__file__).resolve().parent
STAGE1_METHODS = (*METHODS[:6], "d_block", *ARMS)
STAGE1_REFINEMENTS = ("d_block", "d_margin", "d_amplitude")
STAGE1_FREQUENCY = ("c_frequency", "c_frequency_unbound", "c_local", "dbim")
SCHEDULED_CONTROL = {"frequency_dbim": "dbim", "frequency_soft_cie": "soft_cie"}


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False,
                                    default=_json_number) + "\n", encoding="utf-8")
    temporary.replace(path)


def _json_number(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unexpected output of type {type(value)}")


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def receipt_digest(key, method, budget, mode, side, config, controls):
    arguments = dict(id=key, method=method, budget_s=budget, mode=mode, side_override=side,
                     carving=asdict(config), control=asdict(controls))
    digest = hashlib.sha256(json.dumps(arguments, sort_keys=True).encode()).hexdigest()
    return arguments, digest


def run_scheduled_control(bands, method, audit, state, config):
    earlier = bands[:-1] if len(bands) <= 3 else (bands[0], bands[-2])
    histories = []
    for j, case in enumerate((*earlier, bands[-1])):
        if audit.left <= .07:
            break
        if j == len(earlier):
            histories.append(dict(k0=case.k0, details=run_control(case, method, seed=state, audit=audit,
                                                                  config=config)))
            break
        threshold = audit.elapsed + .75 * audit.left / (len(earlier) + 1 - j)
        auxiliary = ExactTM(case, threshold)
        auxiliary.cpu_start, auxiliary.wall_start = audit.cpu_start, audit.wall_start
        seed_on_band = auxiliary.try_material(state.material, "schedule_initial")
        if seed_on_band is not None:
            detail = run_control(case, method, seed=seed_on_band, audit=auxiliary, config=config)
            candidate = audit.try_material(auxiliary.best.material, f"schedule_original_gate_{j}",
                                           initial=state.current)
            if candidate is not None and candidate.loss < state.loss:
                state = candidate
        else:
            detail = dict(stop_reason="schedule_initial_unqualified")
        histories.append(dict(k0=case.k0, rows=auxiliary.rows, solves=auxiliary.solves, details=detail))
        audit.counts.update({f"aux_frequency_{j}_{key}": value for key, value in auxiliary.counts.items()})
    audit.stages["scheduled_control"] = histories


def run_arm(key, method, bands, output, budget, mode, side, config, controls):
    stem = output / f"{key}__{method}"
    receipt_path, raw_path = stem.with_suffix(".json"), stem.with_suffix(".npz")
    arguments, digest = receipt_digest(key, method, budget, mode, side, config, controls)
    if receipt_path.is_file():
        old = json.loads(receipt_path.read_text())
        if old["arguments_digest"] != digest:
            raise RuntimeError(f"incompatible output in {receipt_path}")
        if old["status"] == "selected" and not raw_path.is_file():
            raise RuntimeError(f"selected record lost its state in {raw_path}")
        return old["status"], "already_sealed"
    audit = ExactTM(bands[-1], budget)
    error = None
    try:
        seed, level = compensate(audit)
        if seed is not None:
            if method in SCHEDULED_CONTROL:
                run_scheduled_control(bands, SCHEDULED_CONTROL[method], audit, seed, controls)
            elif method in ARMS:
                audit.stages["control"] = run_control(audit.case, method, seed=seed, audit=audit, config=controls)
            else:
                run_carving(audit, seed, level, method, bands, config=config)
    except Exception as caught:
        error = dict(type=type(caught).__name__, message=str(caught), traceback=traceback.format_exc())

    wall, cpu = audit.wall, audit.elapsed
    details = (audit.stages.get("control", {}).get("stop_reason") or
               ("cpu_budget" if cpu >= budget else "stage_schedule_or_stationary"))
    case = audit.case
    selected_index = None
    if audit.best is not None:
        selected_index = audit.snapshots[-1][0]
        atomic_npz(raw_path, material=audit.best.material, current=audit.best.current,
                   prediction=audit.best.prediction, incumbent_indices=[p[0] for p in audit.snapshots],
                   material_history=np.stack([p[1] for p in audit.snapshots]),
                   prediction_history=np.stack([p[2] for p in audit.snapshots]))
    status = "error" if error else ("selected" if audit.best is not None else "no_qualified_state")
    receipt = dict(**arguments, arguments_digest=digest, status=status, selected_index=selected_index,
                   shape=list(case.shape), frequency_k0=[band.k0 for band in bands],
                   ports=int(np.count_nonzero(case.mask)), sources=case.ns,
                   cpu_s=cpu, wall_s=wall, stop_reason=details, counts=dict(audit.counts),
                   rows=audit.rows, solves=audit.solves, stages=audit.stages, error=error)
    atomic_json(receipt_path, receipt)
    return status, details


def budget_for(key, fallback):
    if key in LARGE_IDS:
        return fallback["large"]
    if key in FRESNEL_IDS:
        return fallback["measured"]
    if key in FRESH_IDS:
        return fallback["fresh"]
    return fallback["small"]


_io_reads, _io_denied = [], []


def initialize_worker(guard_output=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Hold the object for the lifetime of the worker so all BLAS calls continue at one thread.
    global _thread_limit, _io_reads, _io_denied
    _thread_limit = threadpool_limits(limits=1)
    if guard_output is not None:
        from audit_online_io_track3 import monitor
        hook, _io_reads, _io_denied = monitor(
            [(HERE/"inputs/public").resolve(), (HERE/"inputs/fresh20/online").resolve()],
            [Path(guard_output).resolve()], (),
        )
        sys.addaudithook(hook)


def run_group(job):
    ordinal, key, modes, output, budgets, mode, side, config, controls = job
    wall, cpu = perf_counter(), process_time()
    io_begin, deny_begin = len(_io_reads), len(_io_denied)
    bands = load_online(key, mode=mode, side=side if key in LARGE_IDS else None)
    inputs = dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
    if len(modes) > 1:
        shift = ordinal % len(modes)
        modes = modes[shift:] + modes[:shift]
        if (ordinal // len(modes)) % 2:
            modes = modes[::-1]
    budget = budget_for(key, budgets)
    results = {}
    for method in modes:
        result, details = run_arm(key, method, bands, output, budget, mode, side, config, controls)
        results[method] = dict(status=result, stop_reason=details)
        print(f"{key} {method} {result} {details}", flush=True)
    accessed = {(row["path"], row["access"]) for row in _io_reads[io_begin:]}
    return dict(id=key, ordinal=ordinal, inputs=inputs, outcomes=results,
                physical_io=sorted(accessed), io_denied=_io_denied[deny_begin:])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", choices=("screen", "refine", "frequency", "main"), required=True)
    p.add_argument("--panel", choices=("all", "history", "austria", "large", "fresnel", "fresh"), default="all")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--methods", nargs="+", choices=METHODS + ARMS + tuple(SCHEDULED_CONTROL))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--mode", choices=("single", "dense", "sparse", "all"), default="single")
    p.add_argument("--large-side", type=int)
    p.add_argument("--small", type=float, default=3.)
    p.add_argument("--large", type=float, default=25.)
    p.add_argument("--measured", type=float, default=6.)
    p.add_argument("--fresh", type=float, default=4.)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--control-iterations", type=int, default=300)
    p.add_argument("--guard-io", action="store_true")
    return p


def case_ids(phase, panel):
    if phase == "frequency":
        return (LARGE_IDS[0],)
    if phase != "main":
        return stage1_ids()
    keys = stage2_ids(include_fresh=True)
    if panel == "all":
        return keys
    tests = dict(history=lambda x: x.startswith(("r13_", "r14_", "s2d_")),
                 austria=lambda x: x.startswith("austria_"), fresnel=lambda x: x in FRESNEL_IDS,
                 large=lambda x: x in LARGE_IDS, fresh=lambda x: x in FRESH_IDS)
    return tuple(key for key in keys if tests[panel](key))


def main():
    p = parser()
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "main" and not args.methods:
        p.error("main methods must be specified by the frozen formula contract")
    if args.workers < 1 or min(args.small, args.large, args.measured, args.fresh) <= 0:
        p.error("workers and each cohort budget must be positive")
    methods = tuple(args.methods or dict(screen=STAGE1_METHODS, refine=STAGE1_REFINEMENTS,
                                         frequency=STAGE1_FREQUENCY).get(args.phase, ()))
    keys = tuple(args.ids or case_ids(args.phase, args.panel))
    budgets = {x: getattr(args, x) for x in ("small", "large", "measured", "fresh")}
    carving = CarvingConfig(epochs=args.epochs)
    controls = ControlConfig(per_stage=args.control_iterations)
    jobs = [(i, key, methods, args.out, budgets, args.mode, args.large_side, carving, controls)
            for i, key in enumerate(keys)]
    manifest = dict(phase=args.phase, panel=args.panel, host=platform.node(), platform=platform.platform(),
                    versions=dict(numpy=np.__version__, torch=torch.__version__),
                    started=datetime.now(ZoneInfo("Asia/Singapore")).isoformat(),
                    methods=methods, object_ids=keys, budgets=budgets, mode=args.mode,
                    side=args.large_side, workers=args.workers, guarded_python_io=args.guard_io,
                    result={}, group_errors={})
    atomic_json(args.out / "RUN.json", manifest)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(args.out if args.guard_io else None,)) as executor:
        pending = {executor.submit(run_group, job): job[1] for job in jobs}
        for future in as_completed(pending):
            key = pending[future]
            try:
                manifest["result"][key] = future.result()
            except Exception as error:
                manifest["group_errors"][key] = str(error)
                print(f"{key} group_error {error}", flush=True)
            atomic_json(args.out / "RUN.json", manifest)
    manifest["finished"] = datetime.now(ZoneInfo("Asia/Singapore")).isoformat()
    atomic_json(args.out / "RUN.json", manifest)
    if manifest["group_errors"] or any(
        info["status"] == "error" for group in manifest["result"].values()
        for info in group["outcomes"].values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
