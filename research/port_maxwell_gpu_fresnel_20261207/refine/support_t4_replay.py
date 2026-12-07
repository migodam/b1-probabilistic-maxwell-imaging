"""Replay support tapering, passive projection and inverse-contrast damping on T4."""

import argparse
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"


N_SOURCE = 81
BLOCK_WIDTH = 4
RESTART_COLS = 36
MAX_STEPS = 384
INTERNAL_RTOL = 4e-6
AUDIT_RTOL = 1e-5
HISTORICAL_REFERENCES = {
    "shell": complex(1.2144027588992428, 0.9796348843996279),
    "double": complex(3.5110193716718943, 0.4912759211710261),
}
ARMS = (*product(("gershgorin", "support_psd"), ("historical", "inverse_mean"), (6,)),
        ("gershgorin", "historical", 0), ("support_psd", "inverse_mean", 0))


def prepare_arm(physical, contrast, f, proxy_kind, reference_kind, old_reference, reselect):
    import numpy as np
    from fourier_local import (FourierLocal, project_proxy_passivity, reference_contrast,
                               repair_proxy_passivity, support_reference, support_weighted_symbol)
    from gpu_backend import VectorBackend

    backend = VectorBackend(physical, width=16, block_width=BLOCK_WIDTH, method="passive_recycle")
    cp = backend.xp
    stream = cp.cuda.get_current_stream()
    x32 = cp.asarray(contrast, dtype=cp.complex64)
    b = cp.asarray(f * cp.asarray(contrast), dtype=cp.complex64)

    def state_with_green(j):
        g = backend.worker.apply(j)
        return j - x32*g, g

    def state_op(j):
        return state_with_green(j)[0]

    backend.apply_state = state_op
    stats = {}
    old_proxy = None
    if proxy_kind == "gershgorin" or (reference_kind == "historical" and reselect):
        old_proxy, compensation = repair_proxy_passivity(backend.host_green)
        stats["gershgorin_max_compensation"] = compensation
    if proxy_kind == "support_psd":
        tapered = support_weighted_symbol(physical, contrast)
        proxy, minimum, correction = project_proxy_passivity(tapered)
        stats.update(tapered_min_imag_eigenvalue=minimum, psd_projection_frobenius=correction,
                     cpu_support_fft_forward=7, cpu_support_fft_inverse=7)
        del tapered
    else:
        proxy = old_proxy

    if reference_kind == "inverse_mean":
        mu, q_mean, damping = support_reference(contrast)
        stats.update(reference_origin="mean inverse contrast", mean_inverse_contrast=[q_mean.real, q_mean.imag],
                     reference_inverse_damping=damping)
    elif reselect:
        settings = reference_contrast(old_proxy, contrast, physical.self_term)
        mu = backend._select_reference(contrast, b, settings, old_proxy)
        if not np.isclose(mu, old_reference, rtol=1e-11, atol=1e-13):
            raise ArithmeticError(f"Historical reference selection chose {mu!r}, expected {old_reference!r}")
        stats["reference_origin"] = "paid original source-probe selection"
    else:
        mu = old_reference
        stats["reference_origin"] = "frozen matched operator panel historical result"

    right = FourierLocal(backend.worker, physical, contrast, mu, proxy)
    stats["bulk_frobenius_max"] = right.bulk_norm_bound
    stats["reference_contrast"] = [mu.real, mu.imag]
    stream.synchronize()
    return backend, state_op, state_with_green, right, b, stats


def solve_arm(physical, contrast, source, proxy_kind, reference_kind, keep, old_reference, reselect):
    import cupy as cp
    import numpy as np
    from block_recycle import block_gmres

    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    started = perf_counter()
    f = cp.asarray(source, dtype=cp.complex64)
    backend, state, state_with_green, right, b, stats = prepare_arm(
        physical, contrast, f, proxy_kind, reference_kind, old_reference, reselect)
    setup_seconds = perf_counter() - started
    setup_counts = backend.stats()
    groups = []
    if keep is None:
        backend.method = "passive_bulk"
        backend.last_x = contrast.copy()
        backend.right = right.apply
        _, _, residual = backend.solve_rows(contrast, f, max_steps=MAX_STEPS)
        stream.synchronize()
        completed = perf_counter()
        solve_seconds = backend.ledger["gpu_state_seconds"]
        audit_seconds = backend.ledger["fp64_audit_seconds"]
    else:
        currents = cp.zeros_like(b)
        recycled = None
        for first in range(0, len(b), BLOCK_WIDTH):
            last = min(first + BLOCK_WIDTH, len(b))
            z, recycled, work = block_gmres(
                cp, state, right.apply, b[first:last], recycle=recycled, keep=keep,
                restart_cols=RESTART_COLS, max_column_mvp=MAX_STEPS*(last-first), rtol=INTERNAL_RTOL,
                state_with_green=state_with_green)
            currents[first:last] = z
            if not np.isfinite(work["relative_residual"]):
                work["relative_residual"] = None
            groups.append({"first_source": first, "source_count": last-first, **work})
        stream.synchronize()
        solve_seconds = perf_counter() - started - setup_seconds

        start_audit = perf_counter()
        residual = np.empty(len(f), dtype=np.float64)
        total = cp.empty_like(f)
        backend._audit(cp.asarray(contrast, dtype=cp.complex128), f, currents, total, residual, np.arange(len(f)))
        stream.synchronize()
        completed = perf_counter()
        audit_seconds = completed - start_audit
    counts = Counter(backend.stats())
    regular = counts["active_rhs_mvp"] - counts["bulk_rhs_mvp"]
    if counts["fp64_rhs_mvp"] != N_SOURCE:
        raise ArithmeticError("The original-residual audit must pay for each source")
    if keep is not None:
        expected_regular = sum(group["operator_rhs"] for group in groups) + setup_counts.get("selection_state_probe_rhs", 0)
        expected_bulk = sum(group["preconditioner_rhs"] for group in groups) + setup_counts.get("bulk_rhs_mvp", 0)
        if (regular, counts["bulk_rhs_mvp"]) != (expected_regular, expected_bulk):
            raise ArithmeticError("FFT work ledger disagrees with the block counters")

    admitted = np.isfinite(residual) & (residual <= AUDIT_RTOL)
    return {
        "proxy": proxy_kind, "reference": reference_kind, "keep": keep, **stats,
        "setup_seconds": setup_seconds, "solve_seconds": solve_seconds,
        "audit_seconds": audit_seconds, "wall_seconds": completed - started,
        "live_allocator_mib": cp.get_default_memory_pool().used_bytes()/2**20,
        "setup_counts": setup_counts, "stats": dict(counts),
        "original_fp32_rhs": regular, "fourier_bulk_fp32_rhs": counts["bulk_rhs_mvp"],
        "original_fp64_rhs": counts["fp64_rhs_mvp"], "all_fft_rhs": counts["active_rhs_mvp"] + counts["fp64_rhs_mvp"],
        "qualified_sources": int(np.sum(admitted)), "same_precision": bool(np.all(admitted)),
        "source_group_work": groups, "residuals": [float(r) if np.isfinite(r) else None for r in residual],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("support_t4_results"))
    parser.add_argument("--shape", choices=tuple(HISTORICAL_REFERENCES), default="shell",
                        help="The lossless double runs the two paired endpoint methods")
    parser.add_argument("--select-old-reference", action="store_true",
                        help="Recompute and charge the original four-source selector")
    parser.add_argument("--include-independent", action="store_true",
                        help="Also compare both proxies with independently batched GMRES")
    args = parser.parse_args()

    import cupy as cp
    import numpy as np
    from kernel3 import Kernel3
    from operator_t4_study import atomic_json, inputs, verify_fp64

    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                                   "--format=csv,noheader,nounits"], text=True).splitlines()[cp.cuda.Device().id]
    name, total, free = map(str.strip, gpu.split(","))
    if "T4" not in name:
        raise RuntimeError("This matched replay requires an NVIDIA T4")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"n": 32, "diameter": 1.5, "shape": args.shape, "peak_eps": 8,
              "loss_tangent": .05 if args.shape == "shell" else 0.,
              "sources": N_SOURCE, "input_generator": "operator_t4_study.inputs", "block_width": BLOCK_WIDTH,
              "restart_cols": RESTART_COLS, "max_steps_per_rhs": MAX_STEPS, "internal_rtol": INTERNAL_RTOL,
              "audit_rtol": AUDIT_RTOL, "select_old_reference": args.select_old_reference,
              "include_independent": args.include_independent,
              "device": name, "device_total_mib": int(total), "cupy_version": cp.__version__}
    start_case = perf_counter()
    physical = Kernel3(config["n"], side=1.08*config["diameter"])
    contrast, source = inputs(physical, config["diameter"], config["shape"], config["peak_eps"],
                              config["loss_tangent"], N_SOURCE)
    source = source.astype(np.complex64)
    case_seconds = perf_counter() - start_case
    setup_path = args.out/"common_setup.json"
    if setup_path.is_file() and json.loads(setup_path.read_text())["config"] != config:
        raise ValueError("Resume requires the same output directory contract; use a new --out for changes")

    start_admission = perf_counter()
    admission_file = args.out/"fp64_n32.json"
    verify_fp64(physical, cp.asarray(source), {}, admission_file)
    admission = perf_counter() - start_admission
    # Warm the two common RawKernel specializations under a separately timed admission.
    from batched_vie import DyadicGPU
    start_warm = perf_counter()
    worker = DyadicGPU(physical)
    worker.apply(cp.asarray(source[:BLOCK_WIDTH]))
    cp.cuda.get_current_stream().synchronize()
    warm_seconds = perf_counter() - start_warm
    warm_counts = dict(worker.calls)
    del worker
    cp.get_default_memory_pool().free_all_blocks()
    if not setup_path.is_file():
        atomic_json(setup_path, {"config": config, "case_build_seconds": case_seconds,
                                 "device_start_free_mib": int(free), "common_fp64_admission_seconds": admission,
                                 "common_fp64_admission_gpu_rhs": 16, "common_fp64_admission_cpu_rhs": 8,
                                 "common_fp32_warm_seconds": warm_seconds, "common_fp32_warm_counts": warm_counts})

    arms = ARMS if args.shape == "shell" else (("gershgorin", "historical", 6), ("support_psd", "inverse_mean", 6))
    if args.include_independent:
        arms += (("gershgorin", "historical", None), ("support_psd", "inverse_mean", None))
    for proxy, reference, keep in arms:
        scheme = "independent" if keep is None else f"keep{keep}"
        arm = f"{proxy}_{reference}_{scheme}"
        path = args.out/f"{arm}.json"
        if path.is_file():
            continue
        print(json.dumps({"kind": "support_t4_start", "arm": arm}), flush=True)
        result = solve_arm(physical, contrast, source, proxy, reference, keep,
                           HISTORICAL_REFERENCES[args.shape], args.select_old_reference)
        row = {**config, "arm": arm, **result, "common_case_build_seconds": case_seconds,
               "wall_with_case_build_seconds": result["wall_seconds"] + case_seconds,
               "wall_with_case_build_and_admission_seconds": result["wall_seconds"] + case_seconds + admission + warm_seconds}
        atomic_json(path, row)
        print(json.dumps({"kind": "support_t4_finished", "arm": arm,
                          **{key: row[key] for key in ("wall_seconds", "all_fft_rhs", "qualified_sources")}}), flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    print("support_t4_finished", flush=True)


if __name__ == "__main__":
    if "BUNDLED_SOURCES" not in globals():
        main()
    else:
        with TemporaryDirectory(prefix="port-maxwell-support-t4-") as temporary:
            folder = Path(temporary)
            for name, source in BUNDLED_SOURCES.items():
                (folder/name).write_text(source, encoding="utf-8")
            sys.path.insert(0, str(folder))
            main()
