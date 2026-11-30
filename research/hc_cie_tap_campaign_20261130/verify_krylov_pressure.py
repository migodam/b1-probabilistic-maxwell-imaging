"""Constructed FP64 dense references for the supported pressure solver."""

from collections import Counter
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from gpu_solver import TorchGreen
from krylov_pressure import solve_supported


GATE = 1e-9


def rel(x, y):
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))


def matrix_from_lags(kernel, shape):
    iy, ix = np.indices(shape).reshape((2, -1))
    return kernel[(iy[:, None] - iy) % kernel.shape[0], (ix[:, None] - ix) % kernel.shape[1]]


def compare_supported(kernel, shape, m, B, **options):
    counts = Counter()
    source = TorchGreen(kernel, shape, counts)
    started = perf_counter()
    result = solve_supported(m, B, source, rtol=1e-11, **options)
    elapsed = perf_counter() - started
    assert result.converged, (result.method, result.source_relative_residual)
    G = matrix_from_lags(kernel, shape)
    M = np.eye(len(m)) - m[:, None] * G
    rhs = m[:, None] * B
    reference = np.linalg.solve(M, rhs)
    current = result.current.numpy()
    original = np.linalg.norm(current - m[:, None] * (B + G @ current), axis=0)
    rhs_norm = np.linalg.norm(rhs, axis=0)
    relative = original / np.where(rhs_norm > 0, rhs_norm, 1.)
    errors = {"current_vs_dense": rel(current, reference),
              "max_separately_measured_original_relative_residual": float(relative.max()),
              "reported_vs_independent_residual_absolute_difference": float(np.max(
                  np.abs(relative - result.source_relative_residual.numpy())))}
    assert max(errors.values()) < GATE
    assert not np.any(current[m == 0]) and not np.any(current[:, rhs_norm == 0])
    assert "LU" not in counts
    return {"method": result.method, "iterations": result.iterations, "time_s": elapsed,
            "errors": errors, "operator_counts": dict(counts)}


def check_constructed():
    rng = np.random.default_rng(20261130)
    shape = (10, 12)
    n, ns = np.prod(shape), 6
    iy, ix = np.meshgrid(*(np.arange(1 - size, size) for size in shape), indexing="ij")
    pad = (20, 24)
    kr = .024 * (rng.normal(size=iy.shape) + 1j * rng.normal(size=iy.shape))
    kr[shape[0] - 1, shape[1] - 1] = -.3 + .11j
    kernel, damped_kernel = np.zeros(pad, complex), np.zeros(pad, complex)
    kernel[iy % pad[0], ix % pad[1]] = kr
    damped_kernel[iy % pad[0], ix % pad[1]] = kr * np.exp(-.09 * np.hypot(iy, ix))
    m = np.zeros(shape)
    m[2:8, 3:9] = rng.uniform(.3, 2.6, (6, 6))
    m[3, 4] = m[6, 6] = 0
    m = m.ravel()
    active = np.flatnonzero(m)
    B = rng.normal(size=(n, ns)) + 1j * rng.normal(size=(n, ns))
    B[active, -1] = 0
    # One special source converges in a single Jacobi-preconditioned Krylov step.
    local = matrix_from_lags(kernel, shape)[np.ix_(active, active)]
    A = np.eye(len(active)) - m[active, None] * local
    _, vectors = np.linalg.eig(A / A.diagonal()[None, :])
    B[active, 0] = vectors[:, 0] / m[active]
    main = compare_supported(kernel, shape, m, B, check_every=3)
    assert main["method"] == "bicgstab_supported"
    counts = main["operator_counts"]
    assert counts["pressure_active_cells"] == 34
    assert counts["pressure_fft_grid_cells"] == 36
    assert counts["pressure_bicgstab_iteration_RHS"] < main["iterations"] * (ns - 1)

    fallback = compare_supported(kernel, shape, m, B, bicgstab_maxiter=1, gmres_restart=16,
                                 gmres_restarts=4, check_every=4)
    assert fallback["method"] == "bicgstab_supported+circulant_gmres"
    paired = compare_supported(damped_kernel, shape, m, B, check_every=3)
    full = compare_supported(kernel, shape, rng.uniform(.15, .40, n), B, check_every=3)
    assert "pressure_crop_kernel_builds" not in full["operator_counts"]

    G = matrix_from_lags(kernel, shape)
    initial = np.linalg.solve(np.eye(n) - m[:, None] * G, m[:, None] * B)
    warm = compare_supported(kernel, shape, m, B, initial=initial)
    assert warm["iterations"] == 0
    zero = solve_supported(np.zeros(n), B, TorchGreen(kernel, shape))
    assert zero.converged and zero.method == "zero" and not torch.any(zero.current)

    failed_counts = Counter()
    singular = np.zeros_like(kernel)
    singular[0, 0] = 1
    failed = solve_supported(np.ones(n), B, TorchGreen(singular, shape, failed_counts),
                             bicgstab_maxiter=4, gmres_restart=3, gmres_restarts=2)
    assert not failed.converged and float(failed.max_relative_residual) > .999
    assert failed_counts["physical_failed_solves"] == 1 and "LU" not in failed_counts
    return {"cropped": main, "forced_recovery": fallback, "paired_damped_kernel_same_rhs": paired,
            "full_support": full, "exact_initial": warm, "zero": "PASS",
            "singular_rejected": {"max_state_relative_residual": float(failed.max_relative_residual),
                                  "method": failed.method, "counts": dict(failed_counts)}}


def main():
    torch.set_num_threads(1)
    start, cpu = perf_counter(), process_time()
    report = {"device": "cpu", "dtype": "complex128", "relative_error_gate": GATE,
              "construction": check_constructed(), "status": "PASS",
              "wall_s": perf_counter() - start, "cpu_s": process_time() - cpu}
    output = Path(__file__).resolve().parent / "verification" / "KRYLOV_PRESSURE_CPU.json"
    payload = json.dumps(report, indent=2) + "\n"
    output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
