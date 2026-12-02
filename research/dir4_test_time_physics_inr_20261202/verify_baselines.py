"""Independent Mac FP64 validation of Wave and the classical control adapters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel1, j1
import torch

from baselines import METHODS, classical
from baselines_tv import TV
from em import Wave


HERE = Path(__file__).resolve().parent


def fixture(n, receiver_specific):
    """Construct a deterministic legal mask and tested material, without a target GT."""
    axis = (np.arange(n) + 0.5) / n - 0.5
    xy = np.column_stack(tuple(a.ravel() for a in np.meshgrid(axis, axis, indexing="ij")))
    k = 2 * np.pi * 2.15
    azimuth = np.linspace(-1.2, 1.2, 4)
    receive_phi = np.linspace(-1.6, 1.6, 7)
    receiver = 3.2 * np.column_stack((np.cos(receive_phi), np.sin(receive_phi)))
    radius = 1 / (n * np.sqrt(np.pi))
    disk = 0.5j * np.pi * k * radius * j1(k * radius)
    b = np.exp(-1j * k * (xy @ np.stack((np.cos(azimuth), np.sin(azimuth)))))
    s = disk * hankel1(0, k * np.linalg.norm(receiver[:, None] - xy[None], axis=-1))
    if receiver_specific:
        factors = np.exp(0.13j * np.arange(b.shape[1])[:, None] * np.arange(len(receiver))[None])
        s = factors[:, :, None] * s
    lag = np.arange(1 - n, n) / n
    distance = np.hypot(lag[:, None], lag[None])
    zero = distance == 0
    distance[zero] = 1
    kernel = disk * hankel1(0, k * distance)
    kernel[zero] = 0.5j * np.pi * k * radius * hankel1(1, k * radius) - 1
    rng = np.random.default_rng(918 + n)
    mask = np.ones((b.shape[1], len(receiver)), dtype=bool)
    mask[1, 2:4] = False
    mask[2, ::2] = False
    mask[3] = False
    observation = rng.normal(size=mask.shape) + 1j * rng.normal(size=mask.shape)
    # Scale these arbitrary fit-only probes so that they are within ordinary port ranges.
    y = np.where(mask, 0.02 * observation, 0.0)
    direction = rng.normal(size=n*n)
    direction /= np.linalg.norm(direction)
    test_material = 0.35 + 0.11 * np.cos(2 * np.pi * xy[:, 0]) * np.sin(2 * np.pi * xy[:, 1])
    problem = dict(n=n, side=1.0, k=k, chi_max=6.0, noise_relative=0.10,
                   b=b, s=s, train_mask=mask, y_train=y, kernel=kernel)
    return problem, test_material, direction


def ratio(result, expected):
    return float(np.linalg.norm(result - expected) / max(np.linalg.norm(expected), 1e-30))


def dense_reference(problem, material, direction):
    """Compute the exact direct kernel solve and adjoint without any Wave methods."""
    n = int(problem["n"])
    xy = np.column_stack(np.divmod(np.arange(n*n), n))
    lag = xy[:, None] - xy[None] + n - 1
    green = problem["kernel"][lag[..., 0], lag[..., 1]]
    matrix = np.eye(n*n, dtype=np.complex128) - material[:, None] * green
    factor = lu_factor(matrix)
    j = lu_solve(factor, material[:, None] * problem["b"])
    total = problem["b"] + green @ j
    s = problem["s"]
    mask = problem["train_mask"]

    def receive(current):
        return np.einsum("trp,pt->tr", np.broadcast_to(s, (*mask.shape, n*n)), current)

    def receive_h(data):
        return np.einsum("trp,tr->pt", np.broadcast_to(s, (*mask.shape, n*n)).conj(), data)

    y = receive(j)
    jvp = receive(lu_solve(factor, direction[:, None] * total))
    residual = np.where(mask, y - problem["y_train"], 0.0)
    adjoint = lu_solve(factor, receive_h(residual), trans=2)
    vjp = np.sum((total.conj() * adjoint).real, axis=1)
    return green, j, total, y, jvp, residual, vjp


def physical_verification(n, backends, registered_input=None):
    problem, material, direction = fixture(n, receiver_specific=n != 24)
    if registered_input is not None:
        with np.load(registered_input, allow_pickle=False) as block:
            problem = {key: block[key] for key in block.files}
        if int(problem["n"]) != n:
            raise ValueError("Registered grid and verification grid differ")
    if n == 32 and registered_input is None:
        material[((np.arange(n*n) // n) < 5) | ((np.arange(n*n) % n) > n - 6)] = 0.0
    finite_difference_direction = np.where(material > 0, direction, 0.0)
    reference = dense_reference(problem, material, direction)
    green, j, total, y, jvp, residual, vjp = reference
    mask = problem["train_mask"]
    rows = {}
    for backend in backends:
        started = perf_counter()
        wave = Wave(problem, backend=backend, rtol=1e-10)
        state = wave.solve(material)
        actual_jvp = wave.jvp(state, direction)
        actual_vjp = wave.vjp(state, residual)
        step = 2.0e-5
        fd = (wave.loss(wave.solve(material + step * finite_difference_direction)) -
              wave.loss(wave.solve(material - step * finite_difference_direction))) / (2 * step)
        analytic = float(wave.grad(state) @ finite_difference_direction)
        numbers = dict(
            fft_direct_relative=ratio(wave.green(j), green @ j),
            fft_adjoint_relative=ratio(wave.green(j, adjoint=True), green.conj().T @ j),
            physical_current_active_relative=ratio(state.j[:, mask.any(axis=1)], j[:, mask.any(axis=1)]),
            total_active_relative=ratio(state.u[:, mask.any(axis=1)], total[:, mask.any(axis=1)]),
            fitted_field_relative=ratio(state.y[mask], y[mask]),
            masked_jvp_relative=ratio(actual_jvp[mask], jvp[mask]),
            masked_vjp_relative=ratio(actual_vjp, vjp),
            adjoint_dot_relative=ratio(
                np.asarray(np.vdot(residual, actual_jvp).real),
                np.asarray(actual_vjp @ direction),
            ),
            loss_centered_fd_abs=abs(fd - analytic),
            loss_centered_fd_relative=abs(fd - analytic) / max(abs(analytic), 1e-30),
        )
        for key, error in numbers.items():
            limit = (2e-6 if key == "loss_centered_fd_relative" else
                     1e-8 if key == "loss_centered_fd_abs" else 2e-7)
            if not np.isfinite(error) or error > limit:
                raise AssertionError((n, backend, key, error, limit))
        counts = dict(wave.counts)
        rows[backend] = dict(metrics=numbers, counts=counts, elapsed_wall_s=perf_counter()-started)
    return rows


def control_verification(large_soft):
    problem, paint, direction = fixture(24, receiver_specific=True)
    tv = TV(24)
    h = 1e-6
    fd = (tv.value(paint + h * direction) - tv.value(paint - h * direction)) / (2*h)
    gradient_fd = (
        tv.grad(paint + h * direction) - tv.grad(paint - h * direction)
    ) / (2*h)
    metrics = dict(tv_value_fd_abs=abs(fd - tv.grad(paint) @ direction),
                   tv_hessian_fd_abs=float(np.linalg.norm(gradient_fd - tv.hvp(paint, direction))))
    if max(metrics.values()) >= 1e-10:
        raise AssertionError(metrics)

    rows = {}
    for name in METHODS:
        steps = 900 if name in ("soft_cie", "soft_cie_900", "soft_cie_legacy_900") and large_soft else 4
        started = perf_counter()
        wave = Wave(problem, backend="dense")
        wave.measured = True  # Exercise Fresnel schedule and mask handling without measured data.
        reports = []

        def report(material, step, **metadata):
            assert np.isfinite(material).all()
            assert material.shape == (24*24,)
            assert float(material.min()) >= 0 and float(material.max()) <= wave.chi_max
            state = wave.solve(material)
            objective = float(wave.loss(state) + tv.value(material))
            reports.append(dict(step=step, objective=objective, elapsed_wall_s=perf_counter()-started,
                                residual=float(state.residual), **metadata))
            return state

        details = classical(name, wave, report, steps=steps)
        assert details["updates"] == steps, details
        assert reports[0]["step"] == 0 and reports[-1]["step"] == steps
        assert all(row["elapsed_wall_s"] <= next_row["elapsed_wall_s"]
                   for row, next_row in zip(reports, reports[1:]))
        if name in ("dbim", "dbim_tv"):
            assert min(row["objective"] for row in reports) <= reports[0]["objective"], details
        else:
            assert details["receiver_rank_by_source"][-1] == 0, details
        if steps == 900:
            assert [row["step"] for row in reports] == list(range(0, 901, 50))
        rows[name] = dict(details=details, audits=reports, counts=dict(wave.counts),
                          elapsed_wall_s=perf_counter()-started)
    return {"tv": metrics, "methods": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "BASELINE_VERIFICATION.json")
    parser.add_argument("--backends", nargs="+", default=["dense", "fft", "nine_cpu"])
    parser.add_argument("--large-soft", action="store_true")
    parser.add_argument("--registered", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    physics = {str(n): physical_verification(n, args.backends) for n in (24, 32, 48)}
    registered = {}
    for path in args.registered:
        with np.load(path, allow_pickle=False) as block:
            n = int(block["n"])
        registered[path.stem] = physical_verification(n, args.backends, path)
    controls = control_verification(args.large_soft)
    args.out.write_text(json.dumps({"physical": physics, "registered": registered,
                                   "control": controls}, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    for n, rows in physics.items():
        for backend, result in rows.items():
            print(n, backend, result["metrics"], flush=True)
    for name, row in controls["methods"].items():
        print(name, row["details"]["updates"], len(row["audits"]), row["elapsed_wall_s"], flush=True)


if __name__ == "__main__":
    main()
