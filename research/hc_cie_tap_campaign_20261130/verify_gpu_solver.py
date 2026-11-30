"""Standalone FP64 operator and solver parity receipt on CPU or CUDA."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from gpu_solver import (
    PhysicalSolveError,
    TorchGreen,
    TorchPhysicalAudit,
    TorchPorts,
    TorchRegularizer,
    current_value_grad,
    material_seed,
    material_update,
    material_value_grad,
)


GATE = 1e-9


def host(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def rel(a, b):
    a, b = host(a), host(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-300))


def central5(fn, h=2e-4):
    return (fn(-2 * h) - fn(2 * h) + 8 * (fn(h) - fn(-h))) / (12 * h)


def dense_kernel(kernel, shape):
    rows, columns = np.indices(shape).reshape(2, -1)
    return kernel[(rows[:, None] - rows[None, :]) % kernel.shape[0],
                  (columns[:, None] - columns[None, :]) % kernel.shape[1]]


def prior_numpy(m, shape):
    m = m.reshape(shape)
    d = np.r_[np.diff(m, axis=0).ravel(), np.diff(m, axis=1).ravel()] / 19.5
    return 1e-4 * (np.mean(d**2) + np.mean(np.sqrt(.01**2 + d**2) - .01))


def check_small(device, rng):
    def z(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def t(x, dtype=torch.complex128):
        return torch.tensor(x, device=device, dtype=dtype)

    counts = Counter()
    shape, ns, nr = (4, 5), 5, 11
    n = np.prod(shape)
    kernel = .035 * z((8, 10))
    kernel[0, 0] = -.18 + .06j
    B, S, Y = z((n, ns)), .25 * z((nr, n)), z((nr, ns))
    mask = rng.uniform(size=Y.shape) > .25
    observed = np.where(mask, Y, 0)
    m = rng.uniform(.05, 1.1, n)
    m[0] = 0
    X = np.diag(m)
    G = dense_kernel(kernel, shape)
    A = np.eye(n) - X @ G
    green = TorchGreen(kernel, shape, counts, device=device)
    ports = TorchPorts(S, np.where(mask, Y, np.nan), mask, counts, device=device, chunk_size=3)
    reg = TorchRegularizer(shape)
    audit = TorchPhysicalAudit(green, ports, B, counts, rtol=1e-11, restart=16,
                               check_every=4, lu_fallback_max=0)
    J, H, dual = z(B.shape), z(B.shape), z(Y.shape)
    jt, ht, mt = t(J), t(H), t(m, torch.float64)
    weights = 1 / np.sum(np.abs(B)**2, axis=0)
    wd = 1 / np.sum(np.abs(observed)**2, axis=0)
    E = B + G @ J
    et, wt = t(E), t(weights, torch.float64)
    p = 6. / (1 + 6. * m)
    R = J - m[:, None] * E
    residual = np.where(mask, S @ J, 0) - observed
    expected_state = .5 * np.sum(np.abs(p[:, None] * R)**2 * weights)
    expected_current = S.conj().T @ np.where(mask, residual * wd, 0)
    expected_current += A.conj().T @ ((p**2)[:, None] * R * weights)
    joint, gradient, state = current_value_grad(jt, et, mt, 6., wt, green, ports)
    yi, xi = np.meshgrid(*(np.arange(1 - size, size) for size in shape), indexing="ij")
    cy, cx = shape
    offsets = kernel[yi % kernel.shape[0], xi % kernel.shape[1]]
    averaged = np.zeros(shape, dtype=complex)
    np.add.at(averaged, (yi % cy, xi % cx),
              offsets * (1 - np.abs(yi) / cy) * (1 - np.abs(xi) / cx))
    unpadded = J.T.reshape((ns,) + shape)
    expected_precon = np.fft.ifft2(np.fft.fft2(unpadded) / (1 - m.mean() * np.fft.fft2(averaged))).reshape(ns, n).T
    errors = {"fft_forward": rel(green.apply(jt), G @ J),
              "fft_adjoint": rel(green.adjoint(jt), G.conj().T @ J),
              "dense_embedding": rel(green.dense(), G),
              "circulant_preconditioner": rel(green.circulant_preconditioner(mt)(jt), expected_precon),
              "complex_green_adjoint": rel(torch.vdot(jt.flatten(), green.apply(ht).flatten()),
                                             torch.vdot(green.adjoint(jt).flatten(), ht.flatten())),
              "masked_forward": rel(ports.apply(jt), np.where(mask, S @ J, 0)),
              "masked_adjoint": rel(ports.adjoint(t(dual)), S.conj().T @ np.where(mask, dual, 0)),
              "source_data_weights": rel(ports.wd, wd),
              "cie_current_gradient": rel(gradient, expected_current),
              "cie_state_value": rel(state, expected_state),
              "cie_joint_value": rel(joint, expected_state + .5 * np.sum(abs(residual)**2 * wd))}
    objective = lambda x: material_value_grad(jt, et, x, 6., wt, reg)[0]
    direction = rng.normal(size=m.shape)
    direction /= np.linalg.norm(direction)
    value, real_gradient = material_value_grad(jt, et, mt, 6., wt, reg)
    material_true = lambda m: (.5 * np.sum(abs(6 * (J - m[:, None] * E) /
                                                  (1 + 6 * m[:, None]))**2 * weights)
                               + prior_numpy(m, shape))
    errors["material_value"] = rel(value, material_true(m))
    errors["material_gradient"] = rel(np.dot(host(real_gradient), direction),
                                      central5(lambda s: material_true(m + s * direction)))
    errors["complex_material_gradient"] = rel(
        np.dot(host(material_value_grad(jt, et, mt, 3. + 4j, wt, reg)[1]), direction),
        central5(lambda s: material_value_grad(jt, et, t(m + s * direction, torch.float64), 3. + 4j, wt, reg)[0]))
    slope = E + 6 * J
    ratio = (weights * (slope.conj() * (6 * J)).real).sum(axis=1) / (weights * abs(slope)**2).sum(axis=1)
    ratio = np.clip(ratio, 0, 120 / 121)
    seed = material_seed(jt, et, mt, 6., wt, 0., 20.)
    errors["closed_form_seed"] = rel(seed, ratio / (6 * (1 - ratio)))
    desc, selected = material_update(jt, et, mt, 6., wt, 0., 20., reg, counts, return_value=True)
    errors["selected_material_objective"] = rel(selected, objective(desc))
    assert float(selected) <= min(float(objective(mt)), float(objective(seed))) * (1 + 1e-13)
    assert bool(((desc >= 0) & (desc <= 20)).all())
    assert counts["material_fista_steps"] == 3

    physical = audit.evaluate(mt, reg, gradient=True)
    assert physical["solve"].method == "gmres"
    exact_J = np.linalg.solve(A, X @ B)
    exact_residual = np.where(mask, S @ exact_J - Y, 0)
    objective_reference = .5 * np.linalg.norm(exact_residual)**2 / np.linalg.norm(observed)**2 + prior_numpy(m, shape)
    exact_adj = np.linalg.solve(A.conj().T, S.conj().T @ exact_residual / np.linalg.norm(observed)**2)
    errors["matrix_free_current_vs_dense"] = rel(physical["current"], exact_J)
    errors["matrix_free_adjoint_vs_dense"] = rel(physical["adjoint_solve"].current, exact_adj)
    errors["physical_objective"] = rel(physical["objective"], objective_reference)
    errors["maximum_original_state_residual"] = max(
        float(physical[k].max_relative_residual) for k in ("solve", "adjoint_solve"))

    def reduced(material):
        anew = np.eye(n) - material[:, None] * G
        current = np.linalg.solve(anew, material[:, None] * B)
        difference = np.where(mask, S @ current - Y, 0)
        return .5 * np.linalg.norm(difference)**2 / np.linalg.norm(observed)**2 + prior_numpy(material, shape)

    errors["physical_reduced_gradient"] = rel(np.dot(host(physical["gradient"]), direction),
                                             central5(lambda s: reduced(m + s * direction)))
    forced = audit.dense_solve(mt)
    assert forced.method == "lu_active" and int(counts["LU_active_support_cells"]) == n - 1
    errors["forced_lu_current_vs_numpy"] = rel(forced.current, exact_J)
    active_first = TorchPhysicalAudit(green, ports, B, counts, active_dense_max=int(n) - 1)
    early_direct = active_first.solve(mt)
    assert early_direct.method == "lu_active" and float(early_direct.max_relative_residual) < GATE
    errors["active_support_lu_current_vs_numpy"] = rel(early_direct.current, exact_J)
    errors["forced_lu_adjoint_vs_numpy"] = rel(
        audit.dense_solve(mt, adjoint=True, rhs=S.conj().T @ exact_residual / np.linalg.norm(observed)**2).current,
        exact_adj)
    fallback_audit = TorchPhysicalAudit(green, ports, B, counts, rtol=1e-11, restart=1,
                                        max_restarts=1, recovery_restarts=0, lu_fallback_max=int(n))
    fallback = fallback_audit.solve(mt)
    assert fallback.converged and fallback.method == "gmres+lu_active"
    errors["fallback_current_vs_numpy"] = rel(fallback.current, exact_J)
    zero = audit.solve(torch.zeros_like(mt))
    assert zero.converged and zero.method == "zero" and float(zero.max_relative_residual) == 0

    singular_kernel = np.zeros_like(kernel)
    singular_kernel[0, 0] = 1
    singular_audit = TorchPhysicalAudit(TorchGreen(singular_kernel, shape, counts, device=device), ports, B,
                                         counts, max_restarts=1, restart=2, recovery_restarts=0,
                                         lu_fallback_max=int(n))
    try:
        singular_audit.evaluate(torch.ones_like(mt))
    except PhysicalSolveError as failure:
        assert not failure.result.converged and float(failure.result.max_relative_residual) > .99
    else:
        raise AssertionError("Failed Maxwell audit produced a selectable objective")
    assert max(errors.values()) < GATE, errors
    return {"errors": errors, "counts": dict(counts)}


def check_archive(path, case_id, device, rng):
    sys.path.insert(0, str(path.resolve()))
    from core import PhysicalAudit, load_case
    from research.research_fbg_r3_experiments.src.cie_tsom_baseline import _readout

    case = load_case(case_id)
    new_counts, old_counts = Counter(), Counter()
    green = TorchGreen(case._kernel0, case.shape, new_counts, device=device)
    scipy_green = case.green(counts=old_counts)
    ports = TorchPorts(case.S, case.Y, case.mask, new_counts, device=device, chunk_size=64)
    reg = TorchRegularizer(case.shape)
    material = np.clip(rng.uniform(.7, 2.5, case.n), case.lower, case.upper)
    field = case.B + .15 * (rng.normal(size=case.B.shape) + 1j * rng.normal(size=case.B.shape))
    current = .6 * case.B.copy()
    weights = 1 / np.maximum(np.sum(abs(case.B)**2, axis=0), 1e-300)
    audit = TorchPhysicalAudit(green, ports, case.B, new_counts, rtol=1e-10, lu_fallback_max=0)
    old_audit = PhysicalAudit(case, scipy_green, old_counts)
    old_mat, _ = _readout(current, field, material, 6., weights, 1.,
                          (np.full(case.n, case.lower), np.full(case.n, case.upper)), None, False, {}, old_counts)
    mt = torch.tensor(material, device=device)
    converted = [torch.tensor(v, device=device) for v in (current, field, weights)]
    new_mat = material_seed(*converted[:2], mt, 6., converted[2], case.lower, case.upper)
    old_j, old_residual = old_audit.state(material)
    jacobi_counts = Counter()
    jacobi_green = TorchGreen(case._kernel0, case.shape, jacobi_counts, device=device)
    jacobi = TorchPhysicalAudit(jacobi_green, ports, case.B, jacobi_counts, rtol=1e-10,
                                recovery_restarts=0, lu_fallback_max=0)
    t = time.perf_counter()
    jacobi_result = jacobi.solve(mt)
    jacobi_wall = time.perf_counter() - t
    new = audit.evaluate(mt, reg)
    old_pred = case.S @ old_j
    if case.mask is not None:
        old_pred *= case.mask
    old_prior, old_prior_grad, _ = case.reg.evaluate(material)
    new_prior, new_prior_grad = reg.value_grad(mt)
    old_value = .5 * np.linalg.norm(old_pred - case.Y)**2 / case.y2 + old_prior
    errors = {"fft_forward": rel(green.apply(converted[0]), scipy_green.apply(current)),
              "fft_adjoint": rel(green.adjoint(converted[0]), scipy_green.adjoint(current)),
              "closed_form_seed": rel(new_mat, old_mat),
              "regularizer_value": rel(new_prior, old_prior),
              "regularizer_gradient": rel(new_prior_grad, old_prior_grad),
              "all_source_current": rel(new["current"], old_j),
              "all_source_prediction": rel(new["pred"], old_pred),
              "physical_objective": rel(new["objective"], old_value),
              "maximum_original_state_residual": float(new["solve"].max_relative_residual)}
    assert new["solve"].method in ("gmres", "gmres+circulant_gmres")
    assert max(errors.values()) < GATE, errors
    return {"case_id": case_id, "grid": case.shape, "sources": case.ns, "errors": errors,
            "gmres_iterations": new["solve"].iterations, "solver_method": new["solve"].method,
            "scipy_state_residual": old_residual,
            "jacobi_only_probe": {"converged": jacobi_result.converged,
                                  "max_physical_relres": float(jacobi_result.max_relative_residual),
                                  "wall_seconds": jacobi_wall, "counts": dict(jacobi_counts)},
            "torch_counts": dict(new_counts), "historical_code_counts": dict(old_counts)}


def check_stage_graph(device, rng):
    from cuda_loop import StageGraph, StageGraphUnavailable
    from physics_avl_cie import CurrentSpace, current_step

    counts = Counter()
    if device != "cuda":
        try:
            StageGraph(None, None, [torch.zeros(1)] * 5, counts=counts)
        except StageGraphUnavailable:
            return {"status": "CPU_FALLBACK"}
        raise AssertionError("Graph did not decline CPU tensors")

    shape, ns, nr = (5, 6), 3, 8
    n = np.prod(shape)

    def z(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def t(x, dtype=torch.complex128):
        return torch.tensor(x, device=device, dtype=dtype)

    kernel = .01 * z((10, 12))
    B = t(z((n, ns)))
    green = TorchGreen(kernel, shape, counts, device=device)
    mask = rng.uniform(size=(nr, ns)) > .25
    ports = TorchPorts(z((nr, n)), z((nr, ns)), mask, counts, device=device, chunk_size=3)
    prior = TorchRegularizer(shape)
    ws = (B.conj() * B).real.sum(dim=0).reciprocal()
    orthogonal = np.linalg.qr(z((n, 3)))[0]
    groups = [(np.arange(ns), orthogonal)]
    errors = []
    for coefficient in (False, True):
        space = CurrentSpace(shape, 2, groups, coefficient=coefficient, device=device,
                             dtype=torch.complex128, counts=counts)
        J = t(z((n, ns)))
        E = B + green.apply(J)
        m = t(rng.uniform(0, 1, n), torch.float64)

        def step(J, E, m, g, d):
            return current_step(J, E, m, g, d, beta=6., greens=green, ports=ports,
                                weights=ws, space=space, wd=ports.wd, sourcewise=coefficient)

        def material(J, E, m):
            return material_update(J, E, m, 2., ws, 0., 20., prior, counts)

        J, E, g, d, _ = step(J, E, m, None, None)
        m = material(J, E, m)
        initial = (J, E, m, g, d)
        graph = StageGraph(step, material, initial, counts=counts)
        expected = initial
        for _ in range(5):
            before = counts.copy()
            J, E, g, d, length = step(*expected)
            expected = (J, E, material(J, E, expected[2]), g, d)
            eager_work = counts - before
            before = counts.copy()
            actual = graph.replay()
            replay_work = counts - before
            assert replay_work.pop("cuda_graph_replay_steps") == 1
            assert replay_work == eager_work
            errors.extend(rel(a, b) for a, b in zip(actual, (*expected, length)))
        graph.reset(initial)
        J, E, g, d, length = step(*initial)
        expected = (J, E, material(J, E, initial[2]), g, d, length)
        errors.extend(rel(a, b) for a, b in zip(graph.replay(), expected))
    assert max(errors) < GATE, errors
    return {"status": "PASS", "max_stage_tensor_relative_error": max(errors), "counts": dict(counts)}


def check_active_archive(path, case_id, device):
    sys.path.insert(0, str(path.resolve()))
    from core import load_case

    case = load_case(case_id)
    h, w = case.shape
    dy, dx = np.meshgrid((np.arange(h) + .5) / h - .5,
                         (np.arange(w) + .5) / w - .5, indexing="ij")
    support = (dx**2 + dy**2) < .18**2
    material = np.where(support, 1.7 * (1 - .5 * np.abs(dx)), 0).ravel()
    assert case.lower == 0 and np.max(material) <= case.upper
    material = torch.tensor(material, device=device)
    reports, runs = {}, {}
    for name, limit in (("active_lu", 1500), ("matrix_free", 0)):
        counts = Counter()
        green = TorchGreen(case._kernel0, case.shape, counts, device=device)
        ports = TorchPorts(case.S, case.Y, case.mask, counts, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        audit = TorchPhysicalAudit(green, ports, case.B, counts, rtol=1e-10,
                                   active_dense_max=limit, lu_fallback_max=0)
        computed = audit.evaluate(material, TorchRegularizer(case.shape))
        if device == "cuda":
            torch.cuda.synchronize()
        solved = computed["solve"]
        reports[name] = {"method": solved.method, "wall_seconds": time.perf_counter() - start,
                         "state_relative_residual": float(solved.max_relative_residual),
                         "objective": float(computed["objective"]), "counts": dict(counts)}
        runs[name] = computed
    assert reports["active_lu"]["method"] == "lu_active"
    assert reports["active_lu"]["counts"]["LU_matrix_entries"] == int(np.sum(support)) ** 2
    assert "LU" not in reports["matrix_free"]["counts"]
    errors = {key: rel(runs["active_lu"][key], runs["matrix_free"][key])
              for key in ("current", "pred", "objective")}
    assert max(errors.values()) < GATE, errors
    return {"observation_id": case_id, "grid": case.shape, "active_cells": int(np.sum(support)),
            "paid_solves": reports, "relative_gaps": errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--historical-core", type=Path)
    parser.add_argument("--case-id", default="austria_eps3p5_600MHz")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage-graph", action="store_true")
    parser.add_argument("--active-case-id")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start, cpu = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(20261130)
    report = {"device": args.device, "torch": torch.__version__, "precision": "complex128",
              "relative_error_gate": GATE, "read_ground_truth": False, "status": "PASS"}
    report["small"] = check_small(args.device, rng)
    if args.historical_core:
        report["archive"] = check_archive(args.historical_core, args.case_id, args.device, rng)
    if args.stage_graph:
        report["stage_graph"] = check_stage_graph(args.device, rng)
    if args.active_case_id:
        if args.historical_core is None:
            parser.error("--active-case-id requires --historical-core")
        report["active_support"] = check_active_archive(args.historical_core, args.active_case_id, args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
        report["cuda_device"] = torch.cuda.get_device_name()
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    report.update(wall_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu)
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
