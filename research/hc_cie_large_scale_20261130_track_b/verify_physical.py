"""Independent dense identities, deadlines, and 4/6/8 source CPU measurements."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import sys
from time import perf_counter, process_time

for flag in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[flag] = '1'

import numpy as np
from scipy import linalg as la
from scipy.special import hankel1, jv

from physical import BackgroundSolver, GreenFFT, UnqualifiedSolve


def coordinates(shape, extent):
    dy, dx = (length / side for length, side in zip(extent, shape))
    y, x = np.meshgrid((np.arange(shape[0]) + .5) * dy - .5 * extent[0],
                       (np.arange(shape[1]) + .5) * dx - .5 * extent[1], indexing='ij')
    return np.column_stack((x.ravel(), y.ravel()))


def independent_disk(cells, k, radius):
    d = la.norm(cells[:, None, :] - cells[None, :, :], axis=2)
    np.fill_diagonal(d, 1.)
    ka = k * radius
    g = (1j * np.pi * ka / 2.) * jv(1, ka) * hankel1(0, k * d)
    np.fill_diagonal(g, .5j * np.pi * ka * hankel1(1, ka) - 1.)
    return g


def rng_array(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def relative(a, b):
    return float(la.norm(a - b) / max(float(la.norm(b)), np.finfo(float).tiny))


def verify_dense():
    rng = np.random.default_rng(20261130)
    shape = (8, 9)
    extent = (.6, .8)
    cells = coordinates(shape, extent)
    n = len(cells)
    m = rng.uniform(0., 2., size=n)
    m[::4] = 0.
    b = rng_array(rng, (n, 3))
    s = rng_array(rng, (5, n))
    indices = np.array([3, 2, 9, 21, 63, 69, 70])
    p = rng_array(rng, (len(indices), 3))
    w = rng_array(rng, (n, 3))
    green0 = GreenFFT(shape, extent, 2. * np.pi * 2.5)
    exact = {}
    for alpha in (0., 1.3):
        green = green0.with_attenuation(alpha)
        g = independent_disk(cells, green.k, green.radius)
        a = np.eye(n) - m[:, None] * g
        j0 = la.solve(a, m[:, None] * b)
        s0 = la.solve(a.T, s.T).T
        g0 = g @ la.solve(a, np.eye(n))
        solver = BackgroundSolver(green, m, rtol=1e-11, restart=40)
        preconditioner = solver.preconditioner
        pc = preconditioner.apply(np.eye(n, dtype=np.complex128))
        forward = solver.forward(b, s)
        adjoint = solver.solve(w, adjoint=True)
        transpose = solver.solve(w, transpose=True)
        window = solver.effective_window(indices, b, s)
        warm = solver.solve(m[:, None] * b, initial=forward.current)
        h_ref = g0[np.ix_(indices, indices)]
        errors = dict(
            green_apply=relative(green.apply(w), g @ w),
            green_adjoint=relative(green.adjoint(w), g.conj().T @ w),
            green_local=relative(green.local_matrix(indices), g[np.ix_(indices, indices)]),
            sparse_adjoint=relative(preconditioner.apply(w, adjoint=True), pc.conj().T @ w),
            sparse_transpose=relative(preconditioner.apply(w, transpose=True), pc.T @ w),
            forward=relative(forward.current, j0),
            data=relative(forward.prediction, s @ j0),
            adjoint=relative(adjoint.solution, la.solve(a.conj().T, w)),
            transpose=relative(transpose.solution, la.solve(a.T, w)),
            warm=relative(warm.solution, j0),
            effective_incident=relative(window.E_b, (b + g @ j0)[indices]),
            effective_receivers=relative(window.S_b, s0[:, indices]),
            effective_dense=relative(window.H_b.dense(chunk=3), h_ref),
            effective_action=relative(window.H_b.apply(p), h_ref @ p),
            effective_adjoint=relative(window.H_b.adjoint(p), h_ref.conj().T @ p),
        )
        assert max(errors.values()) < 1e-10, errors

        # The distorted-background identity J=J_b+A_b^-1 R^T DeltaX E_P.
        increment = rng.uniform(.02, .15, size=len(indices))
        full_material = m.copy()
        full_material[indices] += increment
        exact_current = la.solve(np.eye(n) - full_material[:, None] * g, full_material[:, None] * b)
        window_current = la.solve(np.eye(len(indices)) - increment[:, None] * h_ref,
                                  increment[:, None] * window.E_b)
        errors['distorted_recombined_ports'] = relative(forward.prediction + window.S_b @ window_current,
                                                       s @ exact_current)
        assert errors['distorted_recombined_ports'] < 1e-10
        exact[str(alpha)] = dict(errors=errors, forward=forward.solve.receipt(), factor=solver.setup)

    counts = Counter()
    zero_green = GreenFFT(shape, extent, 2. * np.pi, counts=counts)
    zero = BackgroundSolver(zero_green, np.zeros(n))
    state = zero.forward(b, s)
    np.testing.assert_array_equal(state.current, 0.)
    np.testing.assert_array_equal(state.total_field, b)
    np.testing.assert_array_equal(state.prediction, 0.)
    np.testing.assert_array_equal(zero.solve(w, adjoint=True).solution, w)
    assert counts['helmholtz_sparse_LU'] == 0 and not counts['Green_forward_calls']

    exhausted = BackgroundSolver(green0, m, rtol=1e-12, max_restarts=1, restart=1, preconditioner='identity')
    try:
        exhausted.forward(b)
    except UnqualifiedSolve as failure:
        assert failure.result.stop_reason == 'original_residual'
        rejected_residual = failure.result.max_relative_residual
    else:
        raise AssertionError('An incompletely solved field reached the predictor')

    budget = BackgroundSolver(green0, m, rtol=1e-10)
    mixed = np.column_stack((np.zeros(n, np.complex128), w))
    interrupted = budget.solve(mixed, deadline=perf_counter() - 1.)
    assert interrupted.stop_reason == 'deadline'
    assert interrupted.per_source_completed.tolist() == [True, False, False, False]
    json.dumps(interrupted.receipt(), allow_nan=False)
    recovery = budget.solve(mixed)
    assert recovery.qualified and recovery.per_source_completed.all()
    assert np.array_equal(interrupted.per_source_completed, [True, False, False, False])

    recycling = BackgroundSolver(green0, m, rtol=1e-10, backend='gcrotmk')
    recycled, comparison = recycling.solve(w), budget.solve(w)
    assert recycled.qualified and comparison.qualified
    assert relative(recycled.solution, comparison.solution) < 1e-9
    assert recycled.counts['physical_GCROT_recycled_vectors'] > 0
    assert sum(recycled.per_source_matvecs) == recycled.counts['physical_Krylov_matvec_RHS']
    previous_bank = recycling._recycling['A']
    cancel_recycled = recycling.solve(w, deadline=perf_counter() - 1.)
    assert cancel_recycled.stop_reason == 'deadline' and recycling._recycling['A'] is previous_bank
    transposed = recycling.solve(w, transpose=True)
    assert transposed.qualified and recycling._recycling['A^T'] is not previous_bank
    assert 'A*' not in recycling._recycling
    reuse = recycling.solve(w)
    assert reuse.qualified and relative(reuse.solution, comparison.solution) < 1e-9

    return dict(dense=exact, zero=state.solve.receipt(), rejected_residual=rejected_residual,
                deadline=interrupted.receipt(), subsequent_reuse=recovery.receipt(),
                recycled=dict(receipt=recycled.receipt(), transpose=transposed.receipt(),
                              solution_difference=relative(recycled.solution, comparison.solution),
                              repeat=reuse.receipt()))


def timing_fixture(side, electrical, nsource):
    xy = coordinates((side, side), (1., 1.))
    x, y = xy.T
    case_k = 2. * np.pi * electrical
    material = (.04 + 8 * np.exp(-((x + .12) / .19)**2 - ((y + .05) / .24)**2)
                + 6 * np.exp(-((x - .14) / .15)**2 - ((y - .16) / .12)**2))
    angles = np.arange(nsource) * (2. * np.pi / nsource) + .37
    sources = np.exp(1j * case_k * (x[:, None] * np.cos(angles) + y[:, None] * np.sin(angles)))
    points = 1.8 * np.column_stack((np.cos(angles), np.sin(angles)))
    radius = 1. / (side * np.sqrt(np.pi))
    distance = la.norm(points[:, None, :] - xy[None, :, :], axis=2)
    ka = case_k * radius
    receivers = .5j * np.pi * ka * jv(1., ka) * hankel1(0, case_k * distance)
    w0, c0 = perf_counter(), process_time()
    green = GreenFFT(side, 1., case_k, radius)
    setup = dict(wall_s=perf_counter() - w0, cpu_s=process_time() - c0)
    return green, material, sources, receivers, setup


def source_timings(sides):
    output = []
    for side in sides:
        electrical = 4. if side <= 64 else 8.
        green, material, sources, receivers, setup_green = timing_fixture(side, electrical, 8)
        solver = BackgroundSolver(green, material, rtol=1e-8)
        for nrhs in (4, 6, 8):
            w0, c0 = perf_counter(), process_time()
            f = solver.forward(sources[:, :nrhs], receivers, require_qualified=False)
            forward_cost = dict(wall_s=perf_counter() - w0, cpu_s=process_time() - c0)
            response = solver.solve(receivers[:nrhs].T, transpose=True)
            output.append(dict(side=side, electrical_size=electrical, sources=nrhs,
                               material_range=[float(material.min()), float(material.max())],
                               green_setup=setup_green, shared_factor=solver.setup,
                               forward_total=forward_cost, forward=f.solve.receipt(),
                               receiver_transpose=response.receipt(),
                               factor_count=int(solver.counts['helmholtz_sparse_LU'])))
            print(f'{side}^2 {nrhs} sources qualified={f.solve.qualified}/{response.qualified} '
                  f'CPU {f.solve.cpu_s:.2f}/{response.cpu_s:.2f}', flush=True, file=sys.stderr)
    return output


def profile_full_arrays(sides):
    geometry = {64: (4., 40), 96: (6., 56), 128: (8., 76)}
    output = []
    for size in sides:
        electrical, nsource = geometry[size]
        green, material, sources, receivers, setup_green = timing_fixture(size, electrical, nsource)
        rows, arrays = {}, {}
        order = ('gcrotmk', 'gmres') if size == 96 else ('gmres', 'gcrotmk')
        for backend in order:
            solver = BackgroundSolver(green, material, rtol=1e-8, backend=backend)
            counts_before = green.counts['helmholtz_sparse_LU']
            w0, c0 = perf_counter(), process_time()
            f = solver.forward(sources, receivers, require_qualified=False)
            elapsed_forward = dict(wall_s=perf_counter() - w0, cpu_s=process_time() - c0)
            response = solver.solve(receivers.T, transpose=True)
            rows[backend] = dict(setup=solver.setup, forward=f.solve.receipt(),
                                 forward_total=elapsed_forward, receiver_transpose=response.receipt())
            arrays[backend] = f.current, response.solution, f.prediction
            assert green.counts['helmholtz_sparse_LU'] == counts_before
            print(f'{size}^2, {nsource} Tx/Rx {backend}: '
                  f'qualified={f.solve.qualified}/{response.qualified}; '
                  f'CPU forward={f.solve.cpu_s:.2f}, transpose={response.cpu_s:.2f}',
                  flush=True, file=sys.stderr)
        comparison = {key: relative(a, b) for key, a, b in
                      zip(('current', 'transpose', 'prediction'), arrays['gcrotmk'], arrays['gmres'])}
        output.append(dict(side=size, electrical_size=electrical, sources=nsource, reciprocal_rhs=nsource,
                           green_setup=setup_green, backends=rows, relative_difference=comparison,
                           material_range=[float(material.min()), float(material.max())]))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sides', nargs='*', type=int, default=[])
    parser.add_argument('--full-sides', nargs='*', choices=(64, 96, 128), type=int, default=[])
    args = parser.parse_args()
    report = dict(verification=verify_dense(), production_sized_timings=source_timings(args.sides),
                  full_array_timings=profile_full_arrays(args.full_sides))
    print(json.dumps(report, indent=2, allow_nan=False))
