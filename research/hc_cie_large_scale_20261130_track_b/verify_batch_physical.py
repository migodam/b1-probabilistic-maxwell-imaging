"""Qualification and cost of optional source-batched BiCGSTAB."""

from __future__ import annotations

import argparse
import json
import sys
from time import perf_counter

from verify_physical import BackgroundSolver, GreenFFT, np, relative, timing_fixture


def check_tiny():
    rng = np.random.default_rng(20261130)
    green = GreenFFT(8, 1., 16.)
    material = .45 * rng.uniform(0, 1, green.n)
    rhs = rng.normal(size=(green.n, 7)) + 1j * rng.normal(size=(green.n, 7))
    rhs[:, 2] = 0.
    gmres = BackgroundSolver(green, material, rtol=1e-10)
    reports = {}
    for pre in ('helmholtz', 'jacobi', 'identity'):
        solver = BackgroundSolver(green, material, rtol=1e-10, backend='batch_bicgstab',
                                  batch_preconditioner=pre, batch_maxiter=16, batch_rhs=4)
        results = {}
        for flags in ({}, {'adjoint': True}, {'transpose': True}):
            exact = gmres.solve(rhs, **flags)
            test = solver.solve(rhs, **flags)
            error = relative(test.solution, exact.solution)
            assert test.qualified and error < 1e-9
            results[test.operator] = dict(solution_error=error, solve=test.receipt())
        interrupted = solver.solve(rhs, deadline=perf_counter() - 1.)
        assert interrupted.stop_reason == 'deadline'
        assert interrupted.per_source_completed.tolist() == [False, False, True, False, False, False, False]
        json.dumps(interrupted.receipt(), allow_nan=False)
        reports[pre] = results
    forced = BackgroundSolver(green, material, rtol=1e-10, backend='batch_bicgstab', batch_maxiter=1)
    result = forced.solve(rhs)
    assert result.qualified and result.counts['physical_GMRES_RHS'] > 0
    assert result.counts.get('physical_batch_BiCGSTAB_qualified_RHS', 0) == 0
    warm = forced.solve(rhs, initial=result.solution)
    assert warm.qualified and warm.counts['physical_batch_BiCGSTAB_qualified_RHS'] == rhs.shape[1] - 1
    return dict(modes=reports, forced_fallback=result.receipt(), warm_presolve=warm.receipt())


def profile(full, scales, compare_jacobi):
    output = []
    for side, electrical, full_tx in ((96, 6., 56), (128, 8., 76)):
        nrhs = full_tx if full else 8
        green, field, b, s, _ = timing_fixture(side, electrical, nrhs)
        for scale in scales:
            material = scale * field
            rows, predictions = {}, {}
            choices = [('gmres', 'helmholtz'), ('batch_bicgstab', 'helmholtz')]
            if compare_jacobi:
                choices.append(('batch_bicgstab', 'jacobi'))
            for backend, pre in choices:
                label = backend if backend == 'gmres' else backend + '_' + pre
                solver = BackgroundSolver(green, material, rtol=1e-8, backend=backend,
                                          batch_rhs=8, batch_maxiter=10, batch_preconditioner=pre)
                result = solver.forward(b, s, require_qualified=False)
                transpose = solver.solve(s.T, transpose=True)
                rows[label] = dict(setup=solver.setup, forward=result.solve.receipt(),
                                   receiver_transpose=transpose.receipt())
                predictions[label] = result.prediction, transpose.solution
                cpu = result.solve.cpu_s + transpose.cpu_s
                nrhs_fast = result.solve.counts.get('physical_batch_BiCGSTAB_qualified_RHS', 0)
                nrhs_fast += transpose.counts.get('physical_batch_BiCGSTAB_qualified_RHS', 0)
                print(f'{side}^2 {nrhs} Tx/Rx peak={material.max():.2f}: {label} '
                      f'CPU={cpu:.2f}s qualified={result.solve.qualified}/{transpose.qualified}, '
                      f'presolve={nrhs_fast}/{2*nrhs}', flush=True, file=sys.stderr)
            comparison = {key: dict(prediction=relative(value[0], predictions['gmres'][0]),
                                    transpose=relative(value[1], predictions['gmres'][1]))
                          for key, value in predictions.items() if key != 'gmres'}
            output.append(dict(side=side, electrical_size=electrical, tx_rx=nrhs,
                               material_min=float(material.min()), material_max=float(material.max()),
                               solve=rows, relative_difference=comparison))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--scales', nargs='+', type=float, default=[.10])
    parser.add_argument('--compare-jacobi', action='store_true')
    args = parser.parse_args()
    data = dict(tiny=check_tiny(), results=profile(args.full, args.scales, args.compare_jacobi))
    print(json.dumps(data, indent=2, allow_nan=False))
