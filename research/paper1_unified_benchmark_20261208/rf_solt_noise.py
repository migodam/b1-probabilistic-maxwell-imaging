"""Propagate the uncertainty of the paid SOL and background OFF records."""

import csv
import os
for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'

import sys
sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from rf_acquire import Acquirer, archive, load_reference
from rf_models import adaptive, sol_calibration
from rf_observation import DEFAULT_DIRECTORY, FREQUENCIES, Chart, load_observation, sym, upper


def upper_jacobian(tangent):
    return upper(tangent).T


def sol_derivative(standards, prior, u):
    """Derivative of the scalar three-standard fit nearest the archived thru."""
    short, load, opened = standards
    p, m = opened - load, short - load
    gamma = (p + m) / (p - m)
    t = np.sqrt(p*(1. - gamma))
    t *= np.where(np.real(t.conj()*prior.tracking.diagonal()) >= 0., 1., -1.)
    identity = np.eye(len(u))
    scatter = 2. * np.linalg.inv(identity + u) - identity
    right = np.linalg.solve(identity - scatter @ np.diag(gamma), scatter)
    tracking = np.diag(t)
    basis = identity[:, :, None] * identity[:, None, :]
    jd = basis
    jt_left = basis @ right @ tracking
    jt = jt_left + jt_left.swapaxes(-1, -2)
    jm = tracking @ right @ basis @ right @ tracking
    # Direction 0, 1, 2 perturbs short, match, open respectively.
    dp = np.array([0., -1., 1.])[:, None]
    dm = np.array([1., -1., 0.])[:, None]
    dg = ((dp+dm)*(p-m) - (p+m)*(dp-dm)) / (p-m)**2
    dt = (dp*(1-gamma)-p*dg)/(2*t)
    dl = np.array([0., 1., 0.])[:, None]
    change = dl[..., None, None]*jd + dt[..., None, None]*jt + dg[..., None, None]*jm
    return sym(change).reshape(-1, len(u), len(u))


def loss_from_maps(observation, k, z_target, acquisition, method, data):
    # Entire block uses the candidate fitted chart, not the evaluator's target
    # raw wave, for derivatives. The true material only picks the point at which
    # to quantify local noise and information.
    n = len(z_target)
    basis = adaptive.matrix_basis(n)
    ut = np.linalg.inv(z_target)
    du = ut - np.linalg.inv(observation.zero_impedance[k])
    std, scalar_std, _ = acquisition.schedule[method].sigma()
    ft = observation.maps[k]
    expand = ft.k @ np.linalg.inv(ft.q + du)
    intrinsic = upper_jacobian(expand @ ut @ basis @ ut @ expand.T) / std[-1]
    if method == 'oracle':
        fb = acquisition.absolute_b.shift(acquisition.pb)
        ub0 = fb.inverse(data[f'{method}__base_off'][k])
        left_b = fb.k @ np.linalg.inv(fb.q + ub0)
    elif method == 'stale_solt':
        left_b = ft.k @ np.linalg.inv(ft.q)
    else:
        cold = acquisition.cold
        isolation = cold.direct - np.diag(cold.direct.diagonal())
        standards_b = data['per_port_refresh__sol_background'][k]
        frame, _ = sol_calibration(standards_b, isolation, prior_tracking=cold.tracking.diagonal())
        fb = Chart.from_matrix(frame)
        ub0 = fb.inverse(data[f'{method}__base_off'][k])
        left_b = fb.k @ np.linalg.inv(fb.q + ub0)
    change = expand @ np.linalg.inv(left_b)
    d_from_background = upper_jacobian(change @ basis @ change.T) * std[0]/std[-1]
    transfer = [d_from_background]
    if method == 'per_port_refresh':
        db = sol_derivative(standards_b, cold, ub0)
        dt = sol_derivative(data['per_port_refresh__sol_target'][k], cold, ub0+du)
        transfer.extend((upper_jacobian(change @ db @ change.T)*scalar_std/std[-1],
                         upper_jacobian(dt)*scalar_std/std[-1]))
    t = np.concatenate(transfer, axis=1)
    cov = np.eye(len(t)) + t @ t.conj().T
    surviving = cho_solve(cho_factor(cov), intrinsic)
    return {'wave_variance_rms_factor': float(np.sqrt(np.trace(cov).real/len(cov))),
            'wave_variance_max_factor': float(np.sqrt(np.linalg.eigvalsh(cov)[-1])),
            'rf_schur_trace_loss': float(1-np.vdot(intrinsic, surviving).real/np.linalg.norm(intrinsic)**2),
            'profiled_directions': int(t.shape[1])}


def main():
    directory = DEFAULT_DIRECTORY
    rows = []
    current, reference = None, None
    for path in sorted((directory/'legal').glob('*.npz')):
        case, regime = path.stem.split('__')
        if case != current:
            current, reference = case, load_reference(case)
        data = archive(path)
        all_bands = [Acquirer(reference, case, regime, k) for k in range(len(FREQUENCIES))]
        for method in ('oracle', 'stale_solt', 'per_port_refresh'):
            observation = load_observation(case, regime, method, directory)
            for k, acquirer in enumerate(all_bands):
                metric = loss_from_maps(observation, k, acquirer.zt, acquirer, method, data)
                rows.append(dict(case=case, regime=regime, method=method,
                                 frequency=float(FREQUENCIES[k]), **metric))
    if not rows:
        raise ValueError('No complete RF observations found.')
    output = directory/'scalar_solt_noise.csv'
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} completed scalar and archived standard noise calculations.')


if __name__ == '__main__':
    main()
