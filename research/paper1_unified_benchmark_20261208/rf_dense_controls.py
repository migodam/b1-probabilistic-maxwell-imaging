"""Matched R3 controls for dense upstream knowledge and same-node shunt jumps."""

import argparse
import csv
import os
for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'

import sys
from time import perf_counter
sys.dont_write_bytecode = True

import numpy as np

from rf_acquire import Acquirer, archive, load_reference
from rf_models import ErrorBox, Schedule
from rf_observation import DEFAULT_DIRECTORY, FREQUENCIES, SIGMA, TE_CASES, VECTOR_CASES, Chart, sym, upper
from rf_score import matrix, rms


def test_anchor(a):
    return .18 * np.eye(a.n) + .23 * a.bridge


def estimate_and_score(a, chart, wave, truth, method, clock, reads):
    start = perf_counter()
    held = test_anchor(a)
    true_withheld = truth.apply(held)
    model_du = a.ut - a.ub
    predicted = chart.apply(model_du + held)
    decoded = chart.inverse(wave)
    measured_error = decoded - model_du
    return {'case': a.case, 'regime': a.regime, 'frequency': float(FREQUENCIES[a.band]), 'method': method,
            'estimated_delta_u_error_pct': float(100*np.linalg.norm(measured_error)/np.linalg.norm(model_du)),
            'absolute_delta_u_error': float(np.linalg.norm(measured_error)),
            'same_material_state_holdout_sigma': rms(upper(predicted-true_withheld))/SIGMA,
            'remaining_error_vs_shunt_jump_l2': float(np.linalg.norm(measured_error - (a.pt-a.pb))),
            'withheld_wave_sigma_max': float(np.linalg.norm(predicted, 2)),
            'current_vna_seconds': reads['allocated_time_s'], 'full_calibration_and_science_reads': reads['full_states'],
            'scalar_calibration_reads': reads['scalar_states'], 'cpu_elapsed_seconds': clock+perf_counter()-start}


def oracle_pair(a, data, private):
    """Give the same measured OFF waves to two upper-bound comparators."""
    k = a.band
    absorbed = a.absolute_b.inverse(data['oracle__base_off'][k])
    measured = matrix(data['oracle__wave'][k, 0], a.n)
    exact = Chart(*private['clean_absolute_target_chart'][k])
    true = exact.shift(a.ut + a.pt)
    clock = a.schedule['oracle'].details()
    blind = exact.shift(absorbed)
    informed = exact.shift(absorbed + a.pt-a.pb)
    return [estimate_and_score(a, blind, measured, true, 'current_coupled_rf_shunt_unknown', 0., clock),
            estimate_and_score(a, informed, measured, true, 'current_coupled_rf_shunt_characterized', 0., clock)]


def redheffer_from_absolute_chart(chart):
    n = len(chart.a)
    eye = np.eye(n)
    reflection = np.block([[-eye, eye], [eye, eye]])
    # The lower-right block of the reflection-domain LFT is T^{-T}.
    frame = chart.matrix() @ np.linalg.inv(reflection)
    aa, bb, cc, dd = frame[:n,:n], frame[:n,n:], frame[n:,:n], frame[n:,n:]
    dd_inv = np.linalg.inv(dd)
    direct = sym(bb @ dd_inv)
    match = sym(-dd_inv @ cc)
    beta = np.trace(dd.T @ (aa-direct @ cc))/n
    return ErrorBox(direct, np.sqrt(complex(beta))*dd_inv.T, match)


def scalar_reflectometer(standards, prior):
    short, d, opened = standards
    p, m = opened-d, short-d
    match = (p+m)/(p-m)
    t = np.sqrt(p*(1-match))
    t *= np.where(np.real(t.conj()*prior.tracking.diagonal()) >= 0, 1., -1.)
    return d, t, match


def paid_dense_prior(a, data, private):
    """Update fresh coupled background calibration with paid diagonal target SOL.

    Board-plane background shunt is pre-characterized. The extra acquisition
    burden is charged by shortening every read. Existing independent, named
    receiver directions are kept across methods. The target shunt is unknown.
    """
    start, band = perf_counter(), a.band
    schedule = Schedule(6, 6*a.n, a.n)
    precise, scalar, _ = schedule.sigma()
    old_precise = data['native_five__anchor_sigma'][band, 0]
    old_scalar = a.schedule['per_port_refresh'].sigma()[1]
    anchors = a.relative_b.apply(a.loads)
    earlier = data['native_five__anchor_wave'][band]
    contemporaneous = anchors + (earlier-anchors)*precise[0]/old_precise
    fit, _ = a.paid_fit(a.ideal, a.loads, contemporaneous, precise[0])
    before = redheffer_from_absolute_chart(fit.shift(-(a.ub+a.pb)))
    prior = a.cold
    standards = []
    for box, epoch in ((a.box_b, 'background'), (a.box_t, 'target')):
        clean = box.sol()
        earlier_sol = data[f'per_port_refresh__sol_{epoch}'][band]
        contemporaneous_sol = clean + (earlier_sol-clean)*scalar/old_scalar
        standards.append(scalar_reflectometer(contemporaneous_sol, prior))
    d_b, t_b, m_b = standards[0]
    d_t, t_t, m_t = standards[1]
    after = ErrorBox(before.direct + np.diag(d_t-d_b), (t_t/t_b)[:,None]*before.tracking,
                     before.match + np.diag(m_t-m_b))
    chart = after.chart().shift(a.ub+a.pb)
    target_clean = private['native_five__science_clean'][band, 0]
    wave_old = matrix(data['native_five__wave'][band, 0], a.n)
    old_target_sigma = data['native_five__sigma'][band, 0]
    current = target_clean + (wave_old-target_clean)*precise[-1]/old_target_sigma
    elapsed = perf_counter()-start
    row = estimate_and_score(a, chart, current, a.target, 'dense_live_prior_paid_sol_shunt_unknown',
                             elapsed, schedule.details())
    row['updated_upstream_box_sigma_max'] = after.sigma_max()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paid-dense', action='store_true')
    args = parser.parse_args()
    rows = []
    for case in TE_CASES + VECTOR_CASES:
        reference = load_reference(case)
        name = f'{case}__R3.npz'
        data = archive(DEFAULT_DIRECTORY/'legal'/name)
        private = archive(DEFAULT_DIRECTORY/'sealed'/name)
        for i in range(len(FREQUENCIES)):
            a = Acquirer(reference, case, 'R3', i)
            rows.extend(oracle_pair(a, data, private))
            if args.paid_dense:
                try:
                    rows.append(paid_dense_prior(a, data, private))
                except (ValueError, np.linalg.LinAlgError) as error:
                    rows.append({'case': a.case, 'regime': 'R3', 'frequency': float(FREQUENCIES[i]),
                                 'method': 'dense_live_prior_paid_sol_shunt_unknown', 'failure': str(error)})
    file = DEFAULT_DIRECTORY/('r3_dense_and_oracle_controls.csv' if args.paid_dense else 'r3_oracle_controls.csv')
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temporary = file.with_suffix('.part.csv')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(file)
    print(f'{len(rows)} matched diagnostic RF observations saved in {file.name}.', flush=True)


if __name__ == '__main__':
    main()
