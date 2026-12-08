"""Audit RF fit, same-material extrapolation and local nuisance confounding."""

import argparse
import csv
import json
import os
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'

import sys
sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from rf_acquire import archive, json_default, memory
from rf_models import adaptive
from rf_observation import (ACTIVE, DEFAULT_DIRECTORY, DIRECT, FREQUENCIES, METHODS, REGIMES, SIGMA, TAIL_PRIOR,
                            TE_CASES, VECTOR_CASES, Chart, active_inputs, load_observation, sym, upper)


def rms(array):
    return float(np.sqrt(np.mean(abs(array)**2)))


def matrix(packed, n):
    i, j = np.triu_indices(n)
    out = np.zeros((*packed.shape[:-1], n, n), complex)
    out[..., i, j] = out[..., j, i] = packed
    return out


def gain_max(wave):
    return float(np.linalg.svd(wave, compute_uv=False).max())


def monitor_inputs(observation, target, band, tail, fitted_tail):
    """Withheld passive intervention with a different value from training."""
    # Kept outside RF fitting. All comparisons are against their own rewired
    # reference, and the independent physical holdout is scored separately.
    if observation.method in DIRECT:
        check = .18 * np.eye(len(target)) + .23 * observation.bridge[band]
        delta, _ = observation.direct_input_band(band, target)
        estimate = delta[0] + check
        return estimate, check

    check_series = .44 * observation.series[band, 0] + .56 * observation.series[band, 1]
    reference_u = np.linalg.inv(target)
    def ratio(value):
        return np.linalg.solve(np.eye(len(value)) + value @ check_series, value) - value

    return ratio(reference_u + fitted_tail), ratio(reference_u + tail)


def monitor_waves(observation, k, sealed):
    """Re-embed a known full-wave target at a withheld switch state."""
    method = observation.method
    z = sealed['effective_z_reference'][k]
    evaluator = Chart(*sealed['clean_target_chart'][k])
    if method.startswith('four'):
        evaluator = evaluator.shift(sealed[f'{method}__actual_offset'][k])
    tail = sealed['board_shunt_target'][k] if method.startswith('shallow') else np.zeros_like(z)
    predicted, _ = observation.predict_band(k, sealed['z_reference'][k])
    fitted_tail = observation.tail[k]
    if method == 'shallow_profile':
        fitted_tail = fitted_tail + TAIL_PRIOR * np.diag(matrix(predicted[-1], len(z)).diagonal())
    y_model, y_ref = monitor_inputs(observation, z, k, tail, fitted_tail)
    science_size = len(sealed[f'{method}__science_clean'][k])
    return (observation.maps[k].apply(y_model), evaluator.apply(y_ref), matrix(predicted[:science_size], len(z)),
            evaluator, tail)


def port_estimate(observation, band):
    n = len(observation.zero_impedance[band])
    chart = observation.maps[band]
    raw = matrix(observation.wave[band], n)
    if observation.method in DIRECT:
        delta = chart.inverse(raw[0])
        observed_u = np.linalg.inv(observation.zero_impedance[band]) + delta
        return sym(np.linalg.inv(observed_u)), 1

    estimates = []
    for k in range(len(observation.series[band])):
        relative = chart.inverse(raw[k]) - observation.compensation[band, k]
        try:
            estimates.append(adaptive.positive_series_root(relative, observation.series[band, k]))
        except (ValueError, np.linalg.LinAlgError):
            continue
    if not estimates:
        raise ValueError('All paid series principal roots fail the dissipative chart.')
    # This is a port-only diagnostic. A free reciprocal DUT and a shallow
    # tail are inseparable, so the bare score takes the independent tail prior.
    seen = sym(np.mean(estimates, axis=0))
    return sym(np.linalg.inv(np.linalg.inv(seen) - observation.tail[band])), len(estimates)


def calibration_transfer(observation, band, chart, cache):
    anchors = observation.anchors[band]
    if len(anchors) == 0:
        return None
    key = (band, chart.array().tobytes(), anchors.tobytes(), observation.anchor_sigma[band].tobytes())
    if key not in cache:
        j = adaptive.chart_jacobian(chart, anchors) / observation.anchor_sigma[band, :, None, None]
        _, singular, right = np.linalg.svd(j.reshape(-1, j.shape[-1]), full_matrices=False)
        good = singular > singular[0] * (2 * np.finfo(float).eps * len(singular))
        cache[key] = singular, right[good].conj().T / singular[good], right[~good].conj().T
    return cache[key]


def diagnostics(observation, band, z, evaluative_chart, audited_tail, cache):
    """Schur loss in active impedance coordinates and wave-noise inflation.

    This conditional tangent audit is evaluated at the known full-wave target.
    The same model directions and complex upper-pair convention are used for
    every fitted chart. Finite nonlinear reconstruction is counted elsewhere.
    """
    method = observation.method
    model_tail = observation.tail[band]
    dz = adaptive.matrix_basis(len(z)).astype(complex)
    chart = observation.maps[band]
    state_n = 1 if method in DIRECT else 3
    sigma = observation.sigma[band, :state_n]
    if method in ACTIVE:
        y, dy = active_inputs(z, observation.series[band], observation.compensation[band],
                              observation.bridge[band], model_tail, dz)
    else:
        y, u = observation.direct_input_band(band, z)
        dy = (-u @ dz @ u)[None]
    _, tangent = chart.apply(y, dy)
    material = (np.moveaxis(upper(tangent), -2, -1) / sigma[:, None, None]).reshape(-1, len(dz))
    norm_f2 = float(np.linalg.norm(material)**2)
    singular = np.linalg.svd(material, compute_uv=False)
    directions = {'effective_impedance_direction_count': len(dz),
                  'conditional_min_singular': float(singular[-1]), 'conditional_max_singular': float(singular[0]),
                  'conditional_information_trace': norm_f2}
    if method.startswith('shallow'):
        # The +dP direction uses the equivalent dZ=-Z dP Z.
        # Its observation cancels the -dP material direction exactly.
        device_to_tail = -z @ dz @ z
        _, equivalence = active_inputs(z, observation.series[band], observation.compensation[band],
                                       observation.bridge[band], model_tail, device_to_tail)
        _, tail_tangent = chart.apply(y, equivalence)
        tail_design = (np.moveaxis(upper(tail_tangent), -2, -1) / sigma[:, None, None]).reshape(-1, len(dz))
        image, singular_tail, _ = np.linalg.svd(tail_design, full_matrices=False)
        image = image[:, singular_tail > singular_tail[0]*1e-11]
        loss = np.linalg.norm(image.conj().T @ material)**2 / max(norm_f2, 1e-300)
        directions['free_shallow_tail_schur_loss'] = float(loss)
        directions['material_impedance_norm'] = float(np.linalg.norm(z))
    anchored = calibration_transfer(observation, band, chart, cache)
    if anchored is None:
        # No current coupled-chart nuisance estimate is present. Per-port SOL
        # has a different scalar standard map and no assumed uncertainty model.
        return {**directions, 'coupled_anchor_rank': None, 'wave_variance_rms_factor': None,
                'wave_variance_max_factor': None, 'rf_schur_trace_loss': None}
    singular_a, inverse_a, null_a = anchored
    d_rf = adaptive.chart_jacobian(chart, y) / sigma[:, None, None]
    d_rf = d_rf.reshape(-1, d_rf.shape[-1])
    t = d_rf @ inverse_a
    null = d_rf @ null_a
    report = dict(coupled_anchor_rank=int(inverse_a.shape[1]), coupled_anchor_dimension=len(singular_a),
                  coupled_anchor_condition=float(singular_a[0]/max(singular_a[-1], 1e-300)),
                  relative_rf_null_projection=float(np.linalg.norm(null) / np.linalg.norm(d_rf)))
    if report['relative_rf_null_projection'] > 1e-8:
        return {**directions, **report, 'wave_variance_rms_factor': None,
                'wave_variance_max_factor': None, 'rf_schur_trace_loss': None}
    cov = np.eye(len(t)) + t @ t.conj().T
    eff = cho_solve(cho_factor(cov), material)
    directions.update(wave_variance_rms_factor=float(np.sqrt(np.trace(cov).real/len(cov))),
                      wave_variance_max_factor=float(np.sqrt(np.linalg.eigvalsh(cov)[-1])),
                      rf_schur_trace_loss=float(1 - np.vdot(material, eff).real/norm_f2))
    if method == 'deep_adaptive':
        s = observation.series[band]
        q, dq = active_inputs(z, s, np.zeros_like(s), observation.bridge[band], audited_tail, dz)
        variation = []
        for conductance in (1., 3., 10., 30., 100., 300., 1000.):
            _, derivative = evaluative_chart.apply(q[:2] + conductance*np.eye(len(z)), dq[:2])
            variation.append({'conductance': conductance, 'slope_frobenius': float(np.linalg.norm(upper(derivative)))})
        directions['shunt_response_slope'] = variation
    return {**directions, **report}


def reference_grid_metrics(raw, alternate, method, noise):
    """Compare real secondary TE/PEC approximations when a paired grid exists."""
    if alternate is None:
        return {'reference_independent_mesh_pair': False}
    grid_diff = upper(raw-alternate)
    ii, jj = np.triu_indices(raw.shape[-1])
    same = (ii-jj) % 2 == 0
    labels = ('OFF',) if method in DIRECT else ('series_1', 'series_2', 'mixed_bridge')
    steps = []
    for j,label in enumerate(labels):
        for group,selection in (('same-polarization', same), ('cross-polarization', ~same)):
            raw_rms = rms(grid_diff[j,selection])
            steps.append({'state': label, 'group': group, 'reference_rms_base_sigma': raw_rms/SIGMA,
                          'reference_rms_paid_sigma': raw_rms/noise[j],
                          'through_reference_0p25_sigma': raw_rms <= .25*SIGMA})
    return {'reference_independent_mesh_pair': True,
            'reference_grid_difference_sigma': rms(grid_diff)/SIGMA,
            'reference_grid_worst_group_base_sigma': max(r['reference_rms_base_sigma'] for r in steps),
            'reference_grid_worst_group_paid_sigma': max(r['reference_rms_paid_sigma'] for r in steps),
            'reference_grid_all_groups_0p25_sigma': all(r['through_reference_0p25_sigma'] for r in steps),
            'reference_grid_state_groups': steps}


def score_packet(path, directory, methods=METHODS):
    data = archive(path)
    summary = json.loads(str(data['metadata']))
    case, regime = summary['case'], summary['regime']
    sealed = archive(directory / 'sealed' / path.name)
    rows, cache = [], {}
    for method in methods:
        row = {'case': case, 'regime': regime, 'method': method, 'bands': [], 'reason': None}
        if summary['methods'][method]['failed']:
            row['reason'] = summary['methods'][method]['reason']
            rows.append(row)
            continue
        observation = load_observation(case, regime, method, directory)
        alternate = sealed.get(f'{method}__alternate_clean')
        for k, f in enumerate(observation.frequencies):
            z = sealed['effective_z_reference'][k]
            raw_true = sealed[f'{method}__science_clean'][k]
            fitted_check, true_check, fitted_science, evaluator, actual_tail = monitor_waves(observation, k, sealed)
            diff = upper(fitted_science - raw_true)
            raw_change = upper(fitted_check - true_check)
            stage = {'frequency': float(f), 'genuine_clean_sigma_max': gain_max(raw_true),
                     **reference_grid_metrics(raw_true, None if alternate is None else alternate[k],
                                              method, observation.sigma[k]),
                     'reembedded_fixed_material_science_sigma': rms(diff)/SIGMA,
                     'estimated_out_of_state_sigma_max': gain_max(fitted_check),
                     'same_material_state_holdout_sigma': rms(raw_change)/SIGMA,
                     'fit_prediction_sigma_max': gain_max(fitted_science)}
            if method == 'shared_m_seven':
                pad = np.linalg.inv(observation.effective_impedance[k]) - np.linalg.inv(observation.zero_impedance[k])
                stage['separated_background_pad_error'] = float(np.linalg.norm(pad-sealed['board_shunt_background'][k]))
            if method == 'shallow_profile':
                stage['tail_profile_used_in_holdout'] = True
            try:
                z_hat, roots = port_estimate(observation, k)
                utrue, ubase = np.linalg.inv(z), np.linalg.inv(observation.zero_impedance[k])
                du = np.linalg.inv(z_hat) - utrue
                stage['observed_relative_delta_u_error'] = float(np.linalg.norm(du) / np.linalg.norm(utrue-ubase))
                stage['observed_absolute_delta_u_error'] = float(np.linalg.norm(du))
                stage['estimated_terminal_real_min'] = float(np.linalg.eigvalsh(z_hat.real)[0])
                stage['successful_series_roots'] = roots if method in ACTIVE else None
            except (ValueError, np.linalg.LinAlgError) as exc:
                stage['port_estimate_failure'] = str(exc)
            try:
                stage.update(diagnostics(observation, k, z, evaluator, actual_tail, cache))
            except np.linalg.LinAlgError as exc:
                stage['tangent_audit_failure'] = str(exc)
            row['bands'].append(stage)
        rows.append(row)
    return rows


def export(rows, destination):
    fields = set()
    flat = []
    for row in rows:
        columns = {key: value for key,value in row.items() if key != 'bands'}
        for band in row['bands'] or [{}]:
            merged = {**columns, **{key: value for key, value in band.items()
                                    if key not in ('shunt_response_slope', 'reference_grid_state_groups')}}
            fields.update(merged)
            flat.append(merged)
    headers = ['case', 'regime', 'method', 'frequency', 'reason']
    csv_path = destination.with_suffix('.csv')
    csv_temporary = csv_path.with_suffix(f'.{os.getpid()}.part.csv')
    with csv_temporary.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers + sorted(fields - set(headers)))
        writer.writeheader()
        writer.writerows(flat)
    csv_temporary.replace(csv_path)
    json_path = destination.with_suffix('.json')
    json_temporary = json_path.with_suffix(f'.{os.getpid()}.part.json')
    json_temporary.write_text(json.dumps(rows, indent=2, default=json_default) + '\n')
    json_temporary.replace(json_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument('--case', action='append')
    parser.add_argument('--method', action='append', choices=METHODS,
                        help='Recompute named methods within previously completed audits.')
    args = parser.parse_args()
    # Small selected repairs use 12-port algebra only. Full audits share the
    # study-wide workstation lock with forward and inverse Maxwell jobs.
    if not args.method or len(set(args.method)) > 2:
        memory.reserve_mac_memory_slot('Port–Maxwell port tangent and calibration audit')
    results = []
    cases = args.case or TE_CASES + VECTOR_CASES
    expected = {f'{case}__{regime}.npz' for case in cases for regime in REGIMES}
    directory = args.directory / 'legal'
    missing = sorted(expected - {path.name for path in directory.glob('*.npz')})
    if missing:
        raise ValueError(f'RF acquisition is incomplete ({len(missing)} packets) ' + ', '.join(missing[:6]))
    for path in sorted(directory / name for name in expected):
        destination = args.directory / 'audits' / f'{path.stem}__mechanisms'
        methods = args.method or METHODS
        rows = score_packet(path, args.directory, methods)
        if args.method:
            existing = json.loads(destination.with_suffix('.json').read_text())
            revised = {r['method']: r for r in rows}
            rows = [revised.get(r['method'], r) for r in existing]
        results.extend(rows)
        export(rows, destination)
        print(path.stem, len(rows), flush=True)
    if not results:
        raise ValueError('No completed RF calibration packets were found.')
    if not args.case:
        export(results, args.directory / 'mechanisms')


if __name__ == '__main__':
    main()
