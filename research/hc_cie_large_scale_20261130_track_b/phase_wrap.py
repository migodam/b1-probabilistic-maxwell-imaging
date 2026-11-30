"""Offline heterogeneous phase diagnostic along sealed pilot reference rays.

Only explicitly listed development materials can be opened. The public
candidate seal must exist before any development reference file is opened.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter, process_time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

from inputs import load_public, public_path
from physical import BackgroundSolver, GreenFFT


HERE = Path(__file__).resolve().parent
PILOT_SEALS = {'B_P01': ('dev4', 'pilot4'), 'B_P03': ('dev6', 'pilot6'),
               'B_P04': ('dev6', 'pilot6')}
REFERENCE_LABELS = ('noisy_fine_5pct', 'noiseless_fine', 'noiseless_coarse')
NOISE = .05
SOURCE_COUNT = 6
PHASE_AMPLITUDE_FLOOR = .1
PHASE_STEP_LIMIT = .9 * np.pi


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def validate_seal(object_id):
    directory, phase = PILOT_SEALS[object_id]
    path = HERE / 'results' / directory / 'SEALED_PREDICTIONS.json'
    seal = json.loads(path.read_text())
    matches = [row for row in seal['rows']
               if row['object_id'] == object_id and row['noise'] == NOISE]
    if seal['used_offline_truth'] or seal['phase'] != phase or not matches:
        raise ValueError(f'Seal does not authorize this pilot observation: {path}')
    return dict(path=str(path.relative_to(HERE)), sha256=sha(path), phase=phase,
                matched_methods=sorted({row['method'] for row in matches}))


def relative_loss(prediction, reference):
    difference = prediction - reference
    return float(.5 * np.vdot(difference, difference).real / np.vdot(reference, reference).real)


def air_loss_derivatives(sources, receivers, material, references):
    derivative_at_zero = receivers @ (material[:, None] * sources)
    return {label: float(-np.vdot(reference, derivative_at_zero).real / np.vdot(reference, reference).real)
            for label, reference in zip(REFERENCE_LABELS, references)}


def extrema(ts, values, floor=1e-5):
    result = []
    for index in range(1, len(ts) - 1):
        a, b, c = values[index - 1:index + 2]
        if any(x is None for x in (a, b, c)):
            continue
        before, after = b - a, c - b
        if before > floor and after < -floor:
            kind = 'maximum'
        elif before < -floor and after > floor:
            kind = 'minimum'
        else:
            continue
        result.append(dict(t=ts[index], loss=b, kind=kind,
                           bracket=[ts[index - 1], ts[index + 1]]))
    return result


def phase_diagnostic(predictions, qualified):
    """Follow measured scattering phase along t after excluding weak ports."""
    phase = np.full(predictions.shape, np.nan)
    stable = np.zeros(predictions.shape[1:], dtype=bool)
    positive = predictions[1:]
    if not qualified[1:].all():
        return phase, stable, {}, None
    amplitude = abs(positive)
    scale = np.sqrt(np.mean(amplitude**2, axis=1, keepdims=True))
    strong = np.all(amplitude >= PHASE_AMPLITUDE_FLOOR * np.maximum(scale, 1e-300), axis=0)
    principal = np.angle(positive[1:] * positive[:-1].conj())
    small_step = np.max(abs(principal), axis=0) < PHASE_STEP_LIMIT
    stable = strong & small_step
    phase[1:] = np.unwrap(np.angle(positive), axis=0)
    phase[1:] -= phase[1]
    phase /= 2 * np.pi
    phase[:, ~stable] = np.nan
    counts = dict(total=int(stable.size), stable=int(stable.sum()),
                  strong=int(strong.sum()), small_principal_step=int(small_step.sum()))
    summary = None
    if stable.any():
        span = np.ptp(phase[1:, stable], axis=0)
        summary = dict(span_turns_median=float(np.median(span)),
                       span_turns_p90=float(np.quantile(span, .9)),
                       span_turns_max=float(np.max(span)),
                       spans_above_one_turn=int(np.count_nonzero(span >= 1.)))
    return phase, stable, counts, summary


def ray_diagnostic(material, angles, ts, k):
    """Piecewise-constant chi on straight rays through the unit ROI."""
    side = int(round(len(material)**.5))
    material = material.reshape(side, side)
    extent = np.sqrt(.5)
    stations = int(np.ceil(2 * extent * side * 4))
    offsets = int(np.ceil(2 * extent * side * 2))
    z = np.linspace(-extent, extent, stations, endpoint=False) + extent / stations
    q = np.linspace(-extent, extent, offsets, endpoint=False) + extent / offsets
    p, s = np.meshgrid(q, z, indexing='ij')
    paths = []
    for theta in angles:
        x = s * np.cos(theta) - p * np.sin(theta)
        y = s * np.sin(theta) + p * np.cos(theta)
        valid = (abs(x) < .5) & (abs(y) < .5)
        ray = np.zeros(x.shape)
        i, j = np.floor((y[valid] + .5) * side).astype(int), np.floor((x[valid] + .5) * side).astype(int)
        ray[valid] = material[i, j]
        paths.append(ray)
    impact = np.concatenate(paths)
    affected = impact[np.any(impact > 0, axis=1)]
    if not len(affected):
        raise ValueError('Ray diagnostic requires nonempty reference support')
    length_step = 2 * extent / stations
    result = []
    for t in ts:
        turns = k * length_step / (2 * np.pi) * np.sum(np.sqrt(1 + t * affected) - 1, axis=1)
        result.append(dict(median_turns=float(np.median(turns)), p90_turns=float(np.quantile(turns, .9)),
                           max_turns=float(np.max(turns))))
    return result, len(affected)


def run_case(object_id, ts, destination):
    seal = validate_seal(object_id)
    start_wall, start_cpu = perf_counter(), process_time()
    observed_file = public_path(object_id, NOISE)
    public, metadata = load_public(observed_file)
    if not np.all(public['mask']):
        raise ValueError('This diagnostic requires a common observed receiver panel')
    truth_file = HERE / 'data' / 'truth' / f'{object_id}.npz'
    source_ids = np.rint(np.arange(SOURCE_COUNT) * public['B'].shape[1] / SOURCE_COUNT).astype(int)
    sources = public['B'][:, source_ids]
    receivers = public['S']
    with np.load(truth_file, allow_pickle=False) as reference:
        material = reference['material']
        clean_fine = reference['Y_clean'][:, source_ids]
        clean_coarse = reference['Y_coarse_truth'][:, source_ids]
    references = (public['Y'][:, source_ids], clean_fine, clean_coarse)
    air_derivatives = air_loss_derivatives(sources, receivers, material, references)
    subpanel_noise = float(np.linalg.norm(references[0] - references[1]) / np.linalg.norm(references[1]))
    shape = int(round(len(material)**.5))
    wavenumber = float(public['k0'])
    counts = Counter()
    setup_wall, setup_cpu = perf_counter(), process_time()
    green = GreenFFT(shape, 1., wavenumber, float(public['radius']), counts=counts)
    green_setup = dict(wall_s=perf_counter() - setup_wall, cpu_s=process_time() - setup_cpu,
                       counts=dict(counts))
    predictions = np.full((len(ts), receivers.shape[0], len(source_ids)), np.nan, dtype=np.complex128)
    rows, previous = [], None
    for index, t in enumerate(ts):
        wall, cpu = perf_counter(), process_time()
        model = BackgroundSolver(green, t * material, rtol=1e-9)
        result = model.forward(sources, receivers, initial=previous, require_qualified=False)
        losses = {label: None for label in REFERENCE_LABELS}
        if result.solve.qualified:
            previous = result.current
            predictions[index] = result.prediction
            losses = {label: relative_loss(result.prediction, reference)
                      for label, reference in zip(REFERENCE_LABELS, references)}
        rows.append(dict(t=t, qualified=result.solve.qualified, loss=losses,
                         original_solve=result.solve.receipt(), factor_setup=model.setup,
                         wall_s=perf_counter() - wall, cpu_s=process_time() - cpu))
        print(json.dumps(dict(case=object_id, t=t, qualified=result.solve.qualified,
                              relative_residual=result.solve.max_relative_residual,
                              loss=losses['noisy_fine_5pct']), ensure_ascii=False), flush=True)
    qualified = np.array([row['qualified'] for row in rows])
    phase, stable, phase_counts, span = phase_diagnostic(predictions, qualified)
    angles = public['tx_angles'][source_ids]
    rays, affected_rays = ray_diagnostic(material, angles, ts, wavenumber)
    for index, (row, ray) in enumerate(zip(rows, rays)):
        row['straight_ray'] = ray
        if index and phase_counts.get('stable', 0):
            absolute_excursion = abs(phase[index, stable])
            row['port_phase_excursion_turns'] = dict(
                median=float(np.median(absolute_excursion)),
                p90=float(np.quantile(absolute_excursion, .9)), max=float(np.max(absolute_excursion)))
    extrema_by_reference = {name: extrema(ts, [row['loss'][name] for row in rows])
                            for name in REFERENCE_LABELS}
    t1 = ts.index(1.)
    coarse_error = (float(np.sqrt(2 * rows[t1]['loss']['noiseless_coarse']))
                    if qualified[t1] else None)
    coarse_check = coarse_error is not None and coarse_error < 1e-7
    out = dict(case=object_id, stage='sealed_pilot_truth_axis_offline',
               raw_loss='0.5*||S J(t)-Yref||_F^2/||Yref||_F^2, no spatial penalty',
               source_ids_zero_indexed=source_ids.tolist(), source_angles_radians=angles.tolist(),
               receivers=receivers.shape[0], material_peak=float(material.max()),
               side=shape, electrical_size=float(metadata['electrical']), seal=seal,
               input_sha256=dict(online=sha(observed_file), development_reference=sha(truth_file)),
               phase=dict(reference_t=ts[1], amplitude_floor_receiver_rms=PHASE_AMPLITUDE_FLOOR,
                          principal_step_limit_radians=float(PHASE_STEP_LIMIT),
                          counts=phase_counts, stable_port_span=span),
               straight_ray_turns='k0/(2pi) integral (sqrt(1+t chi)-1) ds through the pixelized material',
               straight_rays_nonzero=affected_rays, adjacent_extrema_floor=1e-5,
               air_loss_derivative=air_derivatives, relative_subpanel_noise=subpanel_noise,
               qualified_coarse_replay=coarse_check, coarse_replay_relative_error=coarse_error,
               extrema=extrema_by_reference, rows=rows, green_setup=green_setup,
               counts=dict(counts), offline_cpu_s=process_time() - start_cpu,
               offline_wall_s=perf_counter() - start_wall)
    np.savez_compressed(destination / f'{object_id}_phase_scan.npz',
                        ts=ts, valid=qualified, predictions=predictions, reference_noisy=references[0],
                        reference_clean_fine=references[1], reference_clean_coarse=references[2],
                        port_phase_turns=phase, stable_port_mask=stable, source_ids=source_ids)
    (destination / f'{object_id}_phase_scan.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    return out


def plot(scans, destination):
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, len(scans), figsize=(max(5.7, 4.25*len(scans)), 6.4),
                            squeeze=False, sharey='row', layout='constrained')
    fig.suptitle('Heterogeneous phase diagnostic', fontsize=14, weight='bold')
    for column, data in enumerate(scans):
        loss_ax, phase_ax = grid[:, column]
        rows = data['rows']
        t = np.array([row['t'] for row in rows])
        shades = ('#164c7f', '#ba6227', '#627385')
        labels = ('Fine grid + 5% noise', 'Fine grid, clean', 'Coarse grid, clean')
        for name, color, label in zip(REFERENCE_LABELS, shades, labels):
            value = [row['loss'][name] if row['qualified'] else np.nan for row in rows]
            loss_ax.plot(t, value, marker='o', markersize=2.5, color=color, label=label)
        extrema_rows = data['extrema']['noisy_fine_5pct']
        if extrema_rows:
            loss_ax.scatter([row['t'] for row in extrema_rows], [row['loss'] for row in extrema_rows],
                            s=46, marker='D', facecolors='white', edgecolors=shades[0], linewidths=1.5,
                            zorder=5, label='Measured noisy-fit extrema')
        loss_ax.set_title(f'{data["case"]}   •   {data["electrical_size"]:g}λ   •   {data["side"]}×{data["side"]}')
        loss_ax.axvline(1., color='#aaaaaa', alpha=.8, linewidth=.9, linestyle=':')
        loss_ax.set_xlabel(r'Contrast scale $t$  ($\chi = t\,\chi_\mathrm{ref}$)')
        loss_ax.grid(alpha=.20)
        if column == 0:
            loss_ax.set_ylabel('Normalized raw data loss')
            loss_ax.legend(loc='best', fontsize=8)
        p90 = [row.get('port_phase_excursion_turns', {}).get('p90', np.nan) for row in rows]
        phase_ax.plot(t, p90, color='#215850', marker='o', markersize=3, label='Stable port phase excursion, p90')
        phase_ax.plot(t, [row['straight_ray']['p90_turns'] for row in rows], color='#743f80',
                      label='Heterogeneous ray delay, p90')
        phase_ax.plot(t, [row['straight_ray']['max_turns'] for row in rows], color='#743f80',
                      alpha=.75, linestyle='--', label='Heterogeneous ray delay, max')
        phase_ax.axhline(1., color='#aaaaaa', alpha=.8, linewidth=.9, linestyle=':')
        phase_ax.set_xlabel('Contrast scale t')
        counts = data['phase']['counts']
        phase_ax.text(.025, .97, f'Stable scattering ports {counts.get("stable", 0)}/{counts.get("total", 0)}',
                      transform=phase_ax.transAxes, va='top', fontsize=8)
        phase_ax.grid(alpha=.20)
        if column == 0:
            phase_ax.set_ylabel('Phase cycles')
            if len(scans) > 1:
                phase_ax.legend(loc='upper right', bbox_to_anchor=(1, .86), fontsize=8)
            else:
                phase_ax.legend(loc='lower right', fontsize=8)
    fig.savefig(destination / 'heterogeneous_phase_diagnostic.png', dpi=220)
    fig.savefig(destination / 'heterogeneous_phase_diagnostic.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objects', nargs='+', choices=tuple(PILOT_SEALS), default=[])
    parser.add_argument('--plot-objects', nargs='+', choices=tuple(PILOT_SEALS))
    parser.add_argument('--points', type=int, default=13, choices=(13, 25))
    options = parser.parse_args()
    if not options.objects and not options.plot_objects:
        parser.error('Specify pilot objects to scan or previously recorded objects to plot')
    destination = HERE / 'figures' / 'phase_wrap'
    ts = np.round(np.linspace(0, 1.2, options.points), 6).tolist()
    # Open all requested public seals before loading any development labels.
    for identity in options.objects:
        validate_seal(identity)
    destination.mkdir(parents=True, exist_ok=True)
    scans = [run_case(identity, ts, destination) for identity in options.objects]
    if options.plot_objects:
        scans = []
        for identity in options.plot_objects:
            validate_seal(identity)
            scans.append(json.loads((destination / f'{identity}_phase_scan.json').read_text()))
    plot(scans, destination)
    if not all(scan['qualified_coarse_replay'] and all(row['qualified'] for row in scan['rows']) for scan in scans):
        raise SystemExit('Retained incomplete or inconsistent phase-scan evidence')


if __name__ == '__main__':
    main()
