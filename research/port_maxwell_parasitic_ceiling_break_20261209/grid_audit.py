"""Offline refinement and holdout check. Run separately from all inversions."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import design
from forward import build
from network import cable, load, upper, z_to_s


HERE = Path(__file__).resolve().parent
CASES = (-1, 0, 2, 5)
EXTRA = {'te': 40, '3d': 11}


def rms(a):
    return float(np.sqrt(np.mean(np.abs(a)**2)))


def port_impedances(kind, meta, n):
    """At 1.0, leave the extra station open to recover the training Z block."""
    impedance, residuals = {}, []
    for key, frequency, hold in [('h1', meta['frequency'], True), ('h2', meta['h2_frequency'], False)]:
        model = build(kind, frequency, fine=n, holdout=hold)
        archive = {}
        for case in (None, *CASES):
            material = np.zeros(model.shape) if case is None else design.material(model, case)
            z, _ = model.forward(material, audit=True)
            archive[case] = z
            residuals.append({
                'view': key, 'case': case, 'state_residual': model.last_audit['relative_state_residual'],
                'relative_reciprocity': model.last_audit['relative_reciprocity_error'],
                'minimum_resistance': model.last_audit['minimum_resistance_normalized_50ohm'],
                's_max_singular': float(np.linalg.norm(z_to_s(z)[0], 2)),
            })
        if hold:
            nfit = meta['n_ports']
            distances = np.linalg.norm(model.port_sites[nfit:, None] - model.port_sites[None, :nfit], axis=-1)
            nearest_original_station = float(distances.min())
            impedance['full'] = {case: z[:nfit, :nfit] for case, z in archive.items()}
        impedance[key] = archive
        del model
        gc.collect()
    return impedance, residuals, nearest_original_station


def readouts(z_by_view, legal, sealed, case):
    sf = z_to_s(z_by_view['full'])[0]
    sh1 = z_to_s(z_by_view['h1'])[0]
    sh2 = z_to_s(z_by_view['h2'])[0]
    rows, cols = sealed['h1_obs_indices']
    active, gamma = sealed['h2_active'], sealed['h2_gamma']
    values = {'full': upper(sf), 'h1': sh1[rows, cols], 'h2': load(sh2, active, gamma)[0]}
    for p in (2, 4):
        active = legal[f'p{p}_active']
        code = legal[f'p{p}_code'][:30]
        # For the development specimen use the nominal hardware. For the three
        # scored targets use their observed, fixed board and true cable offline.
        factors = sealed[f'p{p}_tolerance'][case] if case >= 0 else None
        tracking = sealed[f'p{p}_cable'][case] if case >= 0 else np.zeros(p)
        gamma = design.loads(code, tolerance=factors)
        wave = load(sf, active, gamma)[0]
        values[f'p{p}_k30_raw'] = upper(cable(wave, tracking))
    return values


def compare(lower, higher, legal, sealed, meta):
    rows = []
    sigma = {'h1': design.HOLDOUT_SIGMA, 'h2': design.HOLDOUT_SIGMA,
             'full': meta['conditions']['full_s65']['thermal_sigma']}
    for p in (2, 4):
        sigma[f'p{p}_k30_raw'] = meta['conditions'][f'p{p}_k30']['thermal_sigma']
    for case in CASES:
        zl = {k: lower[k][case] for k in lower}
        zh = {k: higher[k][case] for k in higher}
        zb = {k: higher[k][None] for k in higher}
        corrected = {k: zl[k] + zb[k] - lower[k][None] for k in lower}
        ref, blank, raw, calibrated = (readouts(z, legal, sealed, case) for z in (zh, zb, zl, corrected))
        for view, target in ref.items():
            signal = rms(target-blank[view])
            noise = np.sqrt(2)*sigma[view]
            result = {'case': case, 'view': view, 'target_signal_rms': signal, 'complex_noise_rms': noise}
            for label, approx in [('uncorrected', raw), ('blank_corrected', calibrated)]:
                error = rms(target-approx[view])
                result.update({label+'_rms': error, label+'_over_signal': error/signal,
                               label+'_over_noise': error/noise})
            rows.append(result)
    return rows


def study(kind, root):
    meta = json.loads((root/f'acquisition_{kind}.json').read_text())
    meshes = [meta['coarse'], meta['fine'], EXTRA[kind]]
    with np.load(root/f'legal_{kind}.npz') as legal, np.load(root/f'sealed_{kind}.npz') as sealed:
        fit = {tuple(row) for row in legal['p4_code']}
        blank = {tuple(row) for row in legal['p4_code_blank']}
        held = {tuple(row) for row in sealed['h2_code']}
        hidden, source = sealed['h1_obs_indices']
        n = meta['n_ports']
        checks = {
            'H1_receiver_indices': np.unique(hidden).tolist(),
            'H1_source_indices': np.unique(source).tolist(),
            'H1_receiver_outside_fit': bool(np.min(hidden) >= n),
            'H2_unique_code_count': len(held),
            'H2_overlap_60_target_codes': len(held & fit),
            'H2_overlap_6_blank_codes': len(held & blank),
            'H2_precise_vs_fit_frequency_ratio': meta['h2_frequency']/meta['frequency'],
            'H2_gamma_replay_max_abs': float(np.abs(sealed['h2_gamma'] -
                       design.loads(sealed['h2_code'], frequency=meta['h2_frequency'])).max()),
            'legal_npz_sealed_key_overlap': sorted(set(legal.files)&set(sealed.files)),
            'legal_npz_shape_of_ideal_train_target_data': list(legal['full_s65_raw'].shape),
        }
        out = {'mesh_ladder': meshes, 'checks': checks, 'state_audits': {}, 'pairs': {}}
        prev = None
        for number in meshes:
            data, audit, station = port_impedances(kind, meta, number)
            out['state_audits'][number] = audit
            checks['H1_min_distance_to_training_sites_wavelength_units'] = station
            if number == meta['fine']:
                parity = {}
                for case in CASES[1:]:
                    z = {k: data[k][case] for k in data}
                    observed = readouts(z, legal, sealed, case)
                    saved = {'full': upper(sealed['s_train_clean'][case]), 'h1': sealed['h1_clean'][case],
                             'h2': sealed['h2_clean'][case]}
                    for p in (2, 4):
                        label = f'p{p}_k30'
                        saved[label+'_raw'] = upper(sealed[label+'_before_noise'][case])
                    parity[case] = {k: float(np.abs(observed[k]-v).max()) for k, v in saved.items()}
                checks['nominal_reconstruction_max_absolute_each'] = parity
            if prev is not None:
                out['pairs'][f'{prev_number}_{number}'] = compare(prev, data, legal, sealed, meta)
            prev, prev_number = data, number
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence', type=Path, default=HERE/'evidence')
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        rows = {kind: study(kind, args.evidence) for kind in ('te', '3d')}
    output = {'case_indices': CASES, 'development_index': -1,
              'noise_convention': 'per-entry complex RMS equals sqrt(2) times real-component sigma',
              'calibration': 'add the higher-minus-lower empty Z to lower Z before loading and Cayley',
              'studies': rows}
    path = args.evidence/'grid_audit.json'
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
