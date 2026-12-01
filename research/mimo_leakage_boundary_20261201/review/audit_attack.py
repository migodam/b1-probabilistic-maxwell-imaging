"""Independent RLC ambiguity and joint TM refit replay from sealed arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from oracle import close_feedback, disk_model, grid_centers, impedance_from_waves, offdiagonal, simultaneous

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PORTS = 8
REF = 50.
AMPLITUDE = np.sqrt(.001)
THERMAL = 1.2e-6


def analytical_rlc(source):
    data = json.loads(source.read_text())
    space = np.asarray(data['unit_mode'])
    geom = np.outer(space, space)
    total = np.zeros(2)
    rows = []
    rng = np.random.default_rng(1008342)
    for row in data['rows']:
        omega = 2 * np.pi * 1e6 * row['frequency_MHz']
        caps = np.asarray(data['C_F'])
        z_branches = data['oscillator_R_ohm'] - 1j * omega * data['oscillator_L_H'] + 1j / (omega * caps)
        contributions = ((omega * data['mutual_H'])**2 / z_branches)[:, None, None] * geom
        z = (data['feed_R_ohm'] - 1j * omega * data['feed_L_H']) * np.eye(PORTS)
        s_of = lambda matrix: np.eye(PORTS) - 2 * REF * np.linalg.solve(matrix + REF * np.eye(PORTS), np.eye(PORTS))
        s = s_of(z + contributions[0] + contributions[1])
        s_alt = s_of(z + contributions[1] + contributions[0])
        perturb_0 = s_of(z + contributions[0] + contributions[1] * z_branches[1] / (z_branches[1] + 35.))
        perturb_1 = s_of(z + contributions[1] + contributions[0] * z_branches[0] / (z_branches[0] + 35.))
        susceptibility = np.array([np.linalg.norm(offdiagonal(c)) for c in contributions])
        total += susceptibility**2
        distance = []
        for _ in range(12):
            gamma = rng.normal(size=(PORTS, PORTS)) + 1j * rng.normal(size=(PORTS, PORTS))
            gamma += gamma.T.copy()
            gamma *= .97 / np.linalg.norm(gamma, 2)
            distance.append(np.linalg.norm(close_feedback(s, gamma, np.eye(PORTS)) - close_feedback(s_alt, gamma, np.eye(PORTS))))
        rows.append({'frequency_MHz': row['frequency_MHz'], 'port_s_max_difference_after_swap': float(np.max(abs(s-s_alt))),
                     'twelve_random_reciprocal_loads_max_frobenius': float(max(distance)),
                     'calculated_branch_reaction_ohm': susceptibility.tolist(),
                     'archived_branch_reaction_max_error_ohm': float(np.max(abs(susceptibility - row['target_norm_ohm']))),
                     'exterior_intervention_relative_s_difference': float(np.linalg.norm(perturb_0 - perturb_1)),
                     'exterior_intervention_source_deviation': float(np.linalg.norm(perturb_0 - perturb_1) - row['optional_outer_only_35ohm_intervention_matched_S_distance']),
                     'maximum_exposed_s_singular': float(np.linalg.norm(s, 2))})
    ratios = np.sqrt(total[::-1] / total)
    return {'joint_ratios': ratios.tolist(), 'explicit_label_crossing': bool(ratios[0] < 1 < ratios[1]),
            'ratio_source_max_difference': float(np.max(abs(ratios - data['two_band_truth_only_leakage_over_internal']))),
            'rows': rows}


def nominal_holdout(band):
    phase = (band - 400) * .004
    gamma = np.zeros((PORTS, PORTS), complex)
    diagonal = np.arange(3, 8)
    gamma[diagonal, diagonal] = np.array([.25, -.34, .22, .36, -.29]) * np.exp(1j * (phase + .31 * np.arange(5)))
    for j, k, value in ((3, 4, .27), (4, 5, -.20), (5, 6, .22), (6, 7, .25), (3, 7, -.14)):
        gamma[j, k] = gamma[k, j] = value * np.exp(1j * (.3 * (j-k) + phase))
    return gamma


def refit_audit(path, all_loads, read_ports):
    data = json.loads(path.with_suffix('.json').read_text())
    side = data['side']
    bands = data['bands_MHz']
    output = {}
    with np.load(path) as f:
        positions, core, cap = f['positions'], f['public_core'], f['cap']
        n_port = len(positions)
        ext = np.flatnonzero(cap)
        assert data['free_real_coords_each'] == len(ext) + 3 * n_port
        assert data['n_shell_each'] == len(ext)
        load_indices = tuple(range(len(all_loads))) if side == 32 else (0, 17, 30, 36, 40, 45, 51)
        for outcome in ('raw', 'reaction'):
            pair, ratios = [], []
            chosen = f[f'best_{outcome}']
            for h, params in enumerate(np.split(chosen, 2)):
                normalized_shell, rlc = params[:len(ext)], params[len(ext):].reshape(3, n_port)
                resistance = rlc[0] * np.r_[np.full(PORTS, 50.), np.full(n_port - PORTS, 25.)]
                native_cell = (core.copy() if h == 0 else np.zeros_like(core))
                native_cell[ext] += cap[ext] * normalized_shell
                ids = np.flatnonzero(native_cell)
                one = []
                for band in bands:
                    prefix = f'{outcome}_side{h}_f{band}_'
                    freq_ratio = band / 400
                    zrlc = resistance + 140j * (rlc[2] / freq_ratio - rlc[1] * freq_ratio)
                    expected_series = np.r_[zrlc[:PORTS], np.zeros(n_port - PORTS)]
                    feed = 8 + 1j * (12 * (freq_ratio - 1 / freq_ratio) + 2 * np.cos(np.arange(n_port))) + expected_series
                    model = disk_model(native_cell[ids], grid_centers(side)[ids], side, band, positions,
                                       np.full(n_port, np.sqrt(48.)), feed)
                    gamma = np.zeros((n_port, n_port), complex)
                    gamma[PORTS:, PORTS:] = np.diag((zrlc[PORTS:] - REF) / (zrlc[PORTS:] + REF))
                    clean = simultaneous(model, gamma, AMPLITUDE * np.eye(n_port, PORTS))
                    gamma[:PORTS, :PORTS] = nominal_holdout(band)
                    held = simultaneous(model, gamma, AMPLITUDE * np.eye(n_port, 3))
                    replay = []
                    for idx in load_indices:
                        gamma[:PORTS, :PORTS] = all_loads[idx]
                        replay.append(simultaneous(model, gamma, AMPLITUDE * np.eye(n_port)[:, read_ports])['b'][read_ports])
                    matched, observed = clean['b'][:PORTS], held['b'][:3]
                    z = impedance_from_waves(matched / AMPLITUDE)
                    one.append((matched, observed, z, np.array(replay)))
                    ratios.append({
                        'side': h, 'band': band, 'cell_reconstruction_max_error': float(np.max(abs(f[prefix + 'cells'] - native_cell))),
                        'joint_series_max_error_ohm': float(np.max(abs(f[prefix + 'series'] - expected_series))),
                        'matched_error_sqrt_W': float(np.max(abs(f[prefix + 'matched'] - matched))),
                        'coupled_error_sqrt_W': float(np.max(abs(f[prefix + 'held'] - observed))),
                        'extra_load_error_sqrt_W': float(np.max(abs(f[prefix + 'extra'][list(load_indices)] - np.array(replay)))),
                        'wave_reaction_error_ohm': float(np.max(abs(f[prefix + 'Z'] - z))),
                        'energy_error_W': float(max(held['energy_decomposition_max_abs_watts'], clean['energy_decomposition_max_abs_watts'])),
                    })
                pair.append(one)
            diffs = [(a[0]-b[0], a[1]-b[1], offdiagonal(a[2]-b[2])) for a, b in zip(*pair)]
            raw = float(np.sqrt(sum(np.linalg.norm(v)**2 for f_diff in diffs for v in f_diff[:2])))
            reaction = float(np.sqrt(sum(np.linalg.norm(f_diff[2])**2 for f_diff in diffs)))
            extra_difference = [a[3] - b[3] for a, b in zip(*pair)]
            extra_norm = np.sqrt(sum(np.linalg.norm(block)**2 for block in extra_difference))
            all_load_upper = []
            for band, a, b in zip(bands, *pair):
                s0, s1 = a[0] / AMPLITUDE, b[0] / AMPLITUDE
                n0, n1 = np.linalg.norm(s0, 2), np.linalg.norm(s1, 2)
                bound = np.linalg.norm(s0 - s1, 2) / ((1 - n0) * (1 - n1)) if max(n0, n1) < 1 else None
                all_load_upper.append({'band': band, 'matched_spectral_norms': [float(n0), float(n1)],
                                       'joint_error_upper_sqrt_W_per_unit_incident': float(bound) if bound is not None else None})
            output[outcome] = {
                'all_coordinates_in_frozen_bounds': bool(np.min(chosen) >= 0 and np.max(chosen) <= 1),
                'number_of_external_coordinates_per_side': len(ext) + 3 * n_port,
                'extra_loaded_cases_per_material_frequency': len(load_indices),
                'extra_joint_wave_distance_sqrt_W': float(extra_norm),
                'extra_wave_archive_delta_sqrt_W': float(extra_norm - data['best'][outcome]['extra_52_states_both_bands_norm_sqrt_W'])
                                                     if len(load_indices) == len(all_loads) else None,
                'shared_discretization_and_RLC_checked': ratios,
                'joint_raw_replayed_distance_sqrt_W': raw,
                'joint_reaction_replayed_distance_ohm': reaction,
                'joint_raw_archive_delta_sqrt_W': raw - data['best'][outcome]['raw_norm_sqrt_W'],
                'joint_reaction_archive_delta_ohm': reaction - data['best'][outcome]['reaction_norm_ohm'],
                'binary64_upper_for_any_contractive_observed_load': all_load_upper,
                'individual_blocks': [
                    {'band': band, 'channel': name, 'max_complex_difference_sqrt_W': float(np.max(abs(v))),
                     'complex_RMS_over_per_quadrature_thermal_sigma': float(np.sqrt(np.mean(abs(v)**2)) / THERMAL)}
                    for band, block in zip(bands, diffs) for name, v in zip(('matched', 'coupled'), block[:2])],
            }
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('candidates', type=Path, nargs='*')
    parser.add_argument('--output', type=Path, default=HERE / 'attack_audit.json')
    args = parser.parse_args()
    candidates = args.candidates or sorted((STUDY / 'theory' / 'refits').glob('*.npz'))
    audited = {'global_rlc_counterexample': analytical_rlc(STUDY / 'theory' / 'rlc_witness.json')}
    with (threadpool_limits(1),
          np.load(STUDY / 'results' / 'gate1_unanchored' / 'public_protocol.npz') as protocol):
        load, chain = protocol['calibrated'], protocol['chains']
        audited['tm_candidate_arrays'] = {str(p.resolve().relative_to(STUDY)): refit_audit(p, load, chain) for p in candidates}
    args.output.write_text(json.dumps(audited, indent=2, allow_nan=False) + '\n')
