#!/usr/bin/env python3
"""Full-wave pilot of rotated 3:1 dielectric ellipses under paired TE/TM waves."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.special import hankel1, h1vp


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'base_polarization_20261202'))
from analytic_audit import disk_ports
from fine import Fine
from materials import ellipse_radius


K = 2 * np.pi
SCALES = (.025, .05, .08)
ORIENTATIONS = (45, -45, 0, 90)
SOURCE_THETA = np.array([-np.pi / 2, 0.])
RECEIVER_PHI = np.array([0., -np.pi / 2])
PROBE_PHI = np.arange(128) * (2 * np.pi / 128)
RADII = np.array([.39, .55])
MODES = np.arange(-8, 9)
POLARIZATIONS = ('TE', 'TM')
BASE_OUTER_PITCH = 40


class LocalFine(Fine):
    """Preserve the reference FVM and PML with a graded grid near a small target."""

    def __init__(self, semimajor, cells_per_a, outer_pitch, pml_start, pml_width):
        self.k = K
        self.inverse_pitch = cells_per_a / semimajor
        central_step = 1 / self.inverse_pitch
        step = central_step
        positive = list(np.arange(cells_per_a + 4) * step)
        while positive[-1] < pml_start + pml_width:
            step = min(step * 1.12, 1 / outer_pitch)
            positive.append(positive[-1] + step)
        self.axis = np.r_[-np.asarray(positive[1:])[::-1], positive]
        self.x, self.y = np.meshgrid(self.axis, self.axis)
        self.mid = (self.axis[1:] + self.axis[:-1]) / 2
        self.step = np.diff(self.axis)
        self.width = np.r_[self.step[0] / 2, (self.step[1:] + self.step[:-1]) / 2, self.step[-1] / 2]
        self.pml_start, self.pml_width, self.damping = pml_start, pml_width, 8.
        self.stretch_node = self._stretch(self.axis)
        self.stretch_edge = self._stretch(self.mid)
        self.vertex = np.arange(len(self.axis)**2).reshape(len(self.axis), -1)
        self.active = self.vertex[1:-1, 1:-1].ravel()
        pml_area = self.width * self.stretch_node
        self.mass = self.k**2 * np.multiply.outer(pml_area, pml_area).ravel()
        self.vacuum_east = np.multiply.outer(pml_area, 1 / (self.stretch_edge * self.step))
        self.vacuum_north = self.vacuum_east.T
        self.n = len(self.axis)


def material(a, b, angle_degrees, eps_r):
    angle = np.deg2rad(angle_degrees)

    def shape(x, y):
        in_ellipse = ellipse_radius(x, y, 0., 0., a, b, angle) <= 1
        return (1 + (eps_r - 1) * in_ellipse,)

    return shape


def directions(phi):
    return np.column_stack((np.cos(phi), np.sin(phi)))


def tangent(phi):
    return np.column_stack((-np.sin(phi), np.cos(phi)))


def hankel_coefficients(ring_fields):
    """Outgoing scalar coefficients of H_z (TE) or E_z (TM) about the center."""
    fourier = np.fft.fft(ring_fields, axis=1)[:, MODES % len(PROBE_PHI)] / len(PROBE_PHI)
    return fourier / hankel1(MODES[None, :], K * RADII[:, None])[:, :, None]


def far_readout(coefficients, area, keep):
    """Evaluate TE tangential E or TM E_z, divided by k² area i H_0^(1)/4 at infinity."""
    modes = MODES[keep]
    basis = np.exp(1j * (RECEIVER_PHI[:, None] - np.pi / 2) * modes[None, :])
    return np.einsum('rm,ams->ars', basis, coefficients[:, keep]) / (1j * K**2 * area / 4)


def relative_error(result, reference):
    return float(np.linalg.norm(result - reference) / max(np.linalg.norm(reference), 1e-30))


def complex_values(value):
    return np.stack((np.real(value), np.imag(value)), axis=-1).tolist()


def observation_ids(spec):
    kind, a, eps_r, degrees, cp, exterior = spec
    if kind == 'empty':
        eps_r = 1
    stem = f'pmv2d_20261206_{kind}_a{1000*a:03.0f}ml_eps{eps_r:g}_rot{degrees:+03d}_g{cp}_{exterior}'
    return [f'{stem}_{pol}_pw2x2_clean' for pol in POLARIZATIONS]


def case_specs(cells, eps_values, exterior):
    for eps_r in eps_values:
        # The extra contrasts repeat the primary orientations at the middle size.
        scales = SCALES if eps_r == 5 else (.05,)
        orientations = ORIENTATIONS if eps_r == 5 else (45, -45)
        for a in scales:
            for cp in cells:
                for angle in orientations:
                    yield ('ellipse', a, eps_r, angle, cp, 'base')
                if eps_r == 5:
                    for shape in ('disk', 'empty'):
                        yield (shape, a, eps_r, 0, cp, 'base')
        if exterior and eps_r == 5:
            for a in (SCALES[0], SCALES[-1]):
                for angle in (45, -45):
                    yield ('ellipse', a, eps_r, angle, max(cells), 'outer_refined')
                yield ('disk', a, eps_r, 0, max(cells), 'outer_refined')


def run_case(spec, samples):
    kind, a, eps_r, degrees, cp, exterior = spec
    area = np.pi * a**2 / 3
    disk_radius = a / np.sqrt(3)
    shape = {
        'ellipse': material(a, a / 3, degrees, eps_r),
        'disk': material(disk_radius, disk_radius, 0, eps_r),
        'empty': material(a, a / 3, 0, 1),
    }[kind]
    refined = exterior == 'outer_refined'
    ref = LocalFine(a, cp, 58 if refined else BASE_OUTER_PITCH,
                    .99 if refined else .83, .74 if refined else .62)

    contour_xy = RADII[:, None, None] * directions(PROBE_PHI)[None, :, :]
    physical_rx = RADII[:, None, None] * directions(RECEIVER_PHI)[None, :, :]
    rx_tangent = np.tile(tangent(RECEIVER_PHI), (len(RADII), 1))
    ring, physical, coefficients, far, leading, disk_analytic = [], [], [], [], [], []
    timing, audits = [], []
    for pol in POLARIZATIONS:
        _, scattered, stats = ref.solve_case(pol, SOURCE_THETA, shape_fn=shape, samples=samples)
        # The TM point readout interpolates a scalar, including when used to
        # sample the TE scalar H_z for the separate Hankel decomposition.
        scalar = ref.ports('TM', scattered, contour_xy.reshape(-1, 2), None).reshape(
            len(RADII), len(PROBE_PHI), len(SOURCE_THETA)
        )
        observed = ref.ports(pol, scattered, physical_rx.reshape(-1, 2), rx_tangent).reshape(
            len(RADII), len(RECEIVER_PHI), len(SOURCE_THETA)
        )
        scaled = hankel_coefficients(scalar)
        farfield = far_readout(scaled, area, np.ones_like(MODES, dtype=bool))
        leading_farfield = far_readout(scaled, area, np.abs(MODES) == 1 if pol == 'TE' else MODES == 0)

        outgoing_basis = np.exp(1j * RECEIVER_PHI[:, None] * MODES)
        radial = K * RADII[:, None]
        propagators = -1j * h1vp(MODES, radial) if pol == 'TE' else hankel1(MODES, radial)
        reconstructed = np.einsum('rm,am,ams->ars', outgoing_basis, propagators, scaled)
        polar_audit = {
            'finite_radius_reconstruction_abs': float(np.linalg.norm(reconstructed - observed)),
            'deembedded_ring_to_ring_abs': float(np.linalg.norm(farfield[0] - farfield[1])),
            'direct_lu_residual': stats['residual'],
        }
        if kind != 'empty':
            polar_audit['finite_radius_reconstruction_rel'] = relative_error(reconstructed, observed)
            polar_audit['deembedded_ring_to_ring_rel'] = relative_error(farfield[0], farfield[1])
        analytic = np.full_like(observed, np.nan + 1j * np.nan)
        if kind == 'disk':
            analytic = disk_ports(pol, K, physical_rx.reshape(-1, 2), SOURCE_THETA, disk_radius,
                                  eps_r, rx_pol=rx_tangent).reshape(observed.shape)
            polar_audit['disk_analytic_finite_rx_rel'] = relative_error(observed, analytic)
        ring.append(scalar)
        physical.append(observed)
        coefficients.append(scaled)
        far.append(farfield)
        leading.append(leading_farfield)
        disk_analytic.append(analytic)
        timing.append(stats)
        audits.append(polar_audit)
    return {
        'ring': ring, 'physical': physical, 'coefficients': coefficients, 'far': far,
        'leading': leading, 'disk_analytic': disk_analytic,
        'timing': timing, 'audits': audits, 'central_step_lambda': 1 / ref.inverse_pitch,
    }


def odd_results(specs, raw, cells, eps_values):
    index = {spec: i for i, spec in enumerate(specs)}
    result = []
    for eps_r in eps_values:
        for a in (SCALES if eps_r == 5 else (.05,)):
            comparisons = {}
            for cp, mesh in [(cp, 'base') for cp in cells] + [(max(cells), 'outer_refined')]:
                positive = ('ellipse', a, eps_r, 45, cp, mesh)
                if positive not in index:
                    continue
                negative = ('ellipse', a, eps_r, -45, cp, mesh)
                pos, neg = index[positive], index[negative]
                # Ring 0, receive +x (Ey), illuminate -y (Ex). TM uses the
                # same two directions and scalar axial E_z at both ends.
                plus = raw['far'][pos, :, 0, 0, 0]
                minus = raw['far'][neg, :, 0, 0, 0]
                odd = (plus - minus) / 2
                even = (plus + minus) / 2
                leading_odd = (raw['leading'][pos, :, 0, 0, 0] - raw['leading'][neg, :, 0, 0, 0]) / 2
                comparisons[(cp, mesh)] = (odd, even, leading_odd, plus, minus)
            fine_odd, fine_even, fine_leading_odd, fine_plus, fine_minus = comparisons[(max(cells), 'base')]
            coarse_odd = comparisons[(min(cells), 'base')][0]
            chi = eps_r - 1
            static_te_odd = chi / 2 * (1 / (1 + chi / 4) - 1 / (1 + 3 * chi / 4))
            adjoining_grids = []
            for left, right in zip(cells, cells[1:]):
                left_odd = comparisons[(left, 'base')][0]
                right_odd = comparisons[(right, 'base')][0]
                adjoining_grids.append({
                    'cells_per_a': [left, right],
                    'difference_abs_te_tm': abs(left_odd - right_odd).tolist(),
                    'difference_rel_te_tm': (abs(left_odd - right_odd) / abs(right_odd)).tolist(),
                })
            entry = {
                'a_lambda': a, 'ka': K * a, 'eps_r': eps_r, 'static_te_cross_odd': static_te_odd,
                'fine_odd_te_tm': complex_values(fine_odd),
                'fine_even_te_tm': complex_values(fine_even),
                'fine_plus_te_tm': complex_values(fine_plus),
                'fine_minus_te_tm': complex_values(fine_minus),
                'fine_leading_odd_te_tm': complex_values(fine_leading_odd),
                'fine_odd_te_abs': float(abs(fine_odd[0])),
                'fine_odd_tm_abs': float(abs(fine_odd[1])),
                'fine_odd_te_to_tm_magnitude_ratio': float(abs(fine_odd[0]) / abs(fine_odd[1])),
                'coarse_fine_odd_rel_te_tm': (abs(coarse_odd - fine_odd) / abs(fine_odd)).tolist(),
                'coarse_fine_odd_abs_te_tm': abs(coarse_odd - fine_odd).tolist(),
                'successive_odd_grid_differences': adjoining_grids,
            }
            if (max(cells), 'outer_refined') in comparisons:
                refined_odd = comparisons[(max(cells), 'outer_refined')][0]
                entry['refined_exterior_odd_rel_te_tm'] = (abs(refined_odd - fine_odd) / abs(fine_odd)).tolist()
            if eps_r == 5:
                axial = [index[('ellipse', a, eps_r, angle, max(cells), 'base')] for angle in (0, 90)]
                rotated = index[('ellipse', a, eps_r, 45, max(cells), 'base')]
                disc = index[('disk', a, eps_r, 0, max(cells), 'base')]
                empty = index[('empty', a, eps_r, 0, max(cells), 'base')]
                entry.update({
                    'axial_te_absolute_cross_0_90': abs(raw['far'][axial, 0, 0, 0, 0]).tolist(),
                    'axial_te_absolute_cross_dipole_0_90': abs(raw['leading'][axial, 0, 0, 0, 0]).tolist(),
                    'disk_te_absolute_cross_total': float(abs(raw['far'][disc, 0, 0, 0, 0])),
                    'disk_te_absolute_cross_dipole': float(abs(raw['leading'][disc, 0, 0, 0, 0])),
                    'empty_te_tm_absolute_max': abs(raw['far'][empty]).max(axis=(1, 2, 3)).tolist(),
                    'fine_rotated_tm_axial_m0': complex_values(raw['leading'][rotated, 1, 0, 0, 0]),
                })
            result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells-per-a', nargs='+', type=int, default=(14, 24, 38))
    parser.add_argument('--eps-r', nargs='+', type=float, default=[5])
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--skip-exterior-audit', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    increasing = sorted(set(args.cells_per_a)) == list(args.cells_per_a)
    if len(args.cells_per_a) < 2 or min(args.cells_per_a) < 3 or not increasing:
        parser.error('--cells-per-a must give increasing grids, with at least three cells per a')
    if any(eps <= 1 for eps in args.eps_r):
        parser.error('--eps-r must be greater than 1')
    if args.samples < 1:
        parser.error('--samples must be positive')

    specs = list(case_specs(args.cells_per_a, args.eps_r, not args.skip_exterior_audit))
    records = []
    for spec in specs:
        record = run_case(spec, args.samples)
        records.append(record)
        print(spec, [round(item['wall_s'], 3) for item in record['timing']], flush=True)
    raw_keys = ('ring', 'physical', 'coefficients', 'far', 'leading', 'disk_analytic')
    raw = {name: np.asarray([record[name] for record in records]) for name in raw_keys}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    ids = [observation_ids(spec) for spec in specs]
    np.savez_compressed(output / 'pilot_te_observables.npz', **raw, contour_r_lambda=RADII,
                        contour_phi=PROBE_PHI, source_theta=SOURCE_THETA, receiver_phi=RECEIVER_PHI,
                        hankel_modes=MODES, polarization=POLARIZATIONS, observation_id=ids)
    summary = {
        'scope': 'Deterministic 2D full-wave TE and TM FVM pilot, without noise, inversion, or hardware ports.',
        'data_provenance': 'Analytic shapes defined and first simulated in this pilot, with known parameters.',
        'reuse': {
            'operator_id': 'bp2_independent_fvm',
            'reference_observation_ids_not_replayed': [
                'bp2_20261202_ellipse_TE_pw18x36_train12x24_noise05',
                'bp2_20261202_ellipse_TM_pw18x36_train12x24_noise05',
            ],
            'reason': 'Historical ellipse had a=.55 lambda, b=.33 lambda, eps_r=4 and an 18x36 layout.',
        },
        'contract': {
            'source_theta_rad': SOURCE_THETA.tolist(),
            'receiver_phi_rad': RECEIVER_PHI.tolist(),
            'te_incident_E_xy': tangent(SOURCE_THETA).tolist(),
            'te_receive_E_projection_xy': tangent(RECEIVER_PHI).tolist(),
            'primary_entry': 'TE Ey on +x receive ray from TE Ex incident along -y; TM Ez at same directions',
            'units': 'vacuum wavelength, unit incident electric field and normalized magnetic field',
            'semiaxis_ratio': '3:1', 'independent_geometries': 'Three scales of one analytic shape family',
            'continuous_cut_cell_samples': args.samples,
            'local_cells_per_semimajor_axis': list(args.cells_per_a),
            'contour_r_lambda': RADII.tolist(), 'contour_points': len(PROBE_PHI),
            'outer_grids': {'base': [BASE_OUTER_PITCH, .83, .62], 'outer_refined': [58, .99, .74]},
            'outer_grid_tuple': ['maximum step inverse in lambda', 'PML start in lambda', 'PML width in lambda'],
            'far_normalization': 'Remove H0^(1) radial dependence, divide raw outgoing field by i*k^2*A/4',
            'leading_modes': 'TE H_z harmonics m=±1, TM E_z harmonic m=0',
            'array_order': 'case, polarization (TE,TM), radius, receiver or harmonic, source',
            'complex_json_format': '[real,imaginary]',
            'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
        },
        'paired_odd_comparisons': odd_results(specs, raw, args.cells_per_a, args.eps_r),
        'cases': [dict(zip(('kind', 'a_lambda', 'eps_r', 'angle_deg', 'cells_per_a', 'exterior'), spec),
                       observation_id=case_ids,
                       **{name: record[name] for name in ('timing', 'audits', 'central_step_lambda')})
                  for spec, record, case_ids in zip(specs, records, ids, strict=True)],
    }
    (output / 'pilot_te_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
