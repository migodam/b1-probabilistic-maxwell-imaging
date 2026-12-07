"""Local design on the already-exposed Port–Maxwell development witness."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, qr, solve, solve_triangular, svd, svdvals


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / '.artifacts/port_branch_inversion_20261206'
OBSERVATION = 'pmb_20261206_vec_dev_00__matched__ood_nonshared'
BASE_STATES = 72  # 2 loads × 36 complex reciprocal entries
ANGLES = {'az155_el49': (155., 49.), 'az333_el-47': (333., -47.),
          'az75_el-58': (75., -58.)}
FREQUENCIES = {'freq_086': 0.86, 'freq_130': 1.30}
REPEAT = 'same_aperture_repeat22'
OLD = 'archived_2loads'
WITH_REPEAT = 'archived_plus_repeat22'
TAU = 2.0
ANCHOR_OPTIONS = {'five_anchors': 4, 'anchors64_counterfactual': 64,
                  'anchors4096_counterfactual': 4096}


def target_chart(z, seed):
    """Deterministic passive fixture template for counterfactual episodes."""
    from pm_core import LFT
    from w3_calibration import _cayley, _lines, _passive_parasitic, _series, _shunt, _swap

    generator = np.random.default_rng(seed)
    n = len(z)
    lines = _lines(generator.uniform(.018, .036, n), generator.uniform(.27, .60, n),
                   generator.uniform(.85, 1.13, n))
    parasitic = _passive_parasitic(n, generator, .056)
    instrument = (_cayley(n) @ _series(_passive_parasitic(n, generator, .034)) @ lines
                  @ _shunt(_passive_parasitic(n, generator, .026)))
    return LFT(instrument @ _swap(n) @ _series(np.linalg.inv(z) + parasitic))


def material_response(grid, frequency, geometry, coefficient):
    """Use the archived open-current Green kernel in any public modal aperture."""
    from pm_core import symmetric
    from pm_models import SPEED, WIDTH, chart, directions
    from operators import Kernel3, Maxwell, incident

    start = perf_counter()
    k = 2 * np.pi * frequency / SPEED
    heading, polar = directions(*geometry)
    kernel = Kernel3(grid, side=WIDTH['vec'], k=k)
    cell = np.prod(np.sinc(k * kernel.h * heading / (2 * np.pi)), axis=1)
    drive = incident(kernel, heading, polar) * np.sqrt(cell)
    multiplier = 0.58 * k**2 * kernel.h**3 / (4 * np.pi)
    model = Maxwell(kernel, drive, multiplier * drive.T)
    basis = chart(kernel.points, 4, WIDTH['vec'])
    delta_z, electric, residual = model.state(basis @ coefficient, tol=8e-8)
    electric = electric.reshape(len(basis), 3, -1)
    product = np.einsum('vdi,vdj->vij', electric, electric).reshape(len(basis), -1)
    derivative = multiplier * (basis.T @ product).reshape(64, *delta_z.shape)
    empty_z = np.eye(len(heading)) * (.84 + .12j)
    empty_z += (.013 + .017j) * (heading @ heading.T)
    timing = dict(seconds=perf_counter() - start, residual=residual, **model.count)
    return empty_z, symmetric(delta_z), derivative, timing


def subset(response, indices):
    return tuple(item[..., indices[:, None], indices] for item in response[:3])


def masked_rows(n, states, mask):
    upper = np.triu_indices(n)
    c = len(upper[0])
    selected = np.flatnonzero(mask[upper])
    indices = (selected + c * np.arange(states)[:, None]).ravel()
    return np.r_[indices, indices + c * states]


def reciprocal_parameters(raw_chart):
    """Convert the exact LFT to symmetric reciprocal coordinates."""
    a, b, c, d = raw_chart.blocks
    q = solve(c, d, check_finite=False)
    right = solve(c, np.eye(len(c)), check_finite=False)
    prefactor = b - a @ q
    scale = np.vdot(prefactor.T, right) / np.vdot(prefactor, prefactor)
    if (np.linalg.norm(right - scale * prefactor.T) > 1e-12 * np.linalg.norm(right)
            or np.linalg.norm(q - q.T) > 1e-12 * np.linalg.norm(q)):
        raise ArithmeticError('The raw LFT left the symmetric reciprocal chart.')
    return a @ right, (q + q.T) / 2, np.sqrt(scale) * prefactor


def raw_calibration_tangent(inputs, q, p):
    """Differentiate A + P(L+Q)^-1 P^T with transpose reciprocity."""
    n = len(q)
    ix, jx = np.triu_indices(n)
    a_delta = np.eye(len(ix))[None, :, :]
    columns = []
    for load in inputs:
        # Independent small solves and explicit products avoid the archive's
        # unstable complex batched einsum path on Accelerate.
        left = solve((load + q).T, p.T, check_finite=False).T
        li, lj = left[ix], left[jx]
        q_delta = -(li[:, ix] * lj[:, jx] + (ix != jx) * li[:, jx] * lj[:, ix])
        eye = np.eye(n)
        p_delta = (eye[ix, :, None] * lj[:, None, :] + eye[jx, :, None] * li[:, None, :])
        columns.append(np.concatenate([a_delta[0], q_delta, p_delta.reshape(len(ix), n * n)], axis=1))
    combined = np.vstack(columns)
    return np.block([[combined.real, -combined.imag], [combined.imag, combined.real]])


def data_block(z, jac, resistance, strengths, raw_chart, loads, sigma, n_anchor, mask):
    """A and B are real row-whitened J_x and J_cal from raw complex waves."""
    from pm_core import active, pack, series_delta

    states = len(strengths)
    result = active(z, jac, raw_chart, np.zeros_like(z), resistance, strengths)
    packed = np.column_stack([pack(np.stack([j[k] for _, j in result])) for k in range(len(jac))])
    inputs = np.array([series_delta(z, resistance, t) for t in strengths])
    _, q, p = reciprocal_parameters(raw_chart)
    target_columns = raw_calibration_tangent(inputs, q, p)
    anchor = raw_calibration_tangent(loads, q, p) / sigma * np.sqrt(n_anchor)
    only = masked_rows(len(z), states, mask)
    return packed[only] / sigma, target_columns[only] / sigma, anchor


def residualize(a, b):
    if b.size == 0:
        return a, 0
    u, s, _ = svd(b, full_matrices=False, check_finite=False, lapack_driver='gesdd')
    rank = int(np.sum(s > s[0] * 1e-12))
    u = u[:, :rank]
    return a - u @ (u.T @ a), rank


def effective(block, variant, repeat=0):
    a, b, anchors = block
    if variant == 'fixed':
        return a * np.sqrt(1 + repeat), 0
    a = a * np.sqrt(1 + repeat)
    b = b * np.sqrt(1 + repeat)
    if variant in ANCHOR_OPTIONS:
        anchors = anchors * np.sqrt(ANCHOR_OPTIONS[variant] / ANCHOR_OPTIONS['five_anchors'])
        return marginalize(a, b, anchors), anchors.shape[1]
    return residualize(a, b)


def held(chart, z0, z, jac, sigma):
    from pm_core import direct, pack

    _, tangent = direct(chart, z0 + z, z0, jac)
    return np.column_stack([pack(item) for item in tangent]) / sigma


def material_mass():
    """Exact continuous mean-square mass for the original tensor-product basis."""
    matrix = (np.diag(np.full(4, 2 / 3))
              + np.diag(np.full(3, 1 / 6), -1) + np.diag(np.full(3, 1 / 6), 1)) / 5
    return np.linalg.cholesky(np.kron(np.kron(matrix, matrix), matrix)).T


def marginalize(a, b, anchors):
    """Eliminate chart nuisance without forming normal-equation inverses."""
    _, r = qr(anchors, mode='economic', check_finite=False)
    propagated = solve_triangular(r.T, b.T, lower=True).T
    covariance = cholesky(np.eye(len(b)) + propagated @ propagated.T, lower=True)
    return solve_triangular(covariance, a, lower=True)


def projection_defect(block, factor, repeat=0):
    """Verify covariance whitening against the joint residual-space projector."""
    a, b, anchors = block
    a = np.vstack((a * np.sqrt(1 + repeat), np.zeros((len(anchors), a.shape[1]))))
    b = np.vstack((b * np.sqrt(1 + repeat), anchors))
    q, _ = qr(b, mode='economic', check_finite=False)
    projected = a - q @ (q.T @ a)
    reference = projected.T @ projected
    return float(np.linalg.norm(factor.T @ factor - reference) / np.linalg.norm(reference))


def information_monotonicity(matrices, names):
    """Measure the smallest information step in every nested sampling experiment."""
    sequence = ('five_anchors', 'anchors64_counterfactual', 'anchors4096_counterfactual', 'fixed')
    floors = {}
    for name in names:
        for left, right in zip(sequence, sequence[1:]):
            a, b = matrices[left + '__' + name], matrices[right + '__' + name]
            gram = b.T @ b
            floors[f'{name}__{left}__{right}'] = float(np.linalg.eigvalsh(gram - a.T @ a)[0]
                                                       / np.linalg.norm(gram, ord=2))
    for variant in sequence:
        a, b = matrices[variant + '__' + OLD], matrices[variant + '__' + WITH_REPEAT]
        gram = b.T @ b
        floors[f'{variant}__repeat22'] = float(np.linalg.eigvalsh(gram - a.T @ a)[0]
                                                / np.linalg.norm(gram, ord=2))
    if min(floors.values()) < -1e-10:
        raise ArithmeticError('Information decreased after adding independent samples.')
    return floors


def build(grid, data):
    sys.path.insert(0, str(ARCHIVE))
    from diagnose import exact_target_frame
    from pm_core import empty_reference
    from pm_models import Physical
    from prepare import get
    from w3_calibration import _patterns

    start = perf_counter()
    packet = get(data / 'legal' / (OBSERVATION + '.npz'))
    # This single exposed witness is the only sealed record opened by design replay.
    with np.load(data / 'sealed' / (OBSERVATION + '.npz'), allow_pickle=False) as dev:
        sealed = {key: dev[key] for key in ('spec', 'condition', 'fit_z_empty', 'fit_z_true')}
    coefficient = np.asarray(json.loads(str(sealed['spec']))['coefficients'])
    sigma = float(packet['sigma'])
    original_geometry = packet['geometry']
    training_geometry = original_geometry[:, :4]
    reference = float(packet['fit_frequency_hz'])
    target = exact_target_frame(packet, sealed)
    base = Physical.from_packet(packet, grid, 'fit')
    delta_z, dz, err = base.value(coefficient, derivative=True)
    exact_z = sealed['fit_z_empty'] + delta_z
    base_block = data_block(exact_z, dz, packet['fit_res'], packet['pair_strengths'], target,
                            packet['fit_loads'], sigma, float(packet['target_avg']),
                            np.ones(exact_z.shape, dtype=bool))
    matrices = {'coefficient': coefficient, 'material_mass': material_mass(),
                'roughness': base.roughness}
    costs = {'fit': dict(residual=err, **base.maxwell.count)}
    for name in ('port', 'freq'):
        scoring_chart, z0, *_ = empty_reference(packet, name)
        model = Physical.from_packet(packet, grid, name)
        delta_z, dz, err = model.value(coefficient, derivative=True)
        matrices['held_' + name] = held(scoring_chart, z0, delta_z, dz, sigma)
        costs['hold_' + name] = dict(residual=err, **model.maxwell.count)

    batches = {OLD: base_block}
    angular_geometry = np.hstack((training_geometry, np.asarray(list(ANGLES.values())).T))
    angular_response = material_response(grid, reference, angular_geometry, coefficient)
    costs['angular_batch'] = angular_response[-1]
    for index, name in enumerate(ANGLES):
        ports = np.r_[np.arange(8), np.arange(8 + 2 * index, 10 + 2 * index)]
        empty_z, delta_z, dz = subset(angular_response, ports)
        z = empty_z + delta_z
        mask = np.ones(z.shape, dtype=bool)
        mask[:8, :8] = False
        batches[name] = data_block(z, dz, np.diag(np.linspace(.82, 1.19, len(z))),
                                   packet['pair_strengths'], target_chart(z, 202612071 + index),
                                   _patterns(len(z)), sigma, 4, mask)
    for index, (name, ratio) in enumerate(FREQUENCIES.items()):
        empty_z, delta_z, dz, elapsed = material_response(grid, ratio * reference,
                                                         training_geometry, coefficient)
        costs[name] = elapsed
        z = empty_z + delta_z
        batches[name] = data_block(z, dz, packet['fit_res'], packet['pair_strengths'],
                                   target_chart(z, 202612074 + index), packet['fit_loads'],
                                   sigma, 4, np.ones(z.shape, dtype=bool))

    ranks, audited = {}, {}
    for variant in ('fixed', *ANCHOR_OPTIONS, 'unanchored'):
        ranks[variant] = {}
        for name, block in list(batches.items()) + [(WITH_REPEAT, base_block)]:
            factor, rank = effective(block, variant, repeat=11 if name == WITH_REPEAT else 0)
            matrices[variant + '__' + name] = factor
            ranks[variant][name] = rank
            if variant == 'five_anchors':
                audited[name] = projection_defect(block, factor, repeat=11 if name == WITH_REPEAT else 0)
                if audited[name] > 1e-10:
                    raise ArithmeticError(f'Projected and marginalized information differ for {name}.')
    monotonicity = information_monotonicity(matrices, [*batches, WITH_REPEAT])
    return matrices, dict(seconds=perf_counter() - start, stages=costs,
                          nuisance_ranks=ranks, relative_information_defect=audited,
                          normalized_information_step_floors=monotonicity)


def decompose(f):
    _, s, v = svd(f, full_matrices=(f.shape[0] < f.shape[1]), check_finite=False)
    rank = int(np.count_nonzero(s > max(1., float(s[0])) * 1e-10))
    return s, v, rank


def gain(f_decomposition, h):
    """Generalized gain via SVD, without squaring an ill-conditioned F."""
    s, v, rank = f_decomposition
    if rank < len(v) and np.linalg.norm(h @ v[rank:].T, ord=2) > np.linalg.norm(h, ord=2) * 1e-9:
        return None
    if rank == 0:
        return 0.
    transfer = (h @ v[:rank].T) / s[:rank]
    return float(svdvals(transfer, check_finite=False)[0])


def positive_spectrum(matrix):
    eigenvalues = np.linalg.eigvalsh(matrix)
    tolerance = max(1., np.max(abs(eigenvalues))) * 1e-10
    return eigenvalues[eigenvalues > tolerance], float(tolerance)


def joint_inertia(port_defect, frequency_defect):
    best_margin = 0.
    best = dict(positive=0, port_weight=0., tolerance=0., positive_eigenvalues=[])
    for port_weight in np.linspace(0., 1., 101):
        defect = port_weight * port_defect + (1. - port_weight) * frequency_defect
        positive, tolerance = positive_spectrum(defect)
        margin = float(positive[0]) if len(positive) else 0.
        if (len(positive), margin) > (best['positive'], best_margin):
            best.update(positive=len(positive), port_weight=float(port_weight), tolerance=tolerance,
                        positive_eigenvalues=positive.tolist())
            best_margin = margin
    return best


def design(matrices, variant):
    hp, hf = matrices['held_port'], matrices['held_freq']
    rms_conversion = np.sqrt(BASE_STATES / (len(hp) / 2))
    key = variant + '__'
    scenarios = []
    names = [*ANGLES, *FREQUENCIES, REPEAT]
    anchor_avg = ANCHOR_OPTIONS.get(variant, 4)
    setup_scans = 5 * (anchor_avg - 4)
    for count in range(len(names) + 1):
        for group in itertools.combinations(names, count):
            base = WITH_REPEAT if REPEAT in group else OLD
            factors = [matrices[key + base]]
            factors.extend(matrices[key + name] for name in group if name != REPEAT)
            matrix = np.vstack(factors)
            factor = decompose(matrix)
            s, _, rank = factor
            port, frequency = gain(factor, hp), gain(factor, hf)
            condition = float(s[0]/s[-1]) if rank == matrix.shape[1] else None
            gains = (port, frequency)
            aggregate = max(gains) if None not in gains else None
            block_scans = sum(22 if name == REPEAT else 5 * anchor_avg + 2 for name in group)
            row = dict(group=group, blocks=count, candidate_real_rows=sum(
                76 if name in ANGLES else 1584 if name == REPEAT else 144 for name in group),
                scans=setup_scans + block_scans,
                rank=rank, condition=condition, singular_values=s.tolist(), port=port,
                frequency=frequency, worst=aggregate,
                port_base_rms=(port * rms_conversion if port is not None else None),
                frequency_base_rms=(frequency * rms_conversion if frequency is not None else None))
            scenarios.append(row)

    base = matrices[key + OLD]
    reference = base.T @ base
    inertia, combined = [], []
    for mode in (1., 2., 3.):
        for conversion, unit in ((1., 'total'), (rms_conversion, 'base-RMS')):
            obstacles = []
            for name, h in (('port', hp), ('freq', hf)):
                defect = (h * (conversion / mode)).T @ (h * (conversion / mode)) - reference
                obstacles.append(defect)
                positive, tolerance = positive_spectrum(defect)
                inertia.append(dict(tau=mode, target=name, unit=unit,
                                    positive=len(positive), tolerance=tolerance,
                                    positive_eigenvalues=positive.tolist()))
            combined.append(dict(tau=mode, unit=unit, **joint_inertia(*obstacles)))
    return dict(scenarios=scenarios, inertia_lower_bounds=inertia,
                joint_inertia_lower_bounds=combined)


def prior(matrices):
    f = matrices['five_anchors__' + OLD]
    h = np.vstack((matrices['held_port'], matrices['held_freq']))
    roughness = matrices['roughness']
    n = f.shape[1]
    prior_options = {'none': np.zeros((0, n)), 'archived': np.vstack((.45 * roughness, .12 * np.eye(n)))}
    defect = h.T @ h / TAU**2 - f.T @ f
    eig, axes = np.linalg.eigh(defect)
    prior_options['isotropic_at_joint_gate'] = np.sqrt(max(eig[-1], 0.)) * np.eye(n)
    keep = eig > max(1., max(abs(eig))) * 1e-12
    prior_options['positive_deficit_at_joint_gate'] = np.sqrt(eig[keep, None]) * axes[:, keep].T
    result = {}
    for name, operator in prior_options.items():
        conditioned = np.vstack((f, operator))
        result[name] = dict(gamma_joint=gain(decompose(conditioned), h),
                            trace=float(np.sum(operator**2)), penalty_rank=int(np.linalg.matrix_rank(operator)) if len(operator) else 0,
                            material_prior_force=float(np.linalg.norm(operator @ matrices['coefficient'])))
    return result


def reproduce_baseline(matrices):
    f = matrices['fixed__' + OLD]
    hp = matrices['held_port']
    s, v, _ = decompose(f)
    weak = v[-12:].T
    _, _, weak_v = svd(hp @ weak, full_matrices=False, check_finite=False)
    direction = weak @ weak_v[0]
    return dict(relative_sigma_min=float(s[-1]/s[0]),
                selected_direction_gain=float(np.linalg.norm(hp @ direction)/np.linalg.norm(f @ direction)),
                fit_norm_per_coeff_unit=float(np.linalg.norm(f @ direction)),
                port_norm_per_coeff_unit=float(np.linalg.norm(hp @ direction)))


def physical_subspaces(matrices):
    """Predeclared smooth chart tangents at the one exposed in-chart specimen."""
    coordinate = (np.arange(4) + 1) / 5 - .5 - .07
    dx = np.stack(np.meshgrid(coordinate, coordinate, coordinate, indexing='ij'), axis=-1).reshape(-1, 3)
    coefficient = matrices['coefficient'][:, None]
    spherical = np.column_stack((np.ones(len(dx)), dx, np.sum(dx**2, axis=1)))
    mass = matrices['material_mass']
    tangent = {'spherical_gaussian5': spherical}
    for degree in (2, 3):
        exponents = [p for p in itertools.product(range(degree + 1), repeat=3) if sum(p) <= degree]
        name = 'ellipsoidal_gaussian10' if degree == 2 else 'cubic_log_gaussian20'
        tangent[name] = np.column_stack([np.prod(dx**p, axis=1) for p in exponents])
    return {name: solve_triangular(mass, np.linalg.qr(mass @ (coefficient * matrix))[0])
            for name, matrix in tangent.items()}


def best_summary(scenarios):
    """Record exact finite-library optima without replicating all spectra."""
    best_at_budget = []
    for k in range(max(row['blocks'] for row in scenarios) + 1):
        choices = [row for row in scenarios if row['blocks'] == k]
        best = min(choices, key=finite_or)
        best_at_budget.append({key: best[key] for key in ('group', 'rank', 'condition', 'scans',
                              'port', 'frequency', 'worst', 'port_base_rms', 'frequency_base_rms')})
    total = next((row for row in best_at_budget if finite_or(row) <= TAU), None)
    rms = next((row for row in best_at_budget if None not in (row['port_base_rms'], row['frequency_base_rms']) and
                max(row['port_base_rms'], row['frequency_base_rms']) <= TAU), None)
    return dict(best_at_each_budget=best_at_budget, minimum_total_gate=total, minimum_base_rms_gate=rms)


def dispersion_charts(matrices):
    """Tangent for chi(omega)=chi_0+log(omega/omega_0)*chi_s at chi_s=0."""
    for common in (True, False):
        chart = {}
        for key, value in matrices.items():
            if key.startswith(('held_', 'five_anchors__')):
                block = key.split('__')[-1]
                ratio = 1.13 if block == 'held_freq' else FREQUENCIES.get(block, 1.)
                slope = value @ matrices['coefficient'][:, None] if common else value
                chart[key] = np.hstack((value, np.log(ratio) * slope))
        name = 'one_shared_relative_slope' if common else '64_independent_spline_slopes'
        yield name, chart


def analyze(matrices):
    restricted = {}
    for name, tangent in physical_subspaces(matrices).items():
        projected = {key: value @ tangent for key, value in matrices.items() if '__' in key or key.startswith('held_')}
        restricted[name] = {key: best_summary(design(projected, key)['scenarios'])
                            for key in ('fixed', *ANCHOR_OPTIONS)}
    return dict(reproduced_historical_direction=reproduce_baseline(matrices),
                port_and_freq_each_complex_entries=int(len(matrices['held_port']) / 2),
                base_fit_complex_entries=BASE_STATES,
                designs={key: design(matrices, key) for key in ('fixed', 'five_anchors', 'unanchored')},
                calibration_averaging_counterfactual={key: best_summary(design(matrices, key)['scenarios'])
                                                       for key in ANCHOR_OPTIONS if key != 'five_anchors'},
                smooth_model_tangent_counterfactual=restricted,
                dispersion_stress={name: best_summary(design(chart, 'five_anchors')['scenarios'])
                                   for name, chart in dispersion_charts(matrices)},
                control_prior=prior(matrices))


def finite_or(row):
    return float('inf') if row['worst'] is None else row['worst']


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def write_csv(summary, path):
    fields = ('grid', 'variant', 'group', 'blocks', 'scans', 'candidate_real_rows', 'rank', 'condition', 'port',
              'frequency', 'port_base_rms', 'frequency_base_rms')
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
        writer.writeheader()
        for grid, result in summary['grids'].items():
            for variant, design_result in result['designs'].items():
                for row in design_result['scenarios']:
                    writer.writerow(dict(row, grid=grid, variant=variant, group=' + '.join(row['group'])))


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), layout='constrained')
    colors = ['#253f6d', '#d18929', '#218878', '#b63655', '#6153a7', '#7b8a3b', '#525252']
    for i, (grid, details) in enumerate(summary['grids'].items()):
        panel = details['designs']['five_anchors']['scenarios']
        singles = sorted((row for row in panel if row['blocks'] <= 1),
                         key=lambda row: (row['blocks'], *row['group']))
        ordered = sorted(panel, key=finite_or)
        best_by_count = [min((r for r in panel if r['blocks'] == count), key=finite_or)
                         for count in range(1, 5)]
        best = next((r for r in panel if finite_or(r) <= TAU), ordered[0])
        for row, color in zip(singles, colors):
            label = '+'.join(row['group']) or 'archived 2 loads'
            singular_scale = singles[0]['singular_values'][0]
            axes[i, 0].semilogy(np.arange(1, 65), np.asarray(row['singular_values'])/singular_scale,
                                color=color, lw=1.15, label=label)
        if best['blocks'] > 1:
            axes[i, 0].semilogy(np.arange(1, 65), np.asarray(best['singular_values'])/singular_scale,
                                color='#000000', ls='--', lw=1.7, label=f'gate/best: {best["blocks"]} blocks')
        axes[i, 0].set(title=f'{grid}³ grid · five-anchor conditional singular spectrum',
                       xlabel='Material mode', ylabel='Singular value / baseline maximum')
        labels = ['Archived', *[r['group'][0] for r in singles[1:]],
                  *[f'Best {r["blocks"]} blocks' for r in best_by_count[1:]]]
        plotted = singles + best_by_count[1:]
        x = np.arange(len(labels))
        axes[i, 1].semilogy(x, [r['port'] for r in plotted], 'o-', color='#253f6d', label='held angle')
        axes[i, 1].semilogy(x, [r['frequency'] for r in plotted], 's-', color='#d18929', label='held frequency')
        axes[i, 1].axhline(TAU, color='#636363', ls='--', lw=1, label='total-vector target = 2')
        axes[i, 1].set_xticks(x, labels, rotation=25, ha='right', fontsize=8)
        axes[i, 1].set(title=f'{grid}³ grid · exact worst-direction extrapolation', ylabel='Amplification (total norm)')
        for axis in axes[i]:
            axis.grid(True, alpha=0.2)
            axis.legend(frameon=False, fontsize=7)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-data', type=Path, default=ARCHIVE / 'data')
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--replay', action='store_true', help='use saved projected Jacobian factors')
    parser.add_argument('--grids', type=int, nargs='+', default=[7, 16])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = dict(case=OBSERVATION, grids={}, costs={}, angles_deg=ANGLES,
                   frequency_ratios=FREQUENCIES, equal_scan_count=22)
    if args.replay and (args.output / 'oed_design.json').exists():
        summary['costs'] = json.loads((args.output / 'oed_design.json').read_text()).get('costs', {})
    for grid in args.grids:
        path = args.output / f'oed_grid{grid}_tangents.npz'
        if args.replay:
            matrices = read_npz(path)
        else:
            matrices, costs = build(grid, args.archive_data)
            summary['costs'][str(grid)] = costs
            np.savez_compressed(path, **matrices)
        summary['grids'][str(grid)] = analyze(matrices)
        fixed = summary['grids'][str(grid)]['reproduced_historical_direction']
        print(grid, fixed, flush=True)
    (args.output / 'oed_design.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    write_csv(summary, args.output / 'oed_design.csv')
    if len(args.grids) == 2:
        render(summary, args.output / 'oed_design.png')


if __name__ == '__main__':
    main()
