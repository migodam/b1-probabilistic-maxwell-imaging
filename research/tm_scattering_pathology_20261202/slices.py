"""Offline 32² full-wave and fixed-stage CIE objective slices."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy import linalg
from scipy.optimize import brentq

from baselines import cie_residual_and_derivative, cie_weight


CASES = ('weak_dual', 'austria', 'strong_weak', 'closed_shell', 'open_cavity', 'graded_core')
APERTURES = ('full', 'half')
METHODS = ('tsom', 'csi', 'cie_hard', 'cie_soft', 'dbim')
CIE_METHODS = ('cie_hard', 'cie_soft')
FEATURE_CASES = ('strong_weak', 'closed_shell')
STEP = 200
SAMPLE_COLUMNS = ('case', 'aperture', 'path', 'endpoint_method', 'objective', 'alpha',
                  'value', 'derivative', 'data_term', 'state_term', 'stationarity', 'sample_type',
                  'physical_state_relative_defect', 'max_material', 'inside_online_box')
EXTREMUM_COLUMNS = ('case', 'aperture', 'path', 'endpoint_method', 'objective', 'kind', 'alpha',
                    'value', 'derivative', 'bracket_left', 'bracket_right', 'probe_left',
                    'probe_right', 'derivative_left', 'derivative_right', 'secant_left',
                    'secant_right', 'sign_reversal_verified', 'inside_online_box')
CANDIDATE_COLUMNS = ('case', 'aperture', 'method', 'step', 'support_relative_l2',
                     'normalized_prominence', 'phi', 'failed', 'selected')


def norm2(values):
    return float(np.vdot(values, values).real)


def apply(operator, values):
    return operator(values) if callable(operator) else operator @ values


def read_array(path, key):
    with np.load(path, allow_pickle=False) as arrays:
        return np.asarray(arrays[key]).copy()


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix('.tmp')
    with draft.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draft.replace(path)


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix('.tmp')
    draft.write_text(json.dumps(values, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    draft.replace(path)


def terminal_candidates(model, observations, private_path, run_paths, case, aperture):
    with np.load(private_path, allow_pickle=False) as private:
        truth = private['chi_true'].reshape(-1)
        support = private['support_fraction'].reshape(-1)
        if case in FEATURE_CASES:
            feature = private['feature_fraction'].reshape(-1)
            annulus = private['annulus_fraction'].reshape(-1)

    def mean(values, weights):
        return float(weights @ values / weights.sum())

    rows, materials = [], {}
    for method in METHODS:
        trajectory = read_array(run_paths[method], 'chi')
        if trajectory.shape[0] <= STEP:
            raise ValueError(f'{run_paths[method]} has no material at step {STEP}')
        material = trajectory[STEP].reshape(-1)
        score = float(np.sqrt((support @ (material - truth)**2) / (support @ truth**2)))
        prominence = None
        failed = score >= 0.50
        if case in FEATURE_CASES:
            contrast = mean(truth, feature) - mean(truth, annulus)
            if abs(contrast) < 1e-12 or not np.isfinite(contrast):
                raise ValueError(f'No usable signed truth feature for {case}')
            prominence = (mean(material, feature) - mean(material, annulus)) / contrast
            failed |= prominence < 0.25
        prediction, _, _ = model.forward(material)
        phi = norm2(prediction - observations) / norm2(observations)
        rows.append(dict(case=case, aperture=aperture, method=method, step=STEP,
                         support_relative_l2=score, normalized_prominence=prominence,
                         phi=phi, failed=bool(failed), selected=False))
        materials[method] = material
    selected = min((row for row in rows if row['failed']), key=lambda row: row['phi'], default=None)
    if selected is None:
        return rows, None, None
    selected['selected'] = True
    return rows, selected['method'], materials[selected['method']]


class PhysicalObjective:
    def __init__(self, model, observations):
        self.model = model
        self.observations = observations
        self.scale = norm2(observations)
        self.incident_norm = float(np.linalg.norm(model.incident))

    def __call__(self, material, direction):
        prediction, current, field = self.model.forward(material)
        tangent = self.model.forward_tangent(material, direction, field=field)
        residual = prediction - self.observations
        value = norm2(residual) / self.scale
        derivative = float(2 * np.vdot(residual, tangent).real / self.scale)
        defect = np.linalg.norm(field - self.model.incident - apply(self.model.G, current)) / self.incident_norm
        return value, derivative, value, None, None, float(defect)


def check_weights(saved, reference, name, path):
    saved = np.broadcast_to(np.squeeze(saved), reference.shape)
    if not np.allclose(saved, reference, rtol=1e-8, atol=0):
        delta = float(np.max(np.abs(saved / reference - 1)))
        raise ValueError(f'{path}: {name} disagrees with its native inverse-squared norm by {delta:.3g}')
    return saved


class CIEProfile:
    def __init__(self, model, observations, run_path):
        with np.load(run_path, allow_pickle=False) as run:
            self.beta = float(run['cie_beta'].item())
            basis = run['cie_basis']
            self.offset = run['cie_offset']
            self.data_weights = check_weights(run['cie_eta_data'],
                                              1 / np.sum(abs(observations)**2, axis=0),
                                              'cie_eta_data', run_path)
            self.state_weights = check_weights(run['cie_eta_state'],
                                               1 / np.sum(abs(model.incident)**2, axis=0),
                                               'cie_eta_state', run_path)

        # Preserve the affine current set using an orthonormal spanning basis.
        orthogonal, singular_values, _ = linalg.svd(basis, full_matrices=False, check_finite=False)
        threshold = np.finfo(float).eps * max(basis.shape) * singular_values[0]
        self.basis = orthogonal[:, singular_values > threshold]
        self.green_basis = apply(model.G, self.basis)
        self.base_field = model.incident + apply(model.G, self.offset)
        self.data_basis = apply(model.port, self.basis)
        self.data_rhs = observations - apply(model.port, self.offset)
        self.data_gram_rhs = self.data_basis.conj().T
        self.weight_ratios = self.data_weights / self.state_weights
        self.unique_ratios, self.ratio_groups = np.unique(self.weight_ratios, return_inverse=True)
        self.n_columns = basis.shape[1]
        self.fallback_count = 0

    def solve_coefficients(self, state_basis, state_rhs):
        # Eliminate the state normal matrix once, then add each source's receiver update.
        state_adjoint = state_basis.conj().T
        state_gram = state_adjoint @ state_basis
        try:
            factor = linalg.cho_factor(state_gram, lower=True, check_finite=False)
            combined_rhs = np.column_stack((state_adjoint @ state_rhs, self.data_gram_rhs))
            solved = linalg.cho_solve(factor, combined_rhs, check_finite=False)
            n_sources = self.data_rhs.shape[1]
            coeffs = solved[:, :n_sources].copy()
            inverse_data_adjoint = solved[:, n_sources:]
            receiver_gram = self.data_basis @ inverse_data_adjoint
            receiver_gram = (receiver_gram + receiver_gram.conj().T) / 2
            residual = self.data_rhs - self.data_basis @ coeffs
            identity = np.eye(receiver_gram.shape[0])
            for group, ratio in enumerate(self.unique_ratios):
                choose = self.ratio_groups == group
                receiver_factor = linalg.cho_factor(receiver_gram + identity / ratio,
                                                     check_finite=False)
                update = linalg.cho_solve(receiver_factor, residual[:, choose], check_finite=False)
                coeffs[:, choose] += inverse_data_adjoint @ update
        except linalg.LinAlgError:
            return self.direct_lstsq(state_basis, state_rhs)
        return coeffs

    def direct_lstsq(self, state_basis, state_rhs):
        self.fallback_count += 1
        coefficients = np.empty((state_basis.shape[1], state_rhs.shape[1]), complex)
        for group, ratio in enumerate(self.unique_ratios):
            choose = self.ratio_groups == group
            scale = np.sqrt(ratio)
            matrix = np.vstack((state_basis, scale * self.data_basis))
            rhs = np.vstack((state_rhs[:, choose], scale * self.data_rhs[:, choose]))
            coefficients[:, choose] = linalg.lstsq(matrix, rhs, check_finite=False)[0]
        return coefficients

    def __call__(self, material, direction):
        material = material[:, None]
        if np.any(1 + self.beta * material <= 0):
            raise ValueError('CIE material is outside its pole-free branch')
        multiplier = cie_weight(material, self.beta)
        state_basis = multiplier * (self.basis - material * self.green_basis)
        state_rhs = multiplier * (material * self.base_field - self.offset)
        normal_scale = (np.linalg.norm(state_basis) * np.linalg.norm(state_rhs)
                        + np.linalg.norm(self.data_basis) * np.linalg.norm(self.data_rhs * self.weight_ratios))

        def residuals(coefficients):
            data = self.data_basis @ coefficients - self.data_rhs
            state = state_basis @ coefficients - state_rhs
            normal = state_basis.conj().T @ state + self.data_gram_rhs @ (data * self.weight_ratios)
            stationarity = float(np.linalg.norm(normal) / max(normal_scale, 1e-300))
            return data, state, stationarity

        coeffs = self.solve_coefficients(state_basis, state_rhs)
        data_residual, state_residual, stationarity = residuals(coeffs)
        if stationarity > 1e-9:
            coeffs = self.direct_lstsq(state_basis, state_rhs)
            data_residual, state_residual, stationarity = residuals(coeffs)
            if stationarity > 1e-9:
                raise ArithmeticError(f'CIE least-squares normal residual {stationarity:.3g}')

        current = self.offset + self.basis @ coeffs
        field = self.base_field + self.green_basis @ coeffs
        _, partial_state_derivative = cie_residual_and_derivative(material[:, 0], current, field, self.beta)
        state_derivative = partial_state_derivative * direction[:, None]
        data_term = float(0.5 * np.sum(abs(data_residual)**2 * self.data_weights))
        state_term = float(0.5 * np.sum(abs(state_residual)**2 * self.state_weights))
        derivative = float(np.vdot(state_residual, state_derivative * self.state_weights).real)
        return data_term + state_term, derivative, data_term, state_term, stationarity, None


def curve(objective, base, direction, upper, n_samples, identifiers):
    cache = {}

    def evaluate(alpha):
        if alpha not in cache:
            output = objective(base + alpha * direction, direction)
            if not all(value is None or np.isfinite(value) for value in output):
                raise ArithmeticError(f'{identifiers} produced an invalid evaluation at {alpha}')
            cache[alpha] = output
        return cache[alpha]

    def inside_online_box(alpha):
        material = base + alpha * direction
        return bool(material.min() >= -1e-12 and material.max() <= 6 + 1e-12)

    grid = np.linspace(0, upper, n_samples)
    for point in grid:
        evaluate(point)
    labels = dict.fromkeys(grid, 'grid')
    derivative_scale = max(abs(evaluate(point)[1]) for point in grid)
    zero = max(derivative_scale * 1e-12, 1e-15)
    signed_grid = [point for point in grid if abs(evaluate(point)[1]) > zero]
    extrema = []
    for left, right in zip(signed_grid, signed_grid[1:]):
        slope_left, slope_right = evaluate(left)[1], evaluate(right)[1]
        if np.sign(slope_left) == np.sign(slope_right):
            continue
        root = brentq(lambda point: evaluate(point)[1], left, right, xtol=1e-10)
        labels[root] = 'stationary_refinement'
        # Probe inside the original bracket to verify the refined sign crossing in value and derivative.
        span = min(root - left, right - root)
        probe_distance = min(0.25 * span, 1e-3)
        probe_left, probe_right = root - probe_distance, root + probe_distance
        value, derivative, *_ = evaluate(root)
        value_left, derivative_left, *_ = evaluate(probe_left)
        value_right, derivative_right, *_ = evaluate(probe_right)
        secant_left = (value - value_left) / probe_distance
        secant_right = (value_right - value) / probe_distance
        verified = (np.sign(slope_left) == np.sign(derivative_left) == np.sign(secant_left)
                    and np.sign(slope_right) == np.sign(derivative_right) == np.sign(secant_right))
        extrema.append(dict(**identifiers, kind='min' if slope_left < 0 else 'max', alpha=root,
                            value=value, derivative=derivative, bracket_left=left, bracket_right=right,
                            probe_left=probe_left, probe_right=probe_right, derivative_left=derivative_left,
                            derivative_right=derivative_right, secant_left=secant_left,
                            secant_right=secant_right, sign_reversal_verified=bool(verified),
                            inside_online_box=inside_online_box(root)))

    check_at = 0.371 * upper
    check_width = 1e-5 * upper
    plus = evaluate(check_at + check_width)[0] - evaluate(check_at - check_width)[0]
    outer = evaluate(check_at + 2 * check_width)[0] - evaluate(check_at - 2 * check_width)[0]
    finite_difference = (8 * plus - outer) / (12 * check_width)
    analytic = evaluate(check_at)[1]
    check_error = abs(finite_difference - analytic)
    check_tolerance = 2e-7 * max(1, abs(analytic))
    if check_error > check_tolerance:
        raise ArithmeticError(f'{identifiers}: analytic/finite-difference disagreement {check_error:.3g}')
    rows = []
    for point, sample_type in sorted(labels.items()):
        value, derivative, data_term, state_term, stationarity, state_defect = evaluate(point)
        rows.append(dict(**identifiers, alpha=float(point), value=value, derivative=derivative,
                         data_term=data_term, state_term=state_term, stationarity=stationarity,
                         sample_type=sample_type, physical_state_relative_defect=state_defect,
                         max_material=float(np.max(base + point * direction)),
                         inside_online_box=inside_online_box(point)))
    summary = dict(**identifiers, endpoint_left=rows[0]['value'], endpoint_right=rows[-1]['value'],
                   endpoint_derivative_left=rows[0]['derivative'], endpoint_derivative_right=rows[-1]['derivative'],
                   minimum_sample_value=min(row['value'] for row in rows),
                   minimum_sample_alpha=min(rows, key=lambda row: row['value'])['alpha'],
                   calls=len(cache), grid_count=n_samples, sign_zero_threshold=zero,
                   max_inner_stationarity=max((entry[-2] or 0) for entry in cache.values()),
                   max_physical_state_relative_defect=max((entry[-1] or 0) for entry in cache.values()),
                   derivative_check=dict(alpha=check_at, analytical=analytic, finite_difference=finite_difference,
                                         absolute_error=check_error, absolute_tolerance=check_tolerance))
    return rows, extrema, summary


def study_observation(arguments):
    from physics import load_model

    case, aperture, data_root, runs_root, n_samples, physical_samples, mode = arguments
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    identifier = f'{case}__{aperture}'
    public_path = data_root / 'public' / f'{identifier}.npz'
    private_path = data_root / 'private' / f'{case}.npz'
    run_paths = {method: runs_root / f'{identifier}__{method}.npz' for method in METHODS}
    truth = read_array(private_path, 'chi_true').reshape(-1)
    model = load_model(public_path)
    observations = read_array(public_path, 'Y')
    paths = [('radial', np.zeros_like(truth), truth, 1.5)]
    objectives = [('physical', PhysicalObjective(model, observations))]
    candidates, endpoint_method = [], None
    if mode == 'all':
        candidates, endpoint_method, false_material = terminal_candidates(
            model, observations, private_path, run_paths, case, aperture)
        if false_material is not None:
            paths.append(('chord', truth, false_material - truth, 1.0))
        hard, soft = [CIEProfile(model, observations, run_paths[method]) for method in CIE_METHODS]
        hard_overlap = soft.basis.conj().T @ hard.basis
        basis_gap = float(np.linalg.norm(hard.basis - soft.basis @ hard_overlap) / np.linalg.norm(hard.basis))
        offset_gap = float(np.linalg.norm(hard.offset - soft.offset) / max(np.linalg.norm(hard.offset), 1e-300))
        if hard.beta != soft.beta or basis_gap > 1e-10 or offset_gap > 1e-10:
            raise ArithmeticError(f'{identifier} final CIE stages do not have nested affine current sets')
        objectives.extend(zip(CIE_METHODS, (hard, soft)))

    sample_rows, extrema_rows, summaries = [], [], []
    for path, base, direction, upper in paths:
        profiles = {}
        for objective, evaluation in objectives:
            ids = dict(case=case, aperture=aperture, path=path,
                       endpoint_method=endpoint_method if path == 'chord' else None,
                       objective=objective)
            count = physical_samples if objective == 'physical' else n_samples
            rows, extrema, summary = curve(evaluation, base, direction, upper, count, ids)
            summary['max_material_at_end'] = float(np.max(base + upper * direction))
            if isinstance(evaluation, CIEProfile):
                summary.update(cie_beta=evaluation.beta, native_columns=evaluation.n_columns,
                               affine_rank=evaluation.basis.shape[1], direct_ls_fallbacks=evaluation.fallback_count)
                profiles[objective] = {row['alpha']: row['value'] for row in rows}
            sample_rows.extend(rows)
            extrema_rows.extend(extrema)
            summaries.append(summary)
        if profiles:
            hard_values, soft_values = (profiles[method] for method in CIE_METHODS)
            if max(soft_values[point] - hard_values[point]
                   for point in hard_values.keys() & soft_values.keys()) > 1e-10:
                raise ArithmeticError(f'{identifier} {path}: Soft-Visible profile exceeds Hard-Locked profile')
    timing = dict(case=case, aperture=aperture, wall_s=time.perf_counter() - started_wall,
                  cpu_s=time.process_time() - started_cpu, chord_endpoint=endpoint_method)
    if mode == 'all':
        timing.update(relative_cie_nesting_gap=basis_gap, relative_cie_offset_gap=offset_gap)
    return sample_rows, extrema_rows, candidates, summaries, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--runs-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--apertures', choices=APERTURES, nargs='+', default=APERTURES)
    parser.add_argument('--samples', type=int, default=61, help='Initial samples per CIE curve')
    parser.add_argument('--physical-samples', type=int, default=241, help='Initial samples per physical curve')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--mode', choices=('all', 'physical-radial'), default='all')
    args = parser.parse_args()
    if min(args.samples, args.physical_samples) < 5 or args.workers < 1:
        parser.error('At least five samples and one worker are required')
    if any((count - 1) % 3 for count in (args.samples, args.physical_samples)):
        parser.error('Use a sample count of 3k+1 to include the radial truth point exactly')

    root = args.root.resolve()
    data_root = (args.data_root or root / 'data').resolve()
    runs_root = (args.runs_root or root / 'runs').resolve()
    default_folder = 'slices' if args.mode == 'all' else 'slices_physical_radial'
    output = (args.output or root / 'results' / default_folder).resolve()
    tasks = [(case, aperture, data_root, runs_root, args.samples, args.physical_samples, args.mode)
             for case in args.cases for aperture in args.apertures]
    samples, extrema, candidates, curves, timings = [], [], [], [], []

    def collect(results):
        for sample_rows, extrema_rows, candidate_rows, summaries, timing in results:
            samples.extend(sample_rows)
            extrema.extend(extrema_rows)
            candidates.extend(candidate_rows)
            curves.extend(summaries)
            timings.append(timing)
            print(f"{timing['case']} {timing['aperture']}: {len(sample_rows)} samples, "
                  f"{len(extrema_rows)} derivative sign crossings, {timing['wall_s']:.1f}s wall", flush=True)

    started = time.perf_counter()
    if args.workers == 1:
        collect(map(study_observation, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            collect(pool.map(study_observation, tasks, chunksize=1))
    write_csv(output / 'samples.csv', SAMPLE_COLUMNS, samples)
    write_csv(output / 'extrema.csv', EXTREMUM_COLUMNS, extrema)
    write_csv(output / 'candidates.csv', CANDIDATE_COLUMNS, candidates)
    write_json(output / 'summary.json', dict(
        mode=args.mode, workers=args.workers, physical_grid='32x32, original frequency',
        initial_samples=dict(physical=args.physical_samples, cie=args.samples),
        objective_physical='||Y32(chi)-Y_noisy||_F^2 / ||Y_noisy||_F^2 with exact full-wave state',
        objective_cie=('min_a .5 sum_s[||S J_s-Y_s||^2/||Y_s||^2 + '
                       '||beta/(1+beta chi) (J_s-chi(E_s+GJ_s))||^2/||E_s||^2] '
                       'over saved affine current family J=offset+B a, fixed final-stage beta and basis'),
        paths=dict(radial='chi(alpha)=alpha*chi_true, 0<=alpha<=1.5, offline extension beyond online box [0,6]',
                   chord='chi(alpha)=(1-alpha)*chi_true+alpha*chi_false, 0<=alpha<=1'),
        candidate_rule=('Step 200 among TSOM, CSI, CIE-Hard, CIE-Soft and DBIM. Failure is truth-support '
                        'relative L2 >= .50 or, for strong_weak/closed_shell, signed feature prominence '
                        'relative to truth < .25. Choose failed candidate with lowest physical objective. '
                        'Ties use listed method order. No chord when no candidate fails.'),
        evidence_limit=('Grid-bracketed sign reversals refined with analytic directional derivatives '
                        'and verified with nearby values. Zeros without a sign crossing and crossings '
                        'missed by the initial grid are unresolved. Results are path-specific, with '
                        'post-hoc truth/candidate access. No certification of full-dimensional basins.'),
        wall_s=time.perf_counter() - started, curves=curves, timing=timings))


if __name__ == '__main__':
    main()
