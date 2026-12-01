"""Independent source, material-array and object-pair checks for the D-CIE study."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations_with_replacement
import json
from math import factorial, prod
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import hankel1, jv

import invert_online as online
from te_acquire import IRREGULAR


ROOT = Path(__file__).resolve().parent
METHODS = (
    'e_cie1_soft', 'd_pullback_soft', 'd_flux_soft', 'e_cie1_staged_soft',
    'e_nie_soft', 'som', 'csi', 'dbim',
)
NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0))


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def relative(error, reference):
    return float(np.linalg.norm(error) / np.linalg.norm(reference))


def direct_dyadic(delta, k):
    r = np.linalg.norm(delta, axis=-1)
    e = delta / r[..., None]
    g = .25j * hankel1(0, k * r)
    gp_over_r = -.25j * k * hankel1(1, k * r) / r
    ee = e[..., :, None] * e[..., None, :]
    return (k * k * g + gp_over_r)[..., None, None] * np.eye(2) - (
        k * k * g + 2 * gp_over_r)[..., None, None] * ee


def direct_green(p):
    xyz = np.column_stack((p.op.x.ravel(), p.op.y.ravel()))
    delta = xyz[:, None, :] - xyz[None, :, :]
    idx = np.arange(len(xyz))
    delta[idx, idx] = (1, 0)
    ka = p.op.k * p.op.h / np.sqrt(np.pi)
    volume = p.op.h ** 2 * 2 * jv(1, ka) / ka
    blocks = volume * direct_dyadic(delta, p.op.k)
    # Integrate the scalar disk trace and add the distributional contact term.
    integrated_trace = .5j * np.pi * ka * hankel1(1, ka) - 2
    blocks[idx, idx] = .5 * integrated_trace * np.eye(2)
    return blocks.transpose(0, 2, 1, 3).reshape(p.nf, p.nf), volume, xyz


def prior(m):
    return sum(1.e-4 * np.mean(d ** 2 + np.hypot(d, .01) - .01)
               for d in (m[1:] - m[:-1], m[:, 1:] - m[:, :-1]))


def derivative_and_green_check():
    path = ROOT / 'data/train/dfi26-004__half__n10.npz'
    fit = load_npz(path)
    p = online.Physics(fit)
    green, volume, coords = direct_green(p)
    receiver_blocks = volume * direct_dyadic(fit['rx_xy'][:, None, :] - coords, p.op.k)
    receiver = np.einsum('ri,rpij->rpj', fit['rx_pol'], receiver_blocks).reshape(p.S.shape)
    truth = load_npz(ROOT / 'data/offline/dfi26-004.npz')['truth'] - 1
    m = .15 + .95 * truth
    m_vector = np.repeat(m.ravel(), 2)
    rng = np.random.default_rng(1702)
    direction = rng.normal(size=m.shape)
    direction /= np.max(abs(direction))
    vector = np.repeat(direction.ravel(), 2)
    theta = fit['theta']
    b = np.stack((-np.sin(theta), np.cos(theta))) * np.exp(
        1j * p.op.k * (coords @ np.stack((np.cos(theta), np.sin(theta)))))[:, None, :]
    b = b.reshape(p.nf, -1)
    weights = 1 / np.sqrt(np.sum(abs(fit['obs']) ** 2, axis=0) * len(theta))

    def exact_field(material):
        # Field-side solve, unlike the current-side solve used by DBIM.
        return np.linalg.solve(np.eye(p.nf) - green * material[None, :], b)

    e = exact_field(m_vector)
    base_y = receiver @ (m_vector[:, None] * e)
    perturbation = vector[:, None] * e
    de = np.linalg.solve(np.eye(p.nf) - green * m_vector[None, :], green @ perturbation)
    dy = receiver @ (perturbation + m_vector[:, None] * de)
    h = 2e-5
    lower = receiver @ ((m_vector - h * vector)[:, None] * exact_field(m_vector - h * vector))
    upper = receiver @ ((m_vector + h * vector)[:, None] * exact_field(m_vector + h * vector))
    finite = (upper - lower) / (2 * h)
    # Independently get every Jacobian column via row solves and compare the
    # real weighted least-squares closure actually passed to L-BFGS-B.
    distorted_rx = np.linalg.solve((np.eye(p.nf) - m_vector[:, None] * green).T, receiver.T).T
    jac = np.einsum('rpc,pcs->rsp', distorted_rx.reshape(-1, m.size, 2), e.reshape(m.size, 2, -1))
    damping = .001 * np.mean(np.sum(abs(jac * weights[None, :, None]) ** 2, axis=(0, 1)))
    captured = {}

    def capture(objective, x, **kwargs):
        captured['objective'] = objective
        return type('Result', (), {'x': x, 'nit': 0, 'fun': objective(x)[0], 'status': 0})()

    with patch.object(online.optimize, 'minimize', side_effect=capture):
        online.DBIM(p).step(m, 1)
    closure = captured['objective']
    x = m + .03 * direction
    y = base_y + .03 * dy
    predicted_cost = .5 * np.sum(abs((y - fit['obs']) * weights) ** 2) + prior(x)
    predicted_cost += .5 * damping * np.sum((x - m) ** 2)
    value, gradient = closure(x.ravel())
    projected = np.dot(gradient, direction.ravel())
    numerical = (closure((x + h * direction).ravel())[0] - closure((x - h * direction).ravel())[0]) / (2 * h)
    z = rng.normal(size=p.inc.shape) + 1j * rng.normal(size=p.inc.shape)
    fft_action = p.op.apply(z).reshape(p.nf, -1)
    return {
        'observation': path.stem,
        'green_direct_vs_padded_fft_relative': relative(green @ z.reshape(p.nf, -1) - fft_action, fft_action),
        'receiver_relative': relative(receiver - p.S, receiver),
        'dbim_central_difference_relative': relative(dy - finite, dy),
        'dbim_independent_J_relative': relative(jac @ direction.ravel() - dy, dy),
        'dbim_closure_absolute': float(abs(value - predicted_cost)),
        'dbim_closure_directional_derivative_absolute': float(abs(projected - numerical)),
    }


def hodge_and_coordinates_check():
    n = 7
    rng = np.random.default_rng(493)
    shape = (n, n, 2, 2)
    j, e, f = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(3)]
    m = rng.uniform(0, 7, size=(n, n, 1, 1))
    m[0] = 0
    # Real-space gradient matrix independently defines the projector.
    eye = np.eye(n * n).reshape(n, n, -1)
    dx = np.roll(eye, -1, axis=1) - eye
    dy = np.roll(eye, -1, axis=0) - eye
    gradient = np.stack((dx, dy), axis=2).reshape(n * n * 2, -1)
    u, s, _ = np.linalg.svd(gradient, full_matrices=False)
    visible = u[:, s > 1.e-10]
    projector = visible @ visible.T
    flat_f = f.reshape(n * n * 2, -1)
    hodge = online.Hodge(n)
    result = hodge.longitudinal(f).reshape(flat_f.shape)
    q = m / (1 + m)
    r_e = (j - m * e) / (1 + m)
    r_d = j - q * (e + j)
    dr_d = -(e + j) / (1 + m) ** 2
    h = 1.e-5

    def state(x):
        return (j - x * e) / (1 + x)

    de = (state(m + h) - state(m - h)) / (2 * h)
    return {
        'e_to_d_residual_relative': relative(r_d - r_e, r_e),
        'e_to_d_material_derivative_relative': relative(dr_d - de, dr_d),
        'hodge_fft_realspace_relative': relative(result - projector @ flat_f, result),
        'hodge_rank': int(np.count_nonzero(s > 1.e-10)),
        'hodge_trace_normalized_mean_eigenvalue': float(hodge.scale * (1 + np.trace(projector) / len(projector))),
        'hodge_min_metric_eigenvalue': hodge.scale,
        'hodge_max_metric_eigenvalue': 2 * hodge.scale,
        'r_e_longitudinal_energy_fraction': float(np.linalg.norm(projector @ r_e.reshape(len(projector), -1))**2
                                                  / np.linalg.norm(r_e)**2),
    }


def initial_effective_weight():
    geometry = {}
    effective = defaultdict(list)
    for file in sorted((ROOT / 'data/train').glob('*.npz')):
        fit = load_npz(file)
        aperture = str(fit['aperture'])
        if aperture not in geometry:
            problem = online.Physics(fit)
            left, singular, right = np.linalg.svd(problem.S, full_matrices=False)
            geometry[aperture] = (problem, left, singular, right)
        problem, left, singular, right = geometry[aperture]
        retained = singular >= .5 * fit['noise_level'] * singular[0]
        j = right[retained].conj().T @ ((left[:, retained].conj().T @ fit['obs']) / singular[retained, None])
        j = j.reshape(problem.shape)
        e = problem.inc + problem.op.apply(j)
        r = (j - .35 * e) / 1.35
        hodge = online.Hodge(problem.n)
        weighted = hodge.metric(r)
        effective[aperture].append(float(np.vdot(r, weighted).real / np.vdot(r, r).real))
    return {aperture: {'n_views': len(values), 'min_median_max': np.percentile(values, [0, 50, 100]).tolist()}
            for aperture, values in effective.items()}


def irregular_cavity_clearance(object_id):
    index = int(object_id.split('-')[-1]) - 13
    _, _, a, b, ai, bi, _, phase, _, _, center, _, _ = IRREGULAR[index]
    alpha = np.arange(20_000) * (2 * np.pi / 20_000)
    x, y = center + ai * np.cos(alpha), -.045 + bi * np.sin(alpha)
    phi = np.arctan2(y / b, x / a)
    outer = 1 + .16 * np.sin(3 * phi + phase) + .09 * np.cos(5 * phi + 2 * phase)
    return float(np.min(outer - np.hypot(x / a, y / b)))


def neighborhood_count(mask):
    padded = np.pad(mask, 1)
    rows, columns = mask.shape
    return sum(padded[1 + di:1 + di + rows, 1 + dj:1 + dj + columns].astype(int) for di, dj in NEIGHBORS)


def components(mask):
    """Construct eight-neighbor components independently of scipy.ndimage."""
    remaining = set(map(tuple, np.argwhere(mask)))
    groups = []
    while remaining:
        seed = remaining.pop()
        queue, group = [seed], {seed}
        while queue:
            i, j = queue.pop()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    loc = (i + di, j + dj)
                    if loc in remaining:
                        remaining.remove(loc)
                        queue.append(loc)
                        group.add(loc)
        groups.append(group)
    return groups


def union_iou(a, b):
    return len(a & b) / len(a | b)


def image_metrics(image, ref):
    chi = ref['truth'] - 1
    support = ref['material_fraction'] >= .5
    count = neighborhood_count(support)
    interface = (~support & (count > 0)) | (support & (count < 4))
    target = (ref['cavity_fraction'] >= .5) & ~support
    near = target | (neighborhood_count(target) > 0)
    near |= neighborhood_count(near) > 0
    wall = near & ref['material_strict']
    scale = np.median(chi[wall]) if np.any(wall) else np.max(chi)
    weights = ref['void_strict'] if np.any(ref['void_strict']) else ref['cavity_fraction']
    cavity = None if not np.any(weights) else float(np.sqrt(np.sum(weights * (image - chi) ** 2) / np.sum(weights)) / scale)
    foreground = (image >= image.max() / 2) & (image > 0)
    gi, gj = image.shape
    predictions = [g for g in components(~foreground) if all(0 < i < gi - 1 and 0 < j < gj - 1 for i, j in g)]
    union = set().union(*predictions)
    targets = components(target)

    def can_match(index, assigned):
        if index == len(predictions):
            return len(assigned)
        compatible = [j for j, comp in enumerate(targets) if j not in assigned
                      and union_iou(predictions[index], comp) >= .5]
        possible = [can_match(index + 1, assigned)]
        possible.extend(can_match(index + 1, assigned | {j}) for j in compatible)
        return max(possible)

    interior_interface = interface & support
    exterior_interface = interface & ~support
    band_energy = np.sum(chi[interface] ** 2)
    return {
        'interface_material_side_sse_over_band_energy': float(np.sum((image - chi)[interior_interface] ** 2) / band_energy),
        'interface_air_side_sse_over_band_energy': float(np.sum((image - chi)[exterior_interface] ** 2) / band_energy),
        'interface_material_side_l2': relative((image - chi)[interior_interface], chi[interior_interface]),
        'interface_air_side_l2': relative((image - chi)[exterior_interface], chi[exterior_interface]),
        'pure_cavity_mean_chi_over_near_wall': float(np.mean(image[ref['void_strict']]) / scale)
        if np.any(ref['void_strict']) else None,
        'near_wall_l2': relative((image - chi)[wall], chi[wall]) if wall.any() else None,
        'near_wall_mean_signed_bias': float(np.sum((image - chi)[wall]) / np.sum(chi[wall])) if wall.any() else None,
        'l2': relative(image - chi, chi),
        'interface_l2': relative((image - chi)[interface], chi[interface]),
        'cavity_l2': cavity,
        'cavity_iou': union_iou(union, set().union(*targets)) if targets else None,
        'cavity_matched': can_match(0, set()),
        'interface_pixels': int(interface.sum()),
    }


def replay_run(path, fit, fit_hash, observation, method, init):
    receipt = json.loads((path / 'receipt.json').read_text())
    assert (receipt['obs_id'], receipt['method'], receipt['init']) == (observation, method, init), path
    assert receipt['observation_sha256'] == fit_hash, path
    arrays = load_npz(path / 'snapshots.npz')
    seen, scores, direct_scores = {}, [], {}
    worst_score = 0.
    y = fit['obs']
    energy = np.sum(abs(y) ** 2, axis=0)
    for audit, step, prediction, image in zip(receipt['audits'], arrays['step'], arrays['pred_fit'],
                                                arrays['chi'], strict=True):
        assert audit['step'] == step and audit["state_relative_residual"] <= 1.e-8, path
        assert np.all(np.isfinite(image)) and image.min() >= 0 and image.max() <= 7, path
        direct = .5 * np.mean(np.sum(abs(prediction - y) ** 2, axis=0) / energy) + prior(image)
        worst_score = max(worst_score, abs(direct - audit['physical_score']))
        if audit['ended_wall'] <= receipt['wall_budget_seconds']:
            seen[int(step)] = image
            scores.append((audit['physical_score'], int(step)))
            direct_scores[int(step)] = direct
    best_step = min(scores)[1]
    assert receipt['selected_step'] == best_step, path
    assert np.array_equal(arrays['selected_chi'], seen[best_step]), path
    assert direct_scores[best_step] - min(direct_scores.values()) < 1.e-12, path
    raw = arrays['raw_chi']
    assert raw.shape == seen[0].shape and np.all(np.isfinite(raw)) and raw.min() >= 0 and raw.max() <= 7, path
    assert worst_score < 1.e-12, path
    return receipt, arrays, seen, scores, worst_score


def exact_bootstrap(groups):
    """Invert the exact empirical CDF of the stratified object bootstrap."""
    sums = np.zeros(1)
    weights = np.ones(1, dtype=np.int64)
    for values in groups:
        count = len(values)
        draws = list(combinations_with_replacement(range(count), count))
        sums = (sums[:, None] + np.sum(values[np.asarray(draws)], axis=1)[None, :]).ravel()
        family_weights = [factorial(count) // prod(factorial(int(k)) for k in np.bincount(draw))
                          for draw in draws]
        weights = (weights[:, None] * family_weights).ravel()
    order = np.argsort(sums)
    cdf = np.cumsum(weights[order])
    total = cdf[-1]
    cut = np.searchsorted(cdf, np.array([.025, .975]) * total)
    return (sums[order[cut]] / sum(map(len, groups))).tolist()


def paired(rows, *, exact_main=True):
    def summarize(views, metric, direction, exact):
        families = defaultdict(list)
        grouped = defaultdict(list)
        for row in views:
            if row['e'][metric] is not None:
                grouped[(row['family'], row['object'])].append((row['e'][metric], row['d'][metric]))
        for (family, object_id), samples in sorted(grouped.items()):
            value_e, value_d = np.mean(samples, axis=0)
            families[family].append((object_id, direction * (value_e - value_d), value_e, value_d))
        if not families:
            return None
        rng = np.random.default_rng(1201)
        sampled = np.zeros(20_000)
        gains_by_object = {key: value for group in families.values() for key, value, _, _ in group}
        family_values = [np.array([value for _, value, _, _ in group]) for group in families.values()]
        within_family_variation = any(len(values) > 1 for values in family_values)
        if within_family_variation:
            for values in family_values:
                indices = rng.integers(0, len(values), size=(20_000, len(values)))
                sampled += values[indices].sum(axis=1)
        gains = list(gains_by_object.values())
        leave_family_out = {
            removed: float(np.mean([value for family, group in families.items() if family != removed
                                    for _, value, _, _ in group]))
            for removed in families
        } if len(families) > 1 else {}
        return {
            'n_objects': len(gains), 'n_objects_by_family': {key: len(group) for key, group in families.items()},
            'mean': float(np.mean(gains)), 'object_gain_range': [float(min(gains)), float(max(gains))],
            'e_mean': float(np.mean([e for group in families.values() for _, _, e, _ in group])),
            'd_mean': float(np.mean([d for group in families.values() for _, _, _, d in group])),
            'ci95': np.quantile(sampled / len(gains), (.025, .975)).tolist() if within_family_variation else None,
            'exact_ci95': exact_bootstrap(family_values) if exact and within_family_variation else None,
            'leave_family_out': leave_family_out, 'gains_by_object': gains_by_object,
        }

    result = {}
    for (init, budget) in sorted({(row['init'], row['budget']) for row in rows}):
        live = [r for r in rows if (r['init'], r['budget']) == (init, budget)]
        scopes = ('all', 'full', 'half')
        result.setdefault(init, {})[budget] = {
            scope: {
                metric: summarize([r for r in live if scope in ('all', r['aperture'])], metric, direction,
                                  exact=exact_main and scope == 'all' and budget in ('wall', 'steps_core')
                                  and metric in ('interface_l2', 'cavity_l2'))
                for metric, direction in (('l2', 1), ('interface_l2', 1), ('cavity_l2', 1), ('cavity_iou', -1),
                                          ('interface_material_side_l2', 1), ('interface_air_side_l2', 1),
                                          ('interface_material_side_sse_over_band_energy', 1),
                                          ('interface_air_side_sse_over_band_energy', 1),
                                          ('pure_cavity_mean_chi_over_near_wall', 1), ('near_wall_l2', 1),
                                          ('near_wall_mean_signed_bias', 1))
            } for scope in scopes if any(scope in ('all', r['aperture']) for r in live)
        }
    return result


def wall_sensitivity(rows):
    ready = [row for row in rows if row['init'] == 'constant' and row['budget'] == 'wall']
    if not ready:
        return {}
    metrics = paired(ready, exact_main=False)['constant']['wall']['all']
    return {metric: metrics[metric] for metric in ('l2', 'interface_l2', 'cavity_l2',
                                                   'interface_material_side_l2', 'interface_air_side_l2')}


def read_arrays(data, online_path, *, refined, partial):
    ledger_path = ROOT / 'data/observations.csv'
    with ledger_path.open(newline='') as stream:
        ledger = list(csv.DictReader(stream))
    if refined:
        with (data / 'reused_observations.csv').open(newline='') as stream:
            refinement = {row['case_id']: row for row in csv.DictReader(stream)}
        selected = set(refinement)
        ledger = [row for row in ledger if row['case_id'] in selected]
        assert len(ledger) == 8
    else:
        assert len(ledger) == 96
    refs = {row['object_id']: load_npz(data / 'offline' / (row['object_id'] + '.npz')) for row in ledger}
    core = METHODS[:3]
    expected_constant = (core[0], core[2]) if refined else METHODS
    core_methods = tuple(method for method in core if method in expected_constant)
    rows, missing = [], []
    worst = dict(score_rebuild=0., noise_error=0., pullback_mat=0., pullback_fit=0.,
                 shared_initial_mat=0., shared_initial_fit=0.)
    topology = {}
    pullback_outliers = []
    costs = defaultdict(list)
    caps = defaultdict(Counter)
    for ref_id, ref in refs.items():
        support = ref['material_fraction'] >= .5
        true_void = (ref['cavity_fraction'] >= .5) & ~support
        true_candidates = components(true_void)
        gi, gj = support.shape
        voids = [g for g in components(~support) if all(0 < i < gi - 1 and 0 < j < gj - 1 for i, j in g)]
        peak_support = (ref['truth'] - 1) >= .5 * (ref['truth'].max() - 1)
        peak_voids = [g for g in components(~peak_support) if all(0 < i < gi - 1 and 0 < j < gj - 1 for i, j in g)]
        near = true_void | (neighborhood_count(true_void) > 0)
        near |= neighborhood_count(near) > 0
        cavity_material_overlap = np.max(ref['cavity_fraction'] + ref['material_fraction'] - 1)
        topology[ref_id] = {
            'irregular_dense_min_normalized_radial_clearance': irregular_cavity_clearance(ref_id)
            if str(ref['family']) == 'irregular' else None,
            'family': str(ref['family']), 'strict_cavity_cells': int(ref['void_strict'].sum()),
            'support_holes': len(voids),
            'true_half_peak_holes': len(peak_voids),
            'target_components_matched_at_half_iou_at_truth_half_peak': sum(
                any(union_iou(g, v) >= .5 for v in peak_voids) for g in true_candidates
            ), 'analytic_target_components': len(true_candidates),
            'target_components_matched_at_half_iou': sum(any(union_iou(g, v) >= .5 for v in voids) for g in true_candidates),
            'nearby_wall_cells': int(np.count_nonzero(near & ref['material_strict'])),
            'max_cavity_material_overlap': float(cavity_material_overlap),
        }
    for view in ledger:
        case, obj, aperture = (view[key] for key in ('case_id', 'object_id', 'aperture'))
        fit_path = data / 'train' / f'{case}.npz'
        fit = load_npz(fit_path)
        fit_hash = hashlib.sha256(fit_path.read_bytes()).hexdigest()
        if refined:
            source_file = ROOT / 'data/train' / f'{case}.npz'
            base = load_npz(source_file)
            reuse = refinement[case]
            assert fit_hash == reuse['staged_sha256']
            assert hashlib.sha256(source_file.read_bytes()).hexdigest() == reuse['source_sha256'] == view['sha256']
            assert int(fit['n']) == int(reuse['n']) == 36 and int(base['n']) == 24
            assert base.keys() == fit.keys() and all(np.array_equal(base[key], fit[key]) for key in base if key != 'n')
        else:
            assert fit_hash == view['sha256'], case
        assert set(fit) == {'case_id', 'object_id', 'aperture', 'obs', 'theta', 'rx_xy', 'rx_pol',
                            'tx_idx', 'rx_idx', 'rx_indices', 'tx_indices', 'n', 'side', 'k',
                            'eps_min', 'eps_max', 'noise_level', 'nominal_noise_level'}, case
        ref = refs[obj]
        rx, tx = fit['rx_idx'], fit['tx_idx']
        assert not set(tx) & set(ref['tx_idx_hold']) and not set(rx) & set(ref['rx_idx_hold']), case
        assert np.array_equal(fit['theta'], ref['all_theta'][tx]), case
        assert np.array_equal(fit['rx_xy'], ref['all_rx_xy'][rx]), case
        assert np.array_equal(fit['rx_pol'], ref['all_rx_pol'][rx]), case
        data_clean = ref['obs_clean'][np.ix_(rx, tx)]
        worst['noise_error'] = max(worst['noise_error'], abs(relative(fit['obs'] - data_clean, data_clean) - float(fit['noise_level'])))
        initializers = {'constant': expected_constant}
        if not refined and obj.endswith(('001', '005', '009', '013')) and case.endswith('n10'):
            initializers['born'] = core
        for init, methods in initializers.items():
            paths = {method: online_path / case / method / init for method in methods}
            unavailable = [str(path.relative_to(online_path)) for path in paths.values() if not (path / 'receipt.json').exists()]
            missing.extend(unavailable)
            if unavailable:
                continue
            reach, endpoints, scores, archives = {}, {}, {}, {}
            for method, path in paths.items():
                receipt, archive, by_step, candidates, delta = replay_run(path, fit, fit_hash, case, method, init)
                reach[method] = max(by_step)
                endpoints[method] = by_step
                scores[method] = candidates
                archives[method] = archive
                costs[(init, method)].append((receipt['end_to_end_cpu'], receipt['end_to_end_wall'],
                                             reach[method], receipt['status'] == 'wall_budget'))
                worst['score_rebuild'] = max(worst['score_rebuild'], delta)
            e = archives[core[0]]
            for archive in archives.values():
                worst['shared_initial_mat'] = max(worst['shared_initial_mat'], np.max(abs(e['chi'][0] - archive['chi'][0])))
                worst['shared_initial_fit'] = max(worst['shared_initial_fit'], relative(e['pred_fit'][0] - archive['pred_fit'][0], e['pred_fit'][0]))
            if core[1] in archives:
                p = archives[core[1]]
                common, il, ir = np.intersect1d(e['step'], p['step'], return_indices=True)
                material_deltas = np.max(abs(e['chi'][il] - p['chi'][ir]), axis=(1, 2)).tolist()
                fit_deltas = [relative(a - b, a) for a, b in zip(e['pred_fit'][il], p['pred_fit'][ir], strict=True)]
                worst['pullback_mat'] = max(worst['pullback_mat'], max(material_deltas))
                worst['pullback_fit'] = max(worst['pullback_fit'], max(fit_deltas))
                if max(material_deltas) > 1.e-6:
                    pullback_outliers.append({
                        'observation': case, 'init': init, 'matched_steps': common.tolist(),
                        'material_abs_deltas': material_deltas, 'port_relative_deltas': fit_deltas,
                        'selected_material_abs_delta': float(np.max(abs(e['selected_chi'] - p['selected_chi']))),
                    })
            caps[(init, 'steps_core')][min(reach[m] for m in core_methods)] += 1
            caps[(init, 'steps_all')][min(reach.values())] += 1
            for name in ('wall', 'raw', 'steps_core', 'steps_all'):
                current = {}
                for method, nickname in zip(core, 'epd', strict=True):
                    if method not in archives:
                        continue
                    archive = archives[method]
                    if name == 'raw':
                        image = archive['raw_chi']
                    elif name == 'wall':
                        image = archive['selected_chi']
                    else:
                        cap = min(reach[m] for m in (core_methods if name == 'steps_core' else methods))
                        _, index = min((cost, step) for cost, step in scores[method] if step <= cap)
                        image = endpoints[method][index]
                    current[nickname] = image_metrics(image, ref)
                rows.append({'observation': case, 'object': obj, 'family': str(ref['family']),
                             'aperture': aperture, 'init': init, 'budget': name, **current})
    if missing and not partial:
        raise FileNotFoundError(f'{len(missing)} missing runs, starting at {missing[0]}')
    return {
        'audited_runs': sum(map(len, costs.values())),
        'expected_observations': len(ledger), 'completed_observation_init_pairs': len(rows) // 4,
        'missing_runs': len(missing), 'worst_agreement': worst, 'cavity_topology': topology,
        'timing': {f'{init}/{method}': {'n': len(items), 'median_cpu_seconds': float(np.median([x[0] for x in items])),
                                        'median_wall_seconds': float(np.median([x[1] for x in items])),
                                        'last_on_time_step': dict(Counter(x[2] for x in items)),
                                        'wall_timeout': int(sum(x[3] for x in items))}
                   for (init, method), items in costs.items()},
        'caps': {f'{init}/{axis}': dict(values) for (init, axis), values in caps.items()},
        'cavity_matches': {
            f'{init}/{budget}': {method: sum(r[method]['cavity_matched'] for r in rows
                                             if (r['init'], r['budget']) == (init, budget)) for method in ('e', 'd')}
            for init, budget in sorted({(r['init'], r['budget']) for r in rows})
        },
        'paired': paired(rows), 'rows': rows, 'coordinate_outliers': pullback_outliers,
        'paired_sensitivity_weighted_vs_unweighted_d': wall_sensitivity([dict(r, e=r['p']) for r in rows if 'p' in r]),
        'paired_sensitivity_weighted_vs_e_excluding_016': wall_sensitivity([r for r in rows if not r['object'].endswith('016')]),
    }


def compare_tables(actual, evaluation):
    with (evaluation / 'metrics.csv').open(newline='') as stream:
        table = {(r['observation'], r['init'], r['budget'], r['method']): r for r in csv.DictReader(stream)}
    max_error = 0.
    for row in actual['rows']:
        for column, method in zip(('e', 'd'), (METHODS[0], METHODS[2]), strict=True):
            official = table[(row['observation'], row['init'], row['budget'], method)]
            for field, replay in row[column].items():
                if field not in official:
                    continue
                if replay is None:
                    assert not official[field]
                else:
                    max_error = max(max_error, abs(replay - float(official[field])))
    official_summary = json.loads((evaluation / 'paired_summary.json').read_text())
    ci_max_error = 0.
    for init, budgets in actual['paired'].items():
        for budget, scopes in budgets.items():
            for scope, metrics in scopes.items():
                for metric, result in metrics.items():
                    available = official_summary[init][budget][METHODS[0]][scope]
                    if result is None or metric not in available:
                        continue
                    expected = official_summary[init][budget][METHODS[0]][scope][metric]
                    assert result['n_objects'] == expected['n_objects']
                    ci_max_error = max(ci_max_error, abs(result['mean'] - expected['mean']))
                    if result['ci95'] is not None:
                        ci_max_error = max(ci_max_error, np.max(np.abs(np.array(result['ci95']) - expected['ci95'])))
                    elif expected['ci95'] is not None:
                        assert np.max(abs(np.array(expected['ci95']) - result['mean'])) < 1.e-12
    assert max_error < 1.e-12 and ci_max_error < 1.e-12
    return {'array_metric_largest_absolute_delta': max_error, 'object_mean_or_ci_max_absolute_delta': ci_max_error}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--online', type=Path, default=ROOT / 'results/online')
    parser.add_argument('--evaluation', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--refined', action='store_true')
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--numeric-only', action='store_true')
    args = parser.parse_args()
    if args.numeric_only:
        payload = {'dbim_and_green': derivative_and_green_check(), 'coordinates_and_hodge': hodge_and_coordinates_check(),
                   'constant_initial_effective_state_weight': initial_effective_weight()}
    else:
        payload = read_arrays(args.data, args.online, refined=args.refined, partial=args.partial)
        if args.evaluation:
            payload['official_score_agreement'] = compare_tables(payload, args.evaluation)
        del payload['rows']
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
