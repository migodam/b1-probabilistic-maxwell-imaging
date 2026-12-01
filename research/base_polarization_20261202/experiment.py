"""Run the common inverse controls, then score and diagnose offline."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from acquire import CHECK, FINE, dump, norm, obs_id, rel, save
from coarse import Coarse
from fine import Fine
from inverse import DEFAULT_ITERATIONS, polish, run
from materials import K, NOISE, SHAPES, SIDE, Material, errors, fixed_haar
from preflight import independent, port_sets, score_ports, write_table


METHODS = ('som', 'cie_i', 'dbim')
STARTS = ('constant', 'born')


def layouts():
    for shape in SHAPES:
        for pol in ('TM', 'TE'):
            for n in (24, 32):
                for state in (('pulse', 'rt0') if pol == 'TE' else ('pulse',)):
                    bases = ('pulse', 'fourier', 'haar') if state == 'pulse' and n == 24 else ('pulse',)
                    for basis in bases:
                        yield shape, pol, n, state, basis


def key(layout):
    shape, pol, n, state, basis = layout
    return f'{shape}_{pol}_n{n}_{state}_{basis}'


def load(path):
    with np.load(path) as data:
        return {a: data[a] for a in data.files}


def basis_for(n, kind):
    return Material(n, kind, fixed_haar(n) if kind == 'haar' else None)


def model_for(pol, n, state, data):
    return Coarse(pol, n, SIDE, K, data['theta'], data['rx_xy'], data['rx_pol'], method=state)


def pack(path, result):
    data = dict(m=result.m, coef=result.coef, last_m=result.last_m, last_coef=result.last_coef,
                audit_m=result.audit_materials, audit_coef=result.audit_coefficients,
                audit_pred=result.audit_predictions)
    if result.last_aux_state is not None:
        data.update(last_aux_state=result.last_aux_state, last_aux_p=result.last_aux_current)
    save(path, **data)


def online(job):
    out, layout = job
    shape, pol, n, state, kind = layout
    stage = out / 'online' / key(layout)
    receipt = stage / 'complete.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    ident = obs_id(shape, pol)
    # Sole observation read inside the solver entry point.
    data = load(out / 'obs' / f'{ident}.npz')
    begin = perf_counter(), process_time()
    model = model_for(pol, n, state, data)
    basis = basis_for(n, kind)
    setup = dict(wall_s=perf_counter() - begin[0], cpu_s=process_time() - begin[1])
    values = []
    for method in METHODS if n == 24 else ('dbim',):
        for style in STARTS:
            name = f'{method}_{style}'
            record = stage / f'{name}.json'
            if record.exists() and (stage / f'{name}.npz').exists():
                values.append(json.loads(record.read_text())['summary'])
                continue
            result = run(model, basis, data['y'], method, style, float(data['relative_noise']),
                         max_cpu_s=35. if n == 24 else 52.)
            if not result.stats['best_eligible']:
                raise RuntimeError(f'{key(layout)}/{name} has no paid physical candidate')
            pack(stage / f'{name}.npz', result)
            idx = next(a for a in result.audits if a['iteration'] == result.best_iteration)
            info = dict(layout=key(layout), shape=shape, pol=pol, n=n, state=state, basis=kind,
                        id=ident, method=method, style=style, name=name, train_noisy=idx['train_rel'],
                        eligible=result.stats['eligible_audits'], selected_iteration=result.best_iteration,
                        cpu_s=result.stats['cpu_s'], wall_s=result.stats['wall_s'], stop=result.stop,
                        projected_gradient_lower=idx['projected_gradient_lower'],
                        projected_gradient_upper=idx['projected_gradient_upper'])
            dump(record, dict(summary=info, audits=result.audits, stats=result.stats))
            values.append(info)
    result = dict(layout=key(layout), setup=setup, values=values)
    dump(receipt, result)
    print(f'{key(layout):38s} {len(values)} online arms, best residual {min(v["train_noisy"] for v in values):.3%}', flush=True)
    return result


def score_case(job):
    out, layout = job
    shape, pol, n, state, kind = layout
    stem = key(layout)
    stage = out / 'online' / stem
    target = out / 'scored' / stem
    receipt = target / 'complete.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    begin = perf_counter(), process_time()
    ident = obs_id(shape, pol)
    case = load(out / 'offline' / f'{ident}.npz')
    legal = load(out / 'obs' / f'{ident}.npz')
    clean = case['clean']
    groups = port_sets(case)
    train = groups['train']
    train_model = model_for(pol, n, state, legal)
    full = model_for(pol, n, state, case)
    basis = basis_for(n, kind)
    pre = load(out / 'preflight' / f'{ident}.npz')
    projection = pre[f'n{n}_{kind}_material']
    projection_meta = json.loads((out / 'preflight' / f'{ident}.json').read_text())
    projection_row = next(r for r in projection_meta['rows'] if (r['n'], r['state'], r['basis']) == (n, state, kind))
    moments = {k: pre[f'n{n}_moments_{k}'] for k in ['mean', 'square', 'frac', 'inside_mean', 'inside_square', 'cavity']}
    floor_upper = errors(projection, moments)['material_rel'] ** 2
    floor_lower = max(0., floor_upper - 2 * projection_row['projection_gap'] / moments['square'].sum())
    online_summary = json.loads((stage / 'complete.json').read_text())['values']
    rows, predictions, records = [], {}, {}

    def scores(m, y):
        material = errors(m, moments)
        observed = score_ports(y - clean, clean, groups)
        return {**material, **{f'clean_{name}': v for name, v in observed.items()},
                'material_floor_fraction_lower': min(1., floor_lower / material['material_rel']**2),
                'material_floor_fraction_upper': min(1., floor_upper / material['material_rel']**2),
                'training_noisy': rel(y[train] - legal['y'], legal['y'])}

    for value in online_summary:
        name = value['name']
        file = load(stage / f'{name}.npz')
        raw = file['last_m']
        selected = file['m']
        raw_y = full.forward(raw).y
        approved_y = full.forward(selected).y if not np.array_equal(raw, selected) else raw_y.copy()
        predictions[f'{name}_raw_y'] = raw_y
        predictions[f'{name}_best_y'] = approved_y
        values = {**value, **scores(selected, approved_y), **{f'raw_{k}': v for k, v in scores(raw, raw_y).items()}}
        values['original_fit_replay_error'] = abs(values['training_noisy'] - values['train_noisy'])
        if values['original_fit_replay_error'] > 2e-10:
            raise RuntimeError(f'Fit and evaluation geometry disagree for {stem}/{name}')
        records[name] = json.loads((stage / f'{name}.json').read_text())['audits']
        rows.append(values)

    prefixes = []
    for style in STARTS:
        trials = [r for r in rows if r['style'] == style]
        cutoff = min(max(v['cpu_s'] for v in records[r['name']] if v['eligible']) for r in trials)
        for r in trials:
            name = r['name']
            allowed = [(i, v) for i, v in enumerate(records[name]) if v['eligible'] and v['cpu_s'] <= cutoff]
            common = dict(layout=stem, shape=shape, pol=pol, n=n, state=state, basis=kind, style=style,
                          method=r['method'], cutoff_cpu_s=cutoff, candidates=len(allowed))
            if allowed:
                index, best = min(allowed, key=lambda x: x[1]['train_rel'])
                with np.load(stage / f'{name}.npz') as data:
                    m = data['audit_m'][index]
                pred = full.forward(m).y
                common.update(iteration=best['iteration'], cpu_s=best['cpu_s'], **scores(m, pred))
            prefixes.append(common)

    best = min(rows, key=lambda r: r['training_noisy'])
    online_m = load(stage / f'{best["name"]}.npz')['m']
    online_y = predictions[f'{best["name"]}_best_y']
    changed = dict()
    for datatype, y in [('noisy', legal['y']), ('clean', clean[train])]:
        for initial, start_m in [('continue', online_m), ('projection', projection)]:
            label = f'{datatype}_{initial}'
            result = polish(train_model, basis, y, start_m, max_iter=40 if n == 24 else 28,
                            max_cpu_s=38. if n == 24 else 55., noise_rel=NOISE if datatype == 'noisy' else 0.)
            if not result.stats['best_eligible']:
                raise RuntimeError(f'{stem}: offline restart {label} did not reach an audit')
            pack(target / f'{label}.npz', result)
            last = next(a for a in result.audits if a['iteration'] == result.best_iteration)
            yhat = full.forward(result.m).y
            predictions[f'{label}_y'] = yhat
            changed[label] = dict(**scores(result.m, yhat), loss=last['train_rel'],
                                  lower_pg=last['projected_gradient_lower'], upper_pg=last['projected_gradient_upper'],
                                  iteration=result.best_iteration, stop=result.stop, cpu_s=result.stats['cpu_s'],
                                  wall_s=result.stats['wall_s'])
            dump(target / f'{label}.json', dict(score=changed[label], audits=result.audits, stats=result.stats))

    segment_peak = None
    if n == 24 and kind == 'pulse':
        left = load(target / 'noisy_continue.npz')['m']
        right = load(target / 'noisy_projection.npz')['m']
        segment_t = np.linspace(0, 1, 9)
        # The entire map segment is feasible in the physical box.
        segment_loss = np.asarray([rel(train_model.forward((1-t)*left+t*right).y-legal['y'], legal['y'])
                                   for t in segment_t])
        segment_peak = float(segment_loss.max()-max(segment_loss[0], segment_loss[-1]))
        predictions.update(segment_t=segment_t, segment_train=segment_loss)

    # Independent replay at the pitch used for the projection, so each complex
    # term uses the same fine model. The complete 109-ppw clean data stay available.
    pitch = projection_row['reference_pitch']
    replay_y, replay_stats, _ = independent(Fine(pitch), pol, case['theta'], case['rx_xy'], case['rx_pol'], online_m)
    projected_y = pre[f'n{n}_{kind}_y_fine']
    origin = case['clean_check'] if pitch == CHECK else clean
    repr_vec = projected_y - origin
    shift_vec = replay_y - projected_y
    discrete_vec = online_y - replay_y
    predictions.update(online_y_coarse=online_y, online_y_fine=replay_y, projection_y_fine=projected_y,
                       replay_truth=origin, repr_vec=repr_vec, shift_vec=shift_vec, discrete_vec=discrete_vec,
                       winning_material=online_m, projected_material=projection)
    save(target / 'predictions.npz', **predictions)

    def fraction(reduced, total):
        return reduced / total if total else None

    noisy_cont = min(best['training_noisy'], changed['noisy_continue']['loss'])
    noisy_restart = min(noisy_cont, changed['noisy_projection']['loss'])
    total = best['training_noisy'] ** 2
    energy = [a[train] / norm(origin[train]) for a in (repr_vec, shift_vec, discrete_vec)]
    squared = lambda a: norm(a) ** 2
    cross = [2 * float(np.vdot(energy[i], energy[j]).real) for i, j in [(0, 1), (0, 2), (1, 2)]]
    total_clean = squared((online_y - origin)[train] / norm(origin[train]))
    material_diff = online_m - projection
    material_cross = 2 * float(np.dot(projection - moments['mean'], material_diff) / moments['square'].sum())
    attributed = dict(layout=stem, shape=shape, pol=pol, n=n, state=state, basis=kind,
                      winner=best['name'], projection_material_rel=float(np.sqrt(floor_upper)),
                      floor_relative_lower=float(np.sqrt(floor_lower)), floor_relative_upper=float(np.sqrt(floor_upper)),
                      material_shift_squared=squared(material_diff) / moments['square'].sum(),
                      material_cross=material_cross, total_material_rel=best['material_rel'],
                      floor_fraction_lower=best['material_floor_fraction_lower'], floor_fraction_upper=best['material_floor_fraction_upper'],
                      noisy_train_online=best['training_noisy'], noisy_train_continue=changed['noisy_continue']['loss'],
                      noisy_train_projection=changed['noisy_projection']['loss'], noisy_train_best_reached=noisy_restart,
                      budget_gain_fraction=fraction(total-noisy_cont**2, total),
                      distinct_start_additional_gain_fraction=fraction(noisy_cont**2-noisy_restart**2, total),
                      remaining_fraction=fraction(noisy_restart**2, total),
                      noisy_continue_pg_low=changed['noisy_continue']['lower_pg'], noisy_continue_pg_high=changed['noisy_continue']['upper_pg'],
                      noisy_projection_pg_low=changed['noisy_projection']['lower_pg'], noisy_projection_pg_high=changed['noisy_projection']['upper_pg'],
                      sampled_segment_peak_over_endpoints=segment_peak,
                      fine_pitch=pitch, clean_train_repr=norm(energy[0]), clean_train_map_change=norm(energy[1]),
                      clean_train_coarse_discrete=norm(energy[2]), clean_train_sum=float(np.sqrt(total_clean)),
                      clean_train_cross_repr_map=cross[0], clean_train_cross_repr_discrete=cross[1],
                      clean_train_cross_map_discrete=cross[2], clean_train_cross_total=sum(cross),
                      clean_train_energy_closure=total_clean-sum(squared(a) for a in energy)-sum(cross),
                      independent_online_train=rel((replay_y-origin)[train], origin[train]),
                      independent_online_both=rel((replay_y-origin)[groups['both']], origin[groups['both']]),
                      coarse_online_both=best['clean_both'], clean_continue=changed['clean_continue']['loss'],
                      clean_projection=changed['clean_projection']['loss'], clean_continue_material=changed['clean_continue']['material_rel'],
                      clean_projection_material=changed['clean_projection']['material_rel'],
                      field_heldout_continue=changed['noisy_continue']['clean_both'],
                      field_heldout_projection=changed['noisy_projection']['clean_both'])
    result = dict(layout=stem, inverse_rows=rows, common_prefix=prefixes, attribution=attributed,
                  restart_rows=[dict(layout=stem, shape=shape, pol=pol, n=n, basis=kind, state=state, restart=label, **r)
                                for label, r in changed.items()], fine_replay=replay_stats,
                  scores_cpu_s=process_time()-begin[1], scores_wall_s=perf_counter()-begin[0])
    dump(receipt, result)
    print(f'{stem:38s} material {best["material_rel"]:.3%}; projection floor {np.sqrt(floor_lower):.3%}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--phase', choices=('online', 'offline', 'all'), default='all')
    args = parser.parse_args()
    out = args.output.resolve()
    phase_time = perf_counter()
    jobs = [(out, layout) for layout in layouts()]
    if args.phase in ('online', 'all'):
        preflight = out / 'preflight.json'
        if not preflight.exists() or json.loads(preflight.read_text())['phase'] != 'forward-only complete':
            parser.error('The entire forward-only stage must be sealed before inverse calculations')
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            values = list(pool.map(online, jobs))
        dump(out / 'online_sealed.json', dict(phase='online sealed', wall_s=perf_counter()-phase_time,
                                             iterations=DEFAULT_ITERATIONS, rows=values))
    if args.phase in ('offline', 'all'):
        if not (out / 'online_sealed.json').exists():
            parser.error('All online results must be sealed before offline scoring')
        phase_time = perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            values = list(pool.map(score_case, jobs))
        write_table(out / 'inverse_metrics.csv', [r for v in values for r in v['inverse_rows']])
        write_table(out / 'cpu_matched_metrics.csv', [r for v in values for r in v['common_prefix']])
        write_table(out / 'restart_metrics.csv', [r for v in values for r in v['restart_rows']])
        write_table(out / 'attribution.csv', [v['attribution'] for v in values])
        stops = Counter(r['stop'] for v in values for r in v['inverse_rows'])
        dump(out / 'offline_scored.json', dict(phase='offline scored', wall_s=perf_counter()-phase_time,
                                               online_stops=dict(stops), values=values))


if __name__ == '__main__':
    main()
