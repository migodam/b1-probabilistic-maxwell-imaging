"""Seal all forward-only projection, sensitivity, and interface data before inversion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import svdvals

from acquire import CHECK, FINE, dump, norm, obs_id, rel, save
from coarse import Coarse
from fine import Fine, crop_roi, sample_fields
from materials import (FIELD_SOURCES, GRIDS, INTERFACE_SHAPES, K, NOISE, SHAPES, SIDE,
                       Material, cell_geometry, contrast, errors, fixed_haar, interface_samples,
                       moments, select_haar)


KINDS = ('pulse', 'fourier', 'haar', 'haar_oracle')
INTERFACE_OFFSET = 2. / FINE
FINE_QUALIFICATION = .0125


def port_sets(offline):
    r, t = offline['rx_train'], offline['tx_train']
    ri, ti = offline['rx_out'], offline['tx_out']
    return dict(train=np.ix_(r, t), source=np.ix_(r, ti), receiver=np.ix_(ri, t),
                both=np.ix_(ri, ti), full=np.s_[:, :])


def score_ports(delta, ref, groups):
    return {f'{key}': rel(delta[ix], ref[ix]) for key, ix in groups.items()}


def spectrum(jac, basis, sigma, rank_tol=1e-10):
    flat = jac.reshape(-1, jac.shape[-1])
    if basis.Q is not None:
        flat = flat @ basis.Q
    real = np.vstack((flat.real, flat.imag)) * (basis.n / sigma)
    singular = svdvals(real, check_finite=False)
    rank = int(np.count_nonzero(singular >= singular[0] * rank_tol))
    visible = singular[:rank]
    return singular, dict(parameters=basis.dim, observations=real.shape[0],
                          numerical_rank=rank, effective_rank=int(np.count_nonzero(singular >= 1.)),
                          nullity=basis.dim - rank, s1=float(singular[0]),
                          cond_visible=float(visible[0] / visible[-1]),
                          cond_full=(float(visible[0] / visible[-1]) if rank == basis.dim else None),
                          cond_effective=float(singular[0] / singular[np.count_nonzero(singular >= 1.)-1])
                          if singular[0] >= 1 else None)


def independent(model, pol, theta, xy, pol_rx, material, keep=False):
    total, scattered, info = model.solve_case(pol, theta, cell_m=material)
    y = model.ports(pol, scattered, xy, pol_rx)
    grid = crop_roi(model.axis, total[..., FIELD_SOURCES]) if keep else None
    return y, info, grid


def choose_points(shape):
    points, normal, tag, mass = interface_samples(shape)
    inward = points - INTERFACE_OFFSET * normal
    outward = points + INTERFACE_OFFSET * normal
    eps_left = 1. + contrast(shape, *inward.T)
    eps_right = 1. + contrast(shape, *outward.T)
    good = (eps_left > 1.5) & (eps_right == 1.)
    return (points[good], normal[good], tag[good], mass[good], inward[good], outward[good],
            eps_left[good], eps_right[good])


def grid_faces(material):
    n = round(material.size**.5)
    h = SIDE / n
    m = material.reshape(n, n)
    ay, ax = np.nonzero(np.abs(np.diff(m, axis=1)) > .25)
    by, bx = np.nonzero(np.abs(np.diff(m, axis=0)) > .25)
    nx = np.column_stack((np.ones(len(ax)), np.zeros(len(ax))))
    ny = np.column_stack((np.zeros(len(bx)), np.ones(len(bx))))
    xp = h * np.column_stack((ax + 1 - n / 2, ay + .5 - n / 2))
    yp = h * np.column_stack((bx + .5 - n / 2, by + 1 - n / 2))
    return np.concatenate((xp, yp)), np.concatenate((nx, ny))


def normal_part(value, normal, pol):
    return np.sum(value * normal[..., None], axis=1) if pol == 'TE' else np.zeros_like(value[:, 0])


def tangential_part(value, normal, pol):
    if pol == 'TM':
        return value[:, 0]
    return normal_part(value, np.column_stack((-normal[:, 1], normal[:, 0])), pol)


def field_diagnostics(out, shape, pol, material, fine_cartesian, models, solutions):
    ident = obs_id(shape, pol)
    with np.load(out / 'fields' / f'{ident}.npz') as z:
        axis = z['axis']
        total = z['total'][..., FIELD_SOURCES]
    pts, normal, tags, length, minus, plus, epm, epp = choose_points(shape)
    # Raster resolution is decoupled from both inverse and truth grids.
    img_axis = np.linspace(-.84, .84, 193)
    raster = np.column_stack((np.tile(img_axis, len(img_axis)), np.repeat(img_axis, len(img_axis))))
    eps = 1 + contrast(shape, *raster.T)
    xp, nv = grid_faces(material)
    x_l, x_r = xp - INTERFACE_OFFSET * nv, xp + INTERFACE_OFFSET * nv
    xf_l, xf_r = xp - 1e-8 * nv, xp + 1e-8 * nv
    cell_at = cell_geometry(material)
    epx_l, epx_r = cell_at(*x_l.T)[0], cell_at(*x_r.T)[0]
    cell_epm, cell_epp = cell_at(*minus.T)[0], cell_at(*plus.T)[0]
    registered = np.abs(cell_epm - cell_epp) > .25
    probes = dict(raster=raster, true_minus=minus, true_plus=plus)
    weights = np.sqrt(length)[:, None]
    arrays = dict(axis=img_axis, raster_eps=eps.reshape(len(img_axis), -1), coords=pts, normal=normal,
                  tag=tags, measure=length, sources=FIELD_SOURCES, interface_offset=INTERFACE_OFFSET,
                  coarse_delta_eps=cell_epp - cell_epm, registered=registered, grid_xy=xp, grid_normal=nv)

    def fields(name, func):
        for label, xy in probes.items():
            for key, z in zip(('E', 'D'), func(label, xy), strict=True):
                arrays[f'{name}_{label}_{key}'] = z

    def truth_sample(label, xy):
        val = dict(raster=eps, true_minus=epm, true_plus=epp)[label]
        return sample_fields(pol, axis, total, xy, val)

    fields('truth', truth_sample)
    local_axis, local_total = fine_cartesian
    cart_inside = lambda xy: sample_fields(pol, local_axis, local_total, xy, cell_at(*xy.T)[0])
    fields('same_material_fine', lambda label, xy: cart_inside(xy))
    grid_ref = {}
    for lr, xy in [('left', x_l), ('right', x_r)]:
        e, d = cart_inside(xy)
        grid_ref[lr] = normal_part(d, nv, pol)
        arrays[f'grid_same_material_{lr}_E'] = e
        arrays[f'grid_same_material_{lr}_D'] = d

    def jump(key, name, part):
        return part(arrays[f'{name}_true_plus_{key}'] - arrays[f'{name}_true_minus_{key}'], normal, pol)

    truth_jump = {label: jump(key, 'truth', part) for label, key, part in
                  [('dn', 'D', normal_part), ('en', 'E', normal_part), ('et', 'E', tangential_part),
                   ('dt', 'D', tangential_part)]}
    summaries = []
    for name, model, sol in zip(models, models.values(), solutions.values(), strict=True):
        def sample(xy):
            return tuple(z[..., FIELD_SOURCES] for z in model.sample(material, sol, xy))

        fields(name, lambda label, xy: sample(xy))
        for lr, xy in [('left', xf_l), ('right', xf_r)]:
            e, d = sample(xy)
            arrays[f'{name}_grid_exact_{lr}_E'] = e
            arrays[f'{name}_grid_exact_{lr}_D'] = d
        row = dict(shape=shape, pol=pol, state=name, offset=INTERFACE_OFFSET, points=len(pts),
                   registered_fraction=float(length[registered].sum() / length.sum()), grid_count=len(xp))
        actual_grid_jump = normal_part(arrays[f'{name}_grid_exact_right_D'] - arrays[f'{name}_grid_exact_left_D'], nv, pol)
        row['grid_dn_rms_incident'] = norm(actual_grid_jump) / np.sqrt(actual_grid_jump.size)
        row['fine_grid_dn_offset_rms_incident'] = norm(grid_ref['right'] - grid_ref['left']) / np.sqrt(actual_grid_jump.size)
        for region, groups in dict(all=np.ones(len(tags), dtype=bool), inner=np.char.startswith(tags, 'cavity'),
                                   thin=np.char.startswith(tags, 'strip'),
                                   poly=np.char.startswith(tags, 'poly')).items():
            if not np.any(groups):
                continue
            w = weights[groups]
            exposure = np.sqrt(length[groups].sum() * len(FIELD_SOURCES))
            for label, key, part in [('dn', 'D', normal_part), ('en', 'E', normal_part),
                                     ('et', 'E', tangential_part), ('dt', 'D', tangential_part)]:
                pred = jump(key, name, part)
                row[f'{region}_{label}_rms_incident'] = norm(w * pred[groups]) / exposure
                row[f'{region}_{label}_ref_rms_incident'] = norm(w * truth_jump[label][groups]) / exposure
                row[f'{region}_{label}_error_rms_incident'] = norm(w * (pred - truth_jump[label])[groups]) / exposure
            for key in ('E', 'D'):
                pred = np.stack((arrays[f'{name}_true_plus_{key}'][groups], arrays[f'{name}_true_minus_{key}'][groups]))
                ref = np.stack((arrays[f'truth_true_plus_{key}'][groups], arrays[f'truth_true_minus_{key}'][groups]))
                row[f'{region}_trace_{key}_relative'] = rel(w[:, :, None] * (pred - ref), w[:, :, None] * ref)
        for key in ('E', 'D'):
            pred, ref = arrays[f'{name}_raster_{key}'], arrays[f'truth_raster_{key}']
            inside = eps > 1.5
            row[f'body_{key}_relative'] = rel((pred - ref)[inside], ref[inside])
            row[f'raster_{key}_relative'] = rel(pred - ref, ref)
        summaries.append(row)
    save(out / 'preflight' / f'{shape}_{pol}_fields.npz', **arrays)
    return summaries


def case(item):
    out, shape, pol = item
    ident = obs_id(shape, pol)
    receipt = out / 'preflight' / f'{ident}.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    start = perf_counter(), process_time()
    with np.load(out / 'offline' / f'{ident}.npz') as data:
        fields = {a: data[a] for a in data.files}
    theta, xy, rx_pol = fields['theta'], fields['rx_xy'], fields['rx_pol']
    groups = port_sets(fields)
    clean, clean_check = fields['clean'], fields['clean_check']
    sigma = NOISE * norm(clean[groups['train']]) / np.sqrt(2 * clean[groups['train']].size)
    fine_check = Fine(CHECK)
    vectors = dict(clean=clean, clean_check=clean_check, sigma=sigma)
    rows, field_rows, reference_jobs = [], [], []
    for n in GRIDS:
        stats = moments(shape, n)
        for key, value in stats.items():
            vectors[f'n{n}_moments_{key}'] = value
        states = ('pulse', 'rt0') if pol == 'TE' else ('pulse',)
        models = {s: Coarse(pol, n, SIDE, K, theta, xy, rx_pol, method=s) for s in states}
        for s, model in models.items():
            sv = svdvals(model.S[fields['rx_train']], check_finite=False)
            vectors[f'n{n}_{s}_port_singular'] = sv
        for kind in KINDS:
            stem = f'n{n}_{kind}'
            support = select_haar(n, stats['mean']) if kind == 'haar_oracle' else (fixed_haar(n) if kind == 'haar' else None)
            basis = Material(n, kind, support)
            coef, diagnostic = basis.project(stats['mean'])
            material = basis.decode(coef)
            vectors[f'{stem}_coef'], vectors[f'{stem}_material'] = coef, material
            if support is not None:
                vectors[f'{stem}_support'] = support
            need_fields = n == 24 and kind == 'pulse' and shape in INTERFACE_SHAPES
            y_check, costs, _ = independent(fine_check, pol, theta, xy, rx_pol, material)
            reference_jobs.append(dict(n=n, material=kind, **costs))
            preliminary = rel((y_check - clean_check)[groups['train']], clean_check[groups['train']])
            qualify = n == 24 and kind == 'pulse' or abs(preliminary - NOISE) < FINE_QUALIFICATION
            if qualify:
                y_ref, costs, fine_local = independent(Fine(FINE), pol, theta, xy, rx_pol, material, keep=need_fields)
                reference_jobs.append(dict(n=n, material=kind, **costs))
                same_pitch_clean = clean
            else:
                y_ref, fine_local, same_pitch_clean = y_check, None, clean_check
            vectors[f'{stem}_y_fine'], vectors[f'{stem}_y_check'] = y_ref, y_check
            primary_truth = clean if qualify else clean_check
            replay_floor = rel((y_ref - y_check)[groups['full']], clean[groups['full']]) if qualify else None
            selected_states = models if kind == 'pulse' else {'pulse': models['pulse']}
            solved = {}
            for state, model in selected_states.items():
                solution = model.forward(material, jac=True)
                solved[state] = solution
                delta_r = y_ref - same_pitch_clean
                delta_d = solution.y - y_ref
                r_fit, d_fit, a_fit = delta_r[groups['train']], delta_d[groups['train']], (solution.y - primary_truth)[groups['train']]
                inner = float(np.vdot(r_fit, d_fit).real) / max(norm(r_fit) * norm(d_fit), np.finfo(float).tiny)
                singular, conditioning = spectrum(solution.jac[groups['train']], basis, sigma)
                key = f'{stem}_{state}'
                vectors[f'{key}_singular'], vectors[f'{key}_y_coarse'] = singular, solution.y
                vectors[f'{key}_delta_repr'], vectors[f'{key}_delta_discrete'] = delta_r, delta_d
                baseline = norm(a_fit)
                base = dict(id=ident, shape=shape, pol=pol, n=n, basis=kind, state=state,
                            reference_pitch=FINE if qualify else CHECK, projection_replay_grid_diff=replay_floor,
                            projection_gap=diagnostic['gap'], projection_primal=diagnostic['primal'],
                            projection_iterations=diagnostic['iterations'], unconstrained_eps_min=1+diagnostic['raw_min'],
                            unconstrained_eps_max=1+diagnostic['raw_max'], cosine_repr_discrete=inner,
                            physical_residual=solution.residual, sum_identity_relative=rel(a_fit-r_fit-d_fit, a_fit)
                            if baseline else norm(a_fit-r_fit-d_fit), **errors(material, stats), **conditioning)
                for prefix, delta in [('repr', delta_r), ('discrete', delta_d), ('combined', solution.y - primary_truth),
                                      ('combined_at109', solution.y - clean)]:
                    base.update({f'{prefix}_{k}': v for k, v in score_ports(delta, clean if prefix == 'combined_at109' else primary_truth, groups).items()})
                rows.append(base)
            if need_fields:
                field_rows.extend(field_diagnostics(out, shape, pol, material, fine_local, selected_states, solved))
            print(f'{shape:10s} {pol} {n:2d} {kind:11s} fine repr train {preliminary:.3%}', flush=True)
    save(out / 'preflight' / f'{ident}.npz', **vectors)
    summary = dict(id=ident, rows=rows, field=field_rows, fine_replays=reference_jobs,
                   cpu_s=process_time() - start[1], wall_s=perf_counter() - start[0])
    dump(receipt, summary)
    return summary


def write_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    out = args.output.resolve()
    if not (out / 'acquisition.json').exists():
        parser.error('Acquire and qualify all frozen observations first')
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks = list(pool.map(case, [(out, s, p) for s in SHAPES for p in ('TM', 'TE')]))
    rows = [r for check in checks for r in check['rows']]
    fields = [r for check in checks for r in check['field']]
    write_table(out / 'preflight_matrix.csv', rows)
    write_table(out / 'interface_metrics.csv', fields)
    dump(out / 'preflight.json', dict(phase='forward-only complete', actual_wall_s=perf_counter() - start,
                                     observations=len(checks), rows=len(rows), field_rows=len(fields), checks=checks))


if __name__ == '__main__':
    main()
