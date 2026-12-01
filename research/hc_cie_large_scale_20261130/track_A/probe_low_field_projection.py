"""Test whether protecting one observed low-band field component changes a high-band step."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import brentq
import torch

from analyze_a import material_gate, read_json
from audit_hop_holdout import predict, qualify_unseen
from fh_cie import Settings
from large_data import _atomic_json, _atomic_npz, angles, load_offline, load_online, make_kernel, port_model
from large_helmholtz import FullWaveSolver
from probe_retained_low import AuditedBand, derivatives
from probe_two_band_geometry import costs_with_adjoints, original_pair
from replay_fixed_hop import plot_materials
from score_a import relative, score_material


FRACTIONS = (1., .5)
PEAK_STEP = .4
SECONDS = 600.


class SupportedBand(AuditedBand):
    def wave(self, material):
        return FullWaveSolver(self.kernel, self.shape, material, k=self.band.k, side_length=1.,
                              radius=self.radius, method='helmholtz9', device=self.device,
                              backend=self.settings.backend, reduce_to_support=True)


def observed_projection(field, observed):
    return float(torch.sum(observed.conj()*field).real/observed.abs().square().sum())


def constrained_direction(gradient, metric, lower, upper, normal, b):
    def clip(vector):
        return vector.maximum(lower).minimum(upper)

    free = clip(-gradient/metric)
    bounds = tuple(sorted((0., 2.*(1.-b))))
    free_slope = float(normal @ free)
    if bounds[0] - 1e-12 <= free_slope <= bounds[1] + 1e-12:
        return free, free, dict(active=False, bounds=bounds, free_slope=free_slope, multiplier=0.)
    if free_slope < bounds[0]:
        oriented, target = normal, bounds[0]
    else:
        oriented, target = -normal, -bounds[1]
    active = oriented != 0
    extreme = torch.where(oriented > 0., upper, lower)
    saturates = ((gradient+metric*extreme)[active]/oriented[active]).max().item()

    def vector(multiplier):
        return clip((multiplier*oriented-gradient)/metric)

    def violation(multiplier):
        return float(oriented @ vector(multiplier))-target

    high = max(1., saturates)
    if violation(high) < -1e-12:
        raise ValueError('The feasible projected step must include zero displacement')
    root = high if violation(high) <= 0. else brentq(violation, 0., high, xtol=1e-14)
    projected = vector(root)
    projected_slope = float(normal @ projected)
    model = float(gradient @ projected+.5*(metric*projected.square()).sum())
    if not bounds[0]-1e-10 <= projected_slope <= bounds[1]+1e-10 or model > 1e-12:
        raise ValueError('The computed step fails the linear constraint or the quadratic model')
    return free, projected, dict(active=True, bounds=bounds, free_slope=free_slope,
                                 projected_slope=projected_slope, multiplier=root, model=model)


def matching_length(free, projected, metric):
    def norm(step):
        return float(torch.sqrt((metric*step.square()).sum()))
    free_norm, projected_norm = norm(free), norm(projected)
    length = min(free_norm, projected_norm)
    if length <= 1e-14:
        return torch.zeros_like(free), torch.zeros_like(free), length, None
    cosine = float((free*metric) @ projected)/(free_norm*projected_norm)
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
    return free*(length/free_norm), projected*(length/projected_norm), length, angle


def finite_difference():
    rng = np.random.default_rng(237)
    n, nt, nr = 7, 4, 5
    random_field = lambda shape: rng.normal(size=shape)+1j*rng.normal(size=shape)
    green, incident, receiver = .04*random_field((n, n)), random_field((n, nt)), random_field((nr, n))
    observed = random_field((nr, nt))
    mask = rng.uniform(size=observed.shape) > .2
    observed = np.where(mask, observed, 0.)
    x, direction = rng.uniform(.1, .6, n), rng.normal(size=n)
    norm = np.vdot(observed, observed).real

    def state(material):
        operator = np.eye(n)-material[:, None]*green
        current = np.linalg.solve(operator, material[:, None]*incident)
        return operator, current

    def scalar(material):
        _, current = state(material)
        return np.vdot(observed, receiver @ current).real/norm

    operator, current = state(x)
    field = incident+green @ current
    adjoint = np.linalg.solve(operator.conj().T, receiver.conj().T @ observed/norm)
    analytic = float(np.sum((field.conj()*adjoint).real, axis=1) @ direction)
    h = 1e-4
    numerical = sum(coefficient*scalar(x+step*h*direction)
                    for step, coefficient in ((-2, 1), (-1, -8), (1, 8), (2, -1)))/(12*h)
    defect = abs(analytic-numerical)
    if defect >= 1e-9:
        raise ValueError('The low-band projection derivative fails the finite-difference identity')
    return dict(analytic=analytic, finite_difference=numerical, absolute_error=defect)


def paid_reference(args, high):
    proof = read_json(args.prior.with_suffix('.json'))['chosen']
    if not proof['qualified'] or not proof['accepted_time']:
        raise ValueError('The shared original incumbent must come from a paid original audit')
    index = proof['array_index']
    with np.load(args.prior, allow_pickle=False) as saved:
        material = torch.from_numpy(saved[args.prior_material_key][index].copy()).double()
        field = torch.from_numpy(saved[args.prior_field_key][index].copy()).to(torch.complex128)
    ports = high.exact_ports
    phi = float(.5*(field-ports.Y).abs().square().sum()/ports.y2+high.reg.value(material))
    if abs(phi-proof['phi']) > 1e-9:
        raise ValueError('The archived incumbent uses a different original training contract')
    return material, field, dict(phi=phi, original_paid_wall_s=proof['paid_wall'], source=args.prior.name)


def original_rows(pair, workers):
    rows, fields = {}, {}
    for name, candidate in pair.items():
        if candidate is None:
            continue
        material, _ = candidate
        band = workers[name]
        field = band.checkpoint_ports[material.row['array_index']]
        rows[name] = dict(phi=material.row['phi'], train_res=material.row['train_res'],
                          b=observed_projection(torch.from_numpy(field), band.exact_ports.Y),
                          paid_wall_s=material.row['paid_wall'])
        fields[name] = field
    return rows, fields


@torch.no_grad()
def online(args):
    root = args.out
    if (root/'SEALED_ONLINE.json').exists():
        raise FileExistsError(root/'SEALED_ONLINE.json')
    verified = finite_difference()
    start, cpu = perf_counter(), process_time()
    deadline = start+SECONDS
    scan = load_online(args.data, args.case, args.side)
    device = torch.device('cpu')
    options = Settings(SECONDS, backend='scipy', audit_rtol=1e-8, audit_maxiter=320, graph=False)
    workers = {name: SupportedBand(scan, band, device, options, start, cpu)
               for name, band in (('low', scan.low), ('high', scan.high))}
    low, high = workers['low'], workers['high']
    with np.load(args.warm, allow_pickle=False) as saved:
        warm = torch.from_numpy(saved[args.warm_key].copy()).double()
    prior, prior_field, prior_row = paid_reference(args, high)
    materials = dict(warm=warm.numpy(), prior=prior.numpy(), air=np.zeros_like(warm.numpy()))
    if any(m.shape != scan.roi_mask.shape or (m < 0).any()
           or (m > high.upper.numpy()).any() or not np.isfinite(m).all() for m in materials.values()):
        raise ValueError('A retained starting map is outside the original real material box')
    started = original_pair(workers, warm, 'warm', deadline)
    if any(value is None for value in started.values()):
        raise RuntimeError('Both starting forward problems must qualify before forming a direction')
    rows, warm_fields = original_rows(started, workers)
    traces = dict(low=[], high=[])
    direction_wall = {}
    moment = perf_counter()
    high_diff = derivatives(high, started['high'], deadline, traces['high'])
    direction_wall['high'] = perf_counter()-moment
    moment = perf_counter()
    low_diff = derivatives(low, (started['low'][0], low.exact_ports.Y), deadline, traces['low'])
    direction_wall['low'] = perf_counter()-moment
    if high_diff is None or low_diff is None:
        raise RuntimeError('Both exact adjoint blocks must qualify')
    gradient = high_diff[2]+high.reg.value_grad(warm)[1]
    roi = torch.from_numpy(scan.roi_mask)
    diagonal = high_diff[3].clamp_min(.05*high_diff[3][roi].median().clamp_min(1e-30))
    metric = diagonal*(torch.quantile((gradient/diagonal)[roi].abs(), .985)/PEAK_STEP).clamp_min(1e-12)
    lower, upper = -warm.clamp(max=PEAK_STEP), (high.upper-warm).clamp(max=PEAK_STEP)
    q, b = low_diff[2], rows['low']['b']
    free, protected, constraint = constrained_direction(gradient, metric, lower, upper, q, b)
    free, protected, length, angle = matching_length(free, protected, metric)
    field_arrays = dict(warm_low=warm_fields['low'], warm_high=warm_fields['high'], prior_high=prior_field.numpy())
    candidates, selected = {}, {}
    by_label = dict(air=.5, warm=rows['high']['phi'], prior=prior_row['phi'])
    directions = dict(free=free, protected=protected)
    for name, direction in directions.items():
        branch = []
        for fraction in FRACTIONS:
            if length <= 1e-14:
                break
            label = f'{name}_{fraction:g}'
            if name == 'protected' and torch.equal(free, protected):
                source = f'free_{fraction:g}'
                branch.append(dict(candidates['free'][len(branch)], label=source, reused=True))
                continue
            trial = warm+fraction*direction
            tick, trial_cpu = perf_counter(), process_time()
            pair = original_pair(workers, trial, label, deadline, started)
            costs = dict(wall_s=perf_counter()-tick, CPU_s=process_time()-trial_cpu)
            audits, predictions = original_rows(pair, workers)
            actual = trial-warm
            branch.append(dict(label=label, fraction=fraction, measured=audits, costs=costs,
                               low_linearized=b+float(q @ actual), high_linear_slope=float(gradient @ actual),
                               material_max_step=float(actual.abs().max())))
            materials[label] = trial.numpy()
            field_arrays.update({f'{label}_{key}': field for key, field in predictions.items()})
            if 'high' in audits:
                by_label[label] = audits['high']['phi']
        candidates[name] = branch
        eligible = ('air', 'warm', 'prior', *(row['label'] for row in branch if row['label'] in by_label))
        selected[name] = min(eligible, key=by_label.__getitem__)
    proof = dict(case=args.case, side=args.side, start=rows, prior=prior_row, selected=selected, phi=by_label,
                 constraint=constraint, matching_length=length, angle_degrees=angle, candidates=candidates,
                 finite_difference=verified, wall_s=perf_counter()-start, CPU_s=process_time()-cpu,
                 gradient_wall_s=direction_wall, bands={name: worker.export() for name, worker in workers.items()},
                 adjoints=traces, costs={name: costs_with_adjoints(worker, traces[name])
                                         for name, worker in workers.items()})
    _atomic_npz(root/'MATERIALS.npz', **materials)
    _atomic_npz(root/'TRAINING_FIELDS.npz', **field_arrays, low_gradient=q.numpy(), high_gradient=gradient.numpy(),
                metric=metric.numpy(), free_step=free.numpy(), protected_step=protected.numpy(),
                low_y=scan.low.Y, high_y=scan.high.Y, low_mask=scan.low.mask, high_mask=scan.high.mask)
    _atomic_json(root/'SEALED_ONLINE.json', proof)
    print(f'SEALED {args.case} projection active={constraint["active"]}, angle={angle}, selected={selected}',
          flush=True)


def score(args):
    start, cpu = perf_counter(), process_time()
    root = args.out
    proof = read_json(root/'SEALED_ONLINE.json')
    if (proof['case'], proof['side']) != (args.case, args.side):
        raise ValueError('Offline scoring requires the sealed original case and grid')
    public = load_online(args.data, args.case, args.side)
    truth = load_offline(args.data, args.case, args.side)
    candidates, fields = {}, {}
    with np.load(root/'MATERIALS.npz', allow_pickle=False) as stored:
        for label in stored.files:
            material = stored[label]
            metrics = score_material(material, truth.material)
            row = dict(**metrics, material_pass=material_gate(metrics), bands={})
            for name in ('low', 'high'):
                band, hidden = getattr(public, name), getattr(truth, name)
                if len(hidden.heldout_index) != 16 or np.intersect1d(band.tx_index, hidden.heldout_index).size:
                    raise ValueError('The test requires the original 16 independent incident directions')
                incident, receiver = map(torch.from_numpy, port_model(
                    args.side, band.electrical, angles(hidden.heldout_index), angles(hidden.rx_index)))
                scan = replace(public, high=band)
                kernel = make_kernel(args.side, band.electrical)
                field, ledger, setup = predict(scan, material, kernel, incident, receiver, reduce_to_support=True)
                qualified = qualify_unseen(ledger, len(hidden.heldout_index))
                metrics = dict(qualified=qualified, proof=ledger, setup=setup)
                if qualified:
                    fields[f'{label}_{name}'] = field
                    metrics.update(clean=relative(field, hidden.y_holdout_clean),
                                   noisy=relative(field, hidden.y_holdout_noisy))
                row['bands'][name] = metrics
            candidates[label] = row
    selected = {route: dict(label=label, material_pass=candidates[label]['material_pass'])
                for route, label in proof['selected'].items()}
    _atomic_npz(root/'UNSEEN_FIELDS.npz', **fields)
    _atomic_json(root/'SCORES.json', dict(selected=selected, candidates=candidates,
                                        wall_s=perf_counter()-start, CPU_s=process_time()-cpu))


@torch.no_grad()
def check_observed_derivative(args):
    clock, cpu = perf_counter(), process_time()
    deadline = clock+SECONDS
    source = read_json(args.out/'SEALED_ONLINE.json')
    if (source['case'], source['side']) != (args.case, args.side):
        raise ValueError('The derivative check requires the same sealed case and grid')
    scan = load_online(args.data, args.case, args.side)
    options = Settings(SECONDS, backend='scipy', audit_rtol=1e-11, audit_maxiter=480, graph=False)
    band = SupportedBand(scan, scan.low, torch.device('cpu'), options, clock, cpu)
    with np.load(args.out/'MATERIALS.npz', allow_pickle=False) as saved:
        warm = torch.from_numpy(saved['warm'].copy()).double()
    with np.load(args.out/'TRAINING_FIELDS.npz', allow_pickle=False) as saved:
        direction = torch.from_numpy(saved['free_step'].copy()).double()
        archived = torch.from_numpy(saved['low_gradient'].copy()).double()
    h = 1e-3
    legal = (warm >= 2*h*direction.abs()) & (band.upper-warm >= 2*h*direction.abs())
    direction = direction*legal
    if not torch.count_nonzero(direction):
        raise ValueError('No two-sided physical direction remains for the derivative check')
    initial = band.audit(warm, 'verify_base', deadline)
    if initial is None:
        raise RuntimeError('The original warm field failed the strict derivative audit')
    ledgers, qualifications = [], []
    result = derivatives(band, (initial, band.exact_ports.Y), deadline, ledgers, summaries=qualifications)
    if result is None:
        raise RuntimeError('The original adjoint failed the strict derivative audit')
    values = []
    stencil = ((-2, 1), (-1, -8), (1, 8), (2, -1))
    for offset, _ in stencil:
        band.last_current = initial.current
        candidate = band.audit(warm+offset*h*direction, f'verify_{offset}', deadline)
        if candidate is None:
            raise RuntimeError('A finite difference field failed the strict original audit')
        field = band.checkpoint_ports[candidate.row['array_index']]
        values.append(observed_projection(torch.from_numpy(field), band.exact_ports.Y))
    finite = sum(c*value for (_, c), value in zip(stencil, values, strict=True))/(12*h)
    analytic = float(result[2] @ direction)
    archived_slope = float(archived @ direction)
    closure = abs(analytic-finite)
    report = dict(finite_difference=finite, original_adjoint_slope=analytic,
                  archived_adjoint_slope=archived_slope, defect=closure,
                  archived_direction_defect=abs(archived_slope-finite), qualified=closure < 1e-9,
                  perturbation_scale=h, two_sided_pixels=int(torch.count_nonzero(direction)),
                  sampled_projection=values, forward=band.export(), adjoint=qualifications,
                  costs=costs_with_adjoints(band, ledgers), wall_s=perf_counter()-clock,
                  CPU_s=process_time()-cpu)
    _atomic_json(args.out/'OBSERVED_DERIVATIVE.json', report)
    if not report['qualified']:
        raise RuntimeError(f'The original observed-field derivative defect was {closure:.3g}')
    print(f'{args.case} observed derivative defect {closure:.3g}', flush=True)


def figures(args):
    proof = read_json(args.out/'SEALED_ONLINE.json')
    scores = read_json(args.out/'SCORES.json')
    if (proof['case'], proof['side']) != (args.case, args.side):
        raise ValueError('Use the observation and grid of the sealed physical test')
    reference = load_offline(args.data, args.case, args.side).material
    labels = [('warm', 'Warm start'), ('free_1', 'Free step'),
              ('protected_1', 'Projected step'), ('prior', 'Prior selection')]
    panels = [(reference, 'Reference')]
    with np.load(args.out/'MATERIALS.npz', allow_pickle=False) as saved:
        for key, name in labels:
            if key in saved:
                row = scores['candidates'][key]
                panels.append((saved[key], f'{name}\nL2 {row["rel_l2"]:.3f} · IoU {row["iou"]:.3f}'))
    plot_materials(args.out, args.side, 20., panels)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('online', 'score', 'verify', 'figures'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--side', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--warm', type=Path)
    parser.add_argument('--warm-key', default='material')
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--prior-material-key', default='materials')
    parser.add_argument('--prior-field-key', default='fields')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == 'online':
        if args.warm is None or args.prior is None:
            parser.error('Provide the original paid warm map and high-band incumbent')
        online(args)
    elif args.phase == 'score':
        score(args)
    elif args.phase == 'verify':
        check_observed_derivative(args)
    else:
        figures(args)


if __name__ == '__main__':
    main()
