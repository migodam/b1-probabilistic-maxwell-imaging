"""Trace the original lossless phase branch of sealed development materials across frequency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from large_data import (DOMAIN_SIZE, SCALES, _atomic_json, _atomic_npz, _json_ready, coords,
                        load_offline, make_kernel, receiver_matrix, source_matrix)
from large_helmholtz import FullWaveSolver


ARMS = ('warm', 'fh_cie', 'fh_vl_cie')
STYLE = {
    'warm': ('Shared low-frequency warm start', '#617281', '-'),
    'fh_cie': ('FH-CIE', '#16709e', '-'),
    'fh_vl_cie': ('FH-VL-CIE', '#96296f', '-'),
    'coarse_truth': ('Pixel-averaged reference material', '#2c7a51', '--'),
    'direct': ('H→H→H', '#16709e', '-'),
    'intermediate_first': ('M→H→H', '#96296f', '-'),
    'intermediate_second': ('H→M→H', '#2c7a51', '--'),
}
FLOORS = (.05, .10, .20)


def load_sealed_materials(directory):
    materials = {}
    for name in ARMS[1:]:
        record = json.loads((directory / (name+'.json')).read_text(encoding='utf-8'))
        if not record['qualified_warm'] or not record['chosen'] or not record['chosen']['qualified']:
            raise ValueError(f'{name} has no qualified warm state and paid selection')
        with np.load(directory / (name+'.npz'), allow_pickle=False) as data:
            warm = data['warm']
            if 'warm' in materials and not np.array_equal(warm, materials['warm']):
                raise ValueError('The fixed-hop archives do not share a warm material')
            materials['warm'] = warm
            materials[name] = data['candidates'][record['chosen']['array_index']]
    return materials


def predict(material, side, electrical, tx, rx):
    grid = coords(side)
    active = np.flatnonzero(material)
    if not active.size:
        return np.zeros((len(rx), len(tx)), dtype=np.complex128), {'max_residual': 0., 'max_iterations': 0}
    b = source_matrix(grid, electrical, tx)
    s = receiver_matrix(grid[active], side, electrical, rx)
    solver = FullWaveSolver(make_kernel(side, electrical), (side, side), material,
                            k=2*np.pi*electrical/DOMAIN_SIZE, side_length=DOMAIN_SIZE,
                            radius=DOMAIN_SIZE/(side*np.sqrt(np.pi)), method='helmholtz9',
                            device='cpu', backend='scipy', reduce_to_support=True)
    solved = solver.solve_forward(b, rtol=1.e-8, maxiter=320, restart=48, rhs_chunk=4)
    residual = solved.source_relative_residual.numpy()
    if not solved.converged:
        raise RuntimeError(f'Unqualified original forward at {electrical:g}λ/{side}²: {residual.max():.3g}')
    evidence = dict(max_residual=float(residual.max()),
                    max_iterations=int(solved.source_iterations.max()), setup=solver.setup_ledger,
                    solve=solved.ledger)
    return s @ solved.solution.numpy()[active], evidence


def branch_path(reference, prediction, cutoff):
    residual_phase = prediction*reference.conj()
    principal = np.angle(residual_phase)
    increment = np.angle(residual_phase[1:]*residual_phase[:-1].conj())
    tracked = np.concatenate((principal[:1], principal[:1]+np.cumsum(increment, axis=0)))
    branch = np.rint((tracked-principal)/(2*np.pi)).astype(np.int32)
    coarse = residual_phase[::2]
    coarse_phase = np.angle(coarse)
    coarse_step = np.angle(coarse[1:]*coarse[:-1].conj())
    coarse_track = np.concatenate((coarse_phase[:1], coarse_phase[:1]+np.cumsum(coarse_step, axis=0)))
    same_branch = np.all(np.abs(tracked[::2]-coarse_track) <= 1.e-9, axis=0)
    strong = np.all((np.abs(reference) > cutoff) & (np.abs(prediction) > cutoff), axis=0)
    small_steps = np.all(np.abs(increment) < np.pi/2, axis=0)
    safe = strong & small_steps & same_branch
    turns = (tracked-tracked[:1])/(2*np.pi)
    return branch, safe, turns, dict(strong=int(strong.sum()),
                                    stable_given_strong=int((strong & same_branch).sum()),
                                    small_steps_given_strong=int((strong & small_steps).sum()))


def phase_summary(reference, predicted, relative_floor):
    cutoff = relative_floor*np.abs(reference).max(axis=(1, 2), keepdims=True)
    paths = {arm: branch_path(reference, ports, cutoff) for arm, ports in predicted.items()}
    common = np.logical_and.reduce([data[1] for data in paths.values()])
    weight = np.abs(reference[-1])**2
    active_weight = weight[common].sum()

    def fraction(mask):
        return float(weight[common & mask].sum()/active_weight) if active_weight else None

    def mean_on_common(values):
        return float(np.sum(weight[common]*values[common])/active_weight) if active_weight else None

    output = dict(relative_floor=relative_floor, channels=int(common.size), common_count=int(common.sum()),
                  common_final_frequency_energy=float(active_weight/max(weight.sum(), 1.e-300)), arms={})
    for arm, (branch, safe, turns, filters) in paths.items():
        changed = branch != 0
        excursion = np.ptp(turns, axis=0)
        output['arms'][arm] = dict(individual_count=int(safe.sum()), **filters,
                                   any_crossing=fraction(changed.any(axis=0)),
                                   final_crossing=fraction(changed[-1]),
                                   crossing_curve=[fraction(mask) for mask in changed],
                                   final_mean_absolute_turns=mean_on_common(np.abs(turns[-1])),
                                   energy_fraction_full_turn_excursion=fraction(excursion >= 1.),
                                   complex_error_curve=[float(np.linalg.norm(z-w)/np.linalg.norm(w))
                                                        for z, w in zip(predicted[arm], reference, strict=True)])
    if 'warm' in paths:
        warm_crosses = paths['warm'][0][-1] != 0
        transitions = {}
        for arm, (branch, _, _, _) in paths.items():
            if arm == 'warm':
                continue
            crosses = branch[-1] != 0
            transitions[arm] = dict(warm_only=fraction(warm_crosses & ~crosses),
                                    candidate_only=fraction(~warm_crosses & crosses),
                                    both=fraction(warm_crosses & crosses))
        output['final_cut_transitions_from_warm'] = transitions
    return output, common, {arm: data[0] for arm, data in paths.items()}


def phase_decomposition(reference, coarse, predictions, relative_floor):
    """Add phase increments on the common set where each quotient can be tracked."""
    cutoff = relative_floor*np.abs(reference).max(axis=(1, 2), keepdims=True)
    _, common, grid_turns, _ = branch_path(reference, coarse, cutoff)
    arms = {}
    for arm, predicted in predictions.items():
        _, original_safe, total_turns, _ = branch_path(reference, predicted, cutoff)
        _, material_safe, material_turns, _ = branch_path(coarse, predicted, cutoff)
        common &= original_safe & material_safe
        arms[arm] = (total_turns, material_turns)

    weight = np.abs(reference[-1])**2
    shared_weight = weight[common].sum()
    output = dict(relative_floor=relative_floor, common_count=int(common.sum()), channels=int(common.size),
                  common_final_frequency_energy=float(shared_weight/max(weight.sum(), 1.e-300)), arms={})
    if shared_weight == 0.:
        return output
    normalized_weight = weight[common]/shared_weight
    for arm, (total_turns, material_turns) in arms.items():
        closure = float(np.max(np.abs((total_turns-material_turns-grid_turns)[:, common])))
        if closure > 1.e-12:
            raise RuntimeError(f"Trackable phase increments failed to add for {arm}: {closure:g}")
        output['arms'][arm] = dict(max_turn_closure=closure,
                                   total_mean_absolute_net_turns=float(np.abs(total_turns[-1][common]) @
                                                                       normalized_weight),
                                   warm_or_candidate_vs_coarse_mean_absolute_net_turns=float(
                                       np.abs(material_turns[-1][common]) @ normalized_weight),
                                   coarse_vs_fine_mean_absolute_net_turns=float(
                                       np.abs(grid_turns[-1][common]) @ normalized_weight))
    return output


def plot(output, electrical, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (error, paths) = plt.subplots(1, 2, figsize=(9.8, 3.65), layout='constrained')
    peak_crossing = 0.
    for arm, row in result['arms'].items():
        label, color, style = STYLE[arm]
        error.plot(electrical, row['complex_error_curve'], linewidth=1.6, color=color, label=label, ls=style)
        if result['common_count']:
            share = np.asarray(row['crossing_curve'])*100
            paths.plot(electrical, share, linewidth=1.6, color=color, ls=style)
            peak_crossing = max(peak_crossing, float(share.max()))
    error.set(xlabel=r'Electrical size $L/\lambda$', ylabel='Relative complex-field error')
    limit = max(1., peak_crossing*1.16)
    paths.set(xlabel=r'Electrical size $L/\lambda$', ylabel='Energy past a principal phase cut (%)',
              ylim=(-.04*limit, limit))
    paths.set_title(f"{result['common_count']}/{result['channels']} shared channels · "
                    f"{result['common_final_frequency_energy']:.1%} of final reference energy", fontsize=9)
    error.legend(frameon=False, fontsize=8)
    for axes in (error, paths):
        axes.grid(alpha=.18)
    fig.suptitle('Lossless frequency sweep on independently held transmitters')
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'frequency_phase.{suffix}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def save_phase_analysis(output, electrical, reference, predictions, tx_index, rx_index):
    reports = []
    for relative_floor in FLOORS:
        result, common, branch = phase_summary(reference, predictions, relative_floor)
        reports.append(result)
        if relative_floor == .10:
            _atomic_npz(output/'original_ports.npz', electrical=electrical, reference=reference, common=common,
                        tx_index=tx_index, rx_index=rx_index, **predictions,
                        **{name+'_branch': value for name, value in branch.items()})
            plot(output, electrical, result)
    return reports


def coarse_control(args):
    evidence = json.loads((args.from_sweep/'FREQUENCY_PHASE.json').read_text(encoding='utf-8'))
    if (evidence['case_id'], evidence['side']) != (args.case, args.side):
        raise ValueError('The reference sweep used a different case or reconstruction grid')
    archive = load_offline(args.data, args.case, args.side)
    band = archive.high
    with np.load(args.from_sweep/'original_ports.npz', allow_pickle=False) as data:
        if not (np.array_equal(data['tx_index'], band.heldout_index) and np.array_equal(data['rx_index'], band.rx_index)):
            raise ValueError('The reference sweep used a different set of held ports')
        frequencies, reference = data['electrical'], data['reference']
        predictions = {arm: data[arm] for arm in ARMS}
    controls, paid = [], []
    begun = perf_counter()
    for i, frequency in enumerate(frequencies):
        at = perf_counter()
        response, record = predict(archive.material, args.side, frequency, band.heldout_angles, band.rx_angles)
        controls.append(response)
        paid.append(dict(electrical=float(frequency), wall_s=perf_counter()-at, **record))
        print(f'{i+1}/{len(frequencies)} {frequency:g}λ coarse material control {paid[-1]["wall_s"]:.2f}s', flush=True)
    predictions['coarse_truth'] = np.asarray(controls)
    decomposed = [phase_decomposition(reference, predictions['coarse_truth'],
                                      {arm: predictions[arm] for arm in ARMS}, floor) for floor in FLOORS]
    reports = save_phase_analysis(args.out, frequencies, reference, predictions, band.heldout_index, band.rx_index)
    _atomic_json(args.out/'FREQUENCY_PHASE.json', _json_ready(dict(
        case_id=args.case, side=args.side, fine_side=evidence['fine_side'], from_sweep=str(args.from_sweep),
        coarse_forwards=paid, wall_s=perf_counter()-begun, frequencies=frequencies, floors=reports,
        phase_decomposition=decomposed,
        protocol='Pixel-averaged truth at the reconstruction grid, compared on shared held ports with the sealed sweep.')))


def actual_midband_control(args):
    """Reuse real fine/coarse reference fields and sweep the non-oracle paid routes."""
    names = ("direct", "intermediate_first", "intermediate_second")
    field = load_offline(args.data, args.case, args.side).high
    with np.load(args.paid_warm, allow_pickle=False) as stored:
        materials = {"warm": stored["material_after_hop"]}
    for name in names:
        route = args.midband_replay/name
        receipt = json.loads((route/"ONLINE.json").read_text(encoding="utf-8"))
        if not receipt["stages"][-1]["selected"]["qualified"]:
            raise ValueError(f"The route {name} needs a qualified original endpoint")
        with np.load(route/"stage_2.npz", allow_pickle=False) as stored:
            materials[name] = stored["material"]
    with np.load(args.phase_reference, allow_pickle=False) as stored:
        if not (np.array_equal(stored["tx_index"], field.heldout_index)
                and np.array_equal(stored["rx_index"], field.rx_index)):
            raise ValueError("The fixed warm path and reference need the same unseen ports")
        electrical, reference, coarse = (stored[k] for k in ("electrical", "reference", "coarse_truth"))
    predictions = {name: [] for name in materials}
    evidence = []
    started = perf_counter()
    points = args.out/"points"
    signatures = points/"fixed_materials.npz"
    frozen = dict(electrical=electrical, **materials)
    if signatures.is_file():
        with np.load(signatures, allow_pickle=False) as prior:
            if not all(np.array_equal(prior[name], value) for name, value in frozen.items()):
                raise ValueError("Existing paid forward points come from a different material path")
    else:
        _atomic_npz(signatures, **frozen)

    for index, frequency in enumerate(electrical):
        path = points/f"{index:02d}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                values = {name: archive[name] for name in materials}
                row = json.loads(archive["receipt"].item())
        else:
            at = perf_counter()
            values, solves = {}, {}
            for name, material in materials.items():
                values[name], solves[name] = predict(material, args.side, frequency,
                                                     field.heldout_angles, field.rx_angles)
            row = dict(electrical=float(frequency), candidates=solves, wall_s=perf_counter()-at)
            _atomic_npz(path, **values, receipt=np.asarray(json.dumps(_json_ready(row))))
            print(f"{index+1}/{len(electrical)} {frequency:g}λ non-oracle forwards {row['wall_s']:.2f}s",
                  flush=True)
        evidence.append(row)
        for name, values_in_order in predictions.items():
            values_in_order.append(values[name])

    predictions = {name: np.asarray(array) for name, array in predictions.items()}
    report = save_phase_analysis(args.out, electrical, reference, predictions, field.heldout_index, field.rx_index)
    coarse_report = [phase_summary(coarse, predictions, floor)[0] for floor in FLOORS]
    route_pairs = {name: [phase_summary(reference, {"warm": predictions["warm"], name: predictions[name]}, f)[0]
                          for f in FLOORS] for name in names}
    _atomic_json(args.out/"FREQUENCY_PHASE.json", _json_ready(dict(
        case_id=args.case, side=args.side, reference=str(args.phase_reference), electrical=electrical,
        paid_warm=str(args.paid_warm), route_directory=str(args.midband_replay), wall_s=perf_counter()-started,
        original_forwards=evidence, floors=report, coarse_reference_floors=coarse_report,
        pairwise_fine_reference=route_pairs, protocol="Fixed non-oracle states and independently held ports.")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--side', type=int, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--fixed-hop', type=Path)
    source.add_argument('--from-sweep', type=Path, help='Add the pixel-averaged coarse material control')
    source.add_argument('--midband-replay', type=Path, help='Use the three closed non-oracle midband routes')
    parser.add_argument('--paid-warm', type=Path)
    parser.add_argument('--phase-reference', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.case.startswith('large_development_'):
        parser.error('This audit uses a sealed development pair')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.from_sweep:
        return coarse_control(args)
    if args.midband_replay:
        if args.paid_warm is None or args.phase_reference is None:
            parser.error('The route sweep needs --paid-warm and --phase-reference')
        return actual_midband_control(args)
    materials = load_sealed_materials(args.fixed_hop)
    scale = int(args.case.split('__')[-1][:-1])
    fine = SCALES[scale]['fine']
    archived = load_offline(args.data, args.case, fine)
    bands = archived.bands
    if (not np.array_equal(bands[0].heldout_index, bands[1].heldout_index)
            or not np.array_equal(bands[0].rx_index, bands[1].rx_index)):
        raise ValueError('The endpoints do not share held transmitters and receiver angles')
    tx, rx = bands[1].heldout_angles, bands[1].rx_angles
    electrical = np.linspace(bands[0].electrical, bands[1].electrical, 33)
    checkpoints = args.out/"points"
    signature = checkpoints/"fixed_materials.npz"
    fixed = dict(case=np.asarray(args.case), side=np.asarray(args.side), electrical=electrical,
                 tx_index=bands[1].heldout_index, rx_index=bands[1].rx_index, fine_material=archived.material,
                 low_reference=bands[0].y_holdout_clean, high_reference=bands[1].y_holdout_clean, **materials)
    if signature.is_file():
        with np.load(signature, allow_pickle=False) as prior:
            if not all(np.array_equal(prior[key], value) for key, value in fixed.items()):
                raise ValueError("The saved frequency points belong to different fixed materials or ports")
    else:
        _atomic_npz(signature, **fixed)
    reference, predictions, evidence = [], {arm: [] for arm in ARMS}, []
    begun = perf_counter()
    restored = 0
    for i, frequency in enumerate(electrical):
        at = perf_counter()
        checkpoint = checkpoints/f"{i:02d}.npz"
        if checkpoint.is_file():
            with np.load(checkpoint, allow_pickle=False) as saved:
                reference.append(saved["reference"])
                for arm in ARMS:
                    predictions[arm].append(saved[arm])
                evidence.append(json.loads(saved["receipt"].item()))
            restored += 1
            continue
        if i in (0, len(electrical)-1):
            endpoint = bands[0 if i == 0 else 1]
            exact = endpoint.y_holdout_clean
            receipt = dict(origin='archived fine-grid acquisition', max_residual=float(
                np.max(endpoint.source_relative_residual[np.isin(endpoint.source_index, endpoint.heldout_index)])))
        else:
            exact, receipt = predict(archived.material, fine, frequency, tx, rx)
        reference.append(exact)
        row = dict(electrical=float(frequency), fine=receipt, candidates={})
        for arm, material in materials.items():
            observed, paid = predict(material, args.side, frequency, tx, rx)
            predictions[arm].append(observed)
            row['candidates'][arm] = paid
        row['wall_s'] = perf_counter()-at
        evidence.append(row)
        _atomic_npz(checkpoint, reference=exact, receipt=np.asarray(json.dumps(_json_ready(row))),
                    **{arm: values[-1] for arm, values in predictions.items()})
        print(f'{i+1}/{len(electrical)} {frequency:g}λ original forwards {row["wall_s"]:.2f}s', flush=True)

    reference = np.asarray(reference)
    predictions = {arm: np.asarray(values) for arm, values in predictions.items()}
    reports = save_phase_analysis(args.out, electrical, reference, predictions, bands[1].heldout_index, bands[1].rx_index)
    _atomic_json(args.out/'FREQUENCY_PHASE.json', _json_ready(dict(
        case_id=args.case, side=args.side, fine_side=fine, fixed_hop=str(args.fixed_hop),
        original_forwards=evidence, wall_s=perf_counter()-begun, frequencies=electrical, floors=reports,
        original_point_wall_s=sum(row["wall_s"] for row in evidence), restored_points=restored,
        protocol='Offline lossless frequency path of fixed materials. Full nested discrete paths on shared held ports.')))


if __name__ == '__main__':
    main()
