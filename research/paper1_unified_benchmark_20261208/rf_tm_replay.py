"""Run the common RF acquisitions on the nine existing 350-MHz TM targets."""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from time import perf_counter

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'
sys.dont_write_bytecode = True

import numpy as np

from rf_acquire import (Acquirer, Reference, archive, build_case, memory)
from rf_observation import REGIMES, ROOT, SIGMA, load_observation, sym, upper
from rf_score import export, rms, score_packet
from rf_solt_noise import loss_from_maps
from rf_verify import verify


PORT_ASSETS = ROOT / '.artifacts/port_maxwell_20261203'
OUTPUT = ROOT / '.artifacts/paper1_unified_benchmark_20261208/rf_tm'
SOURCES = (
    ('reference', PORT_ASSETS / 'w2_classical_graft/data_v2',
     ('pm2_001__nom', 'pm2_002__nom', 'pm2_003__nom', 'pm2_004__nom')),
    ('nonlinear', PORT_ASSETS / 'report_revision/nonlinear/data',
     ('nl01_small_dots', 'nl02_ring', 'nl03_lbar', 'nl04_shell', 'nl05_double')),
)
FREQUENCY_HZ = 350_000_000.
FREQUENCIES_HZ = np.array([FREQUENCY_HZ])


@dataclass(frozen=True)
class TMSource:
    material_id: str
    group: str
    reference: Reference


def load_sources():
    items = {}
    for family, root, scenarios in SOURCES:
        physical = root / 'offline_truth_and_circuit.npz'
        metadata = root / 'fit_observations.npz'
        with np.load(metadata, allow_pickle=False) as fit, np.load(physical, allow_pickle=False) as sealed:
            band = 0
            frequency = float(fit['frequency_hz'])
            if 'frequencies_hz' in sealed:
                band, = np.flatnonzero(sealed['frequencies_hz'] == frequency)
            if frequency != FREQUENCY_HZ or float(fit['Z_ref_ohm']) != 50.:
                raise ValueError('Expected the archived 350-MHz, 50-ohm TM physical experiment.')
            z0, u0 = (sealed[key][band] for key in ('Z_b', 'U_b'))
            n = len(z0)
            if n != 16 or not np.allclose(np.linalg.inv(z0), u0, rtol=1e-11, atol=1e-13):
                raise ValueError('The common normalized TM background impedance chart is inconsistent.')
            parents = fit['material_ids']
            indices = [np.flatnonzero(fit['scenario_ids'] == scenario).item() for scenario in scenarios]
            for i in indices:
                case = str(parents[i])
                if case in items:
                    raise ValueError(f'Material {case} was counted more than once.')
                source_id = str(fit['observation_ids'][i])
                if '__350mhz__' not in source_id or source_id != str(sealed['observation_ids'][i, band]):
                    raise ValueError('The raw training ID does not match the parent and frequency of the saved field.')
                sensed_u = u0 + sealed['delta_U'][i, band]
                if not np.allclose(sensed_u, sealed['U_t'][i, band], rtol=1e-11, atol=1e-13):
                    raise ValueError(f'{source_id} target admittance fails its original increment identity.')
                archived_z = np.linalg.inv(sensed_u)
                if 'Z_t' in sealed and not np.allclose(archived_z, sealed['Z_t'][i, band], rtol=1e-11, atol=1e-13):
                    raise ValueError(f'{source_id} independently saved target impedance disagrees.')
                z1 = sym(archived_z)
                reciprocal_projection = float(np.linalg.norm(z1-archived_z)/np.linalg.norm(archived_z))
                if reciprocal_projection > 1e-10:
                    raise ValueError(f'{source_id} is outside the archived reciprocal numerical precision.')
                provenance = {'reference': str(physical.relative_to(ROOT)),
                              'observation_id': source_id, 'scenario': str(fit['scenario_ids'][i]),
                              'frequency_hz': frequency, 'z_ref_ohm': 50., 'fine_side': int(fit['fine_side']),
                              'physical_port_count': n, 'second_mesh_active_rf_reference': False,
                              'reciprocal_projection_relative': reciprocal_projection,
                              'comparison': 'Archived fine Maxwell board matrices, new numerical RF overlay'}
                reference = Reference(z0[None], z1[None], None, np.arange(n), np.zeros_like(z0[None]),
                                      np.zeros((1,0,0)), provenance)
                items[case] = TMSource(case, family, reference)
    if len(items) != 9:
        raise ValueError('Expected exactly four reference and five nonlinear mother materials.')
    return items


def save_results(items, cases, output, *, rescore=False):
    complete = []
    for case in cases:
        source = items[case]
        for regime in REGIMES:
            name = f'{case}__{regime}'
            destination = output / 'audits' / f'{name}__mechanisms'
            if destination.with_suffix('.json').is_file() and not rescore:
                complete.extend(json.loads(destination.with_suffix('.json').read_text()))
                continue
            legal = output / 'legal' / f'{name}.npz'
            if not legal.exists():
                raise FileNotFoundError(f'No paid 350-MHz spectrum for {name}.')
            rows = score_packet(legal, output)
            law = Acquirer(source.reference, case, regime, 0, hardware_frequency=1.)
            data = archive(legal)
            audit = json.loads(str(data['metadata']))
            for row in rows:
                method = row['method']
                row.update(physics='2D TM', family=source.group, frequency_hz=FREQUENCY_HZ,
                           source_observation_id=source.reference.manifest['observation_id'],
                           active_port_count=law.n, reference_independent_mesh_pair=False,
                           calibration_wall_s=audit['methods'][method]['seconds'],
                           current_vna_seconds=audit['seconds_per_frequency'])
                if method in ('oracle', 'stale_solt', 'per_port_refresh') and row['bands']:
                    observation = load_observation(case, regime, method, output)
                    row['bands'][0].update(loss_from_maps(observation, 0, law.zt, law, method, data))
            export(rows, destination)
            complete.extend(rows)
            print(f'{name} scored {len(rows)} paid RF routes', flush=True)
    return complete


def save_physical_signal_scales(items, output):
    """Change the material and the target-period shunt one at a time."""
    rows = []
    for case, source in items.items():
        a = Acquirer(source.reference, case, 'R3', 0, hardware_frequency=1.)
        w_base = a.absolute_t.apply(a.ub+a.pb)
        w_material = a.absolute_t.apply(a.ut+a.pb)
        w_both = a.absolute_t.apply(a.ut+a.pt)
        material = upper(w_material-w_base)
        pad = upper(w_both-w_material)
        rows.append({'case': case, 'family': source.group, 'frequency_hz': FREQUENCY_HZ,
                     'material_increment_frobenius': float(np.linalg.norm(a.ut-a.ub)),
                     'target_shunt_jump_over_material_frobenius': float(np.linalg.norm(a.pt-a.pb)/np.linalg.norm(a.ut-a.ub)),
                     'material_wave_sigma': rms(material)/SIGMA, 'target_shunt_wave_sigma': rms(pad)/SIGMA,
                     'wave_direction_real_cosine': float(np.vdot(material,pad).real /
                                                        (np.linalg.norm(material)*np.linalg.norm(pad)))})
    with (output/'physical_signal_scales.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('all','acquire','score'), default='all')
    parser.add_argument('--case', nargs='+')
    parser.add_argument('--rescore', action='store_true')
    args = parser.parse_args()
    items = load_sources()
    cases = tuple(items) if not args.case else tuple(args.case)
    if not set(cases) <= set(items) or len(set(cases)) != len(cases):
        parser.error('Use distinct registered material IDs.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inventory = {case: {'group': item.group, **item.reference.manifest} for case,item in items.items()}
    (OUTPUT/'reference_inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    save_physical_signal_scales(items, OUTPUT)
    memory.reserve_mac_memory_slot('Sixteen-port, 350-MHz TM RF calibration replay')
    if args.mode != 'score':
        for case in cases:
            source = items[case]
            for regime in REGIMES:
                name = f'{case}__{regime}'
                if all((OUTPUT/folder/f'{name}.{suffix}').is_file()
                       for folder,suffix in (('legal','npz'), ('sealed','npz'), ('audits','json'))):
                    continue
                started = perf_counter()
                result = build_case(case, regime, source.reference, OUTPUT,
                                    frequencies=FREQUENCIES_HZ, hardware_frequencies=(1.,))
                failures = {m: row['reason'] for m,row in result['methods'].items() if row['failed']}
                print(name, f'{perf_counter()-started:.2f} s', failures, flush=True)
    verification = verify(OUTPUT, cases)
    if args.mode != 'acquire':
        results = save_results(items, cases, OUTPUT, rescore=args.rescore)
        if not args.case:
            export(results, OUTPUT/'mechanisms')
    if not args.case:
        verification['physical_frequency_hz'] = FREQUENCY_HZ
        verification['independent_second_mesh'] = False
        (OUTPUT/'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    print(json.dumps(verification, indent=2), flush=True)


if __name__ == '__main__':
    main()
