"""Combine qualified native and independent forward records without fitting ports."""

import argparse
import json
from pathlib import Path

from study_data import RUN
from acquire import dump
from judge import load_rows
from materials import SHAPES
from preflight import write_table


def native_key(r):
    return r['shape'], r['pol'], r['formulation'], r['n']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    run = args.run
    primary = json.loads((run / 'stage1a_online_pulse.json').read_text())['rows']
    native = {native_key(r): r for r in primary}
    original_defects = [r for r in primary if not r['state_residual_qualified']]
    repeats = sorted((run / 'pulse_qualified_retime/stage1a_online_pulse').glob('*.json'))
    for alternative in repeats:
        r = json.loads(alternative.read_text())
        key = native_key(r)
        if r['state_residual_qualified'] and not native[key]['state_residual_qualified']:
            native[key] = {**r, 'replaced_unqualified_native_attempt': True}
    assert all(r['state_residual_qualified'] for r in native.values())
    native_rows = [{k: v for k, v in r.items() if k != 'repeats'} for r in native.values()]
    write_table(run / 'stage1a_native_qualified.csv', native_rows)
    dump(run / 'stage1a_native_qualified.json', dict(rows=list(native.values()),
                                                     original_unqualified_attempts=original_defects))
    fine = {(r['shape'], r['pol'], int(r['n'])): r for r in load_rows(run / 'stage1a_fine_pulse.csv')}
    compact = {(r['shape'], r['pol']): r for r in load_rows(
        run / 'forward_oracle_compact_all/forward_oracle.csv') if r['mode'] == 'four_by_four'}
    cut = {(r['shape'], r['pol']): r for r in load_rows(run / 'fine_projected_r3_q2_m1.csv')}
    comparisons = []
    for shape in SHAPES:
        for pol in ('TM', 'TE'):
            key = shape, pol
            for n in (32, 64):
                ref = fine[shape, pol, n]
                formulations = ('pulse', 'rt0') if n == 32 and pol == 'TE' else (('pulse',) if n == 32 else ('pulse_fft',))
                for model in formulations:
                    coarse = native[shape, pol, model, n]
                    comparison = dict(shape=shape, pol=pol, model=model, n=n,
                                      material_parameters=n*n, native_state_unknowns=coarse['state_dof'],
                                      native_wall_s=coarse['wall_s_median'], native_cpu_s=coarse['cpu_s_median'],
                                      native_residual=coarse['physical_residual'], material_L2=float(ref['material_L2']))
                    for part in ('train', 'source', 'receiver', 'both', 'full'):
                        comparison[f'fine_{part}'] = float(ref[part])
                        comparison[f'native_{part}'] = coarse[part]
                    comparisons.append(comparison)
            coarse, fitted = compact[key], cut[key]
            comparison = dict(shape=shape, pol=pol, model='adaptive_tensor', n=32, material_parameters=1040,
                              native_state_unknowns=int(coarse['unknowns']),
                              native_wall_s=float(coarse['setup_wall_s'])+float(coarse['solve_decode_wall_s']),
                              native_cpu_s=float(coarse['setup_cpu_s'])+float(coarse['solve_decode_cpu_s']),
                              native_residual=float(coarse['residual']), material_L2=float(fitted['material_L2']))
            for part in ('train', 'source', 'receiver', 'both', 'full'):
                comparison[f'fine_{part}'] = float(fitted['material_'+part])
                comparison[f'native_{part}'] = float(fitted['total_'+part])
            comparisons.append(comparison)
    write_table(run / 'stage1a_matrix.csv', comparisons)


if __name__ == '__main__':
    main()
