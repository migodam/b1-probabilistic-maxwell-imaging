"""Compute the declared forward and blind-inversion gates from saved arrays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from study_data import OLD_RUN, RUN, read_arrays, score_ports

from acquire import dump


FORWARD_OBJECTS = ('shell', 'sparse')
BLIND_OBJECTS = ('shell', 'corner_gap', 'sparse')
PROPOSED = 'subcell32_aniso_dbim'
REQUIRED_TE_CONTROLS = ('pulse32_cie_i', 'pulse32_dbim', 'rt032_cie_i',
                        'rt032_dbim', 'pulse64_dbim', 'subcell32_iso_dbim')


def load_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def forward_gate(run, prior, folder, variant):
    source = run / folder
    rows = load_rows(source / 'forward_oracle.csv')
    checks = {}
    for shape in FORWARD_OBJECTS:
        select = [r for r in rows if r['shape'] == shape and r['pol'] == 'TE'
                  and r['variant'] == f'{shape}_TE_{variant}_four_by_four']
        if len(select) != 1:
            raise ValueError(f'One auditable row is required for {variant} {shape}, got {len(select)}')
        row = select[0]
        exact = read_arrays(prior / 'offline' / f"{row['obs_id']}.npz")
        estimate = read_arrays(source / f"{row['variant']}.npz")
        ystar = exact['clean']
        assert np.array_equal(estimate['ref'], ystar)
        scores = score_ports(estimate['y'] - ystar, ystar, exact)
        for index, alias in (('train', 'train'), ('both', 'both'), ('full', 'full'),
                             ('source', 'new_tx'), ('receiver', 'new_rx')):
            assert abs(scores[index] - float(row['err_' + alias])) < 5e-13
        checks[shape] = dict(train=scores['train'], both=scores['both'],
                             algebra_residual=float(row['residual']), state_unknowns=int(row['unknowns']),
                             forward_cold_s=float(row['setup_wall_s']) + float(row['solve_decode_wall_s']),
                             full_scores=scores, archive=str(source.relative_to(run) / (row['variant'] + '.npz')))
    strict = max(max(r['train'], r['both']) for r in checks.values())
    qualified = max(r['algebra_residual'] for r in checks.values()) <= 1e-8
    return dict(folder=folder, variant=variant, four_ports_pass_8pct=bool(strict <= .08),
                four_ports_pass_5pct=bool(strict <= .05), algebra_qualified=qualified, cases=checks)


def morphology(shape, new, all_baselines):
    if shape == 'shell':
        min_rms = min(item['cavity_rms'] for item in all_baselines)
        return dict(enclosed=new['cavity_centroid_low_enclosed'],
                    air_area_80pct=new['cavity_air_fraction'] >= .8,
                    cavity_rms_reduction_10pct=new['cavity_rms'] <= .9 * min_rms,
                    baseline_failed_enclosure=any(not item['cavity_centroid_low_enclosed']
                                                   for item in all_baselines))
    if shape == 'corner_gap':
        highest = max(item['gap_and_strips_fraction'] for item in all_baselines)
        return dict(half_valid_sections=new['gap_and_strips_fraction'] >= .5,
                    gap_superior_10pp=new['gap_and_strips_fraction'] >= highest + .1)
    best = max((item['sparse_centers_distinct'], -item['sparse_false_bodies']) for item in all_baselines)
    new_c, new_neg_f = new['sparse_centers_distinct'], -new['sparse_false_bodies']
    return dict(four_centers=new_c == 4, no_extra_bodies=new_neg_f == 0,
                morphology_better=new_c >= best[0] + 1 or new_c >= best[0] and new_neg_f >= best[1] + 1)


def blind_gate(scored):
    public = ('material_L2', 'fine_both')
    result, complete = {}, True
    for shape in BLIND_OBJECTS:
        rows = {r['method']: r for r in scored if r['pol'] == 'TE' and r['shape'] == shape
                and r['metric'] == 'wall' and r['budget_s'] == 45. and r['allocation'] == 'born'}
        needed = set(REQUIRED_TE_CONTROLS) | {PROPOSED}
        missing = sorted(needed - set(rows))
        if missing:
            result[shape] = dict(missing=missing)
            complete = False
            continue
        new = rows[PROPOSED]
        options = [rows[method] for method in REQUIRED_TE_CONTROLS]
        changes = {}
        for metric in public:
            best = min(options, key=lambda row: row[metric])
            score, base = new[metric], best[metric]
            changes[metric] = dict(proposed=score, baseline=base, method=best['method'],
                                   relative_reduction=(1 - score/base) if base else None,
                                   absolute_reduction=base-score, win=score < base)
        shape_checks = morphology(shape, new, options)
        result[shape] = dict(effects=changes, all_endpoints_win=all(row['win'] for row in changes.values()),
                             dual_reduction_10pct=all(row['relative_reduction'] is not None
                                                       and row['relative_reduction'] >= .1
                                                       for row in changes.values()),
                             morphology_criteria=shape_checks, morphology_qualified=all(shape_checks.values()))
    stage_two = False
    if complete:
        paired_wins = all(row['all_endpoints_win'] for row in result.values())
        dual_pass = {name: row['dual_reduction_10pct'] and row['morphology_qualified']
                     for name, row in result.items()}
        stage_two = paired_wins and dual_pass['shell'] and (dual_pass['corner_gap'] or dual_pass['sparse'])
    return dict(stage2_authorized=stage_two, comparison='single_Born_start_45s_wall',
                complete_match=complete, diagnostic_materials=len(BLIND_OBJECTS),
                theoretical_best_one_sided_sign_p=2**-len(BLIND_OBJECTS), cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=OLD_RUN)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--forward', action='append', nargs=2, metavar=('FOLDER', 'VARIANT'), default=[])
    parser.add_argument('--blind', action='store_true')
    parser.add_argument('--primary-checkpoint', action='store_true')
    args = parser.parse_args()
    if args.forward:
        outcomes = [forward_gate(args.run, args.prior, folder, variant) for folder, variant in args.forward]
        dump(args.run / 'stage1a_gates.json', outcomes)
    if args.blind:
        result_file = 'stage1b_primary.json' if args.primary_checkpoint else 'stage1b_independent.json'
        data = json.loads((args.run / result_file).read_text())
        verdict = blind_gate(data['prefixes'])
        dump(args.run / 'stage1b_gate.json', verdict)


if __name__ == '__main__':
    main()
