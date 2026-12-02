"""Summarize source, numerical convergence and actual campaign effort."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from prepare_observations import TASK, load, write


def summary(values):
    return dict(min=min(values),median=median(values),max=max(values),total=sum(values)) if values else None


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def manifest(root):
    selected=list((root/'online_predictions').glob('*/*/trace.json'))
    methods=defaultdict(list)
    for path in selected:
        trace=json.loads(path.read_text())
        method=path.parent.name
        cohort=path.parent.parent.name[0]
        methods[(cohort,method)].append(trace)
    run={}
    for (cohort,method),records in sorted(methods.items()):
        stages=Counter()
        offered,improved,final=Counter(),Counter(),Counter()
        for record in records:
            for event in record['events']:
                if event.get('kind')!='physical_audit' or not event.get('eligible'):
                    continue
                stage=event.get('stage')
                stages[stage]+=1
                if stage=='topology':
                    name=event.get('event','unlabeled')
                    offered[name]+=1
                    if event.get('selected'):
                        improved[name]+=1
                    if event.get('serial')==record.get('selected_audit'):
                        final[name]+=1
        run.setdefault(cohort,{})[method]=dict(lanes=len(records),
            budget_s=Counter(r['wall_budget_s'] for r in records),
            wall_s=summary([r['wall_actual_s'] for r in records]),
            cpu_s=summary([r['cpu_actual_s'] for r in records]),
            selected_s=summary([r['selected_wall_s'] for r in records if r.get('selected_wall_s') is not None]),
            overrun_count=sum(r['wall_actual_s']>r['wall_budget_s'] for r in records),
            stop_reasons=Counter(r['stop'] for r in records),
            eligible_physical_audit_stages=stages,eligible_topology_events=offered,
            temporarily_selected_topology_events=improved,final_topology_events=final)
    return run


def write_reference(root,destination):
    source=root/'sealed'/'cohort.json'
    if not source.is_file():
        return
    rows=[]
    for record in json.loads(source.read_text()):
        eps=[obj['epsilon'] for obj in record['geometry']['loops'] if obj['epsilon']>1]
        row=dict(id=record['id'],family=record['geometry']['family'],
                 diameter_waves=record['geometry']['diameter_waves'],degree=record['fine']['element_order'],
                 wave_points=record['fine']['elements_per_wave'], state_dofs=record['fine']['dofs'],
                 eps_min=min(eps),eps_max=max(eps),refinement_passed=record['reference_target_passed'])
        for pol in ('tm','te'):
            for mode,error in record['convergence'][pol].items():
                row[f'{mode}_{pol}']=error
            row[f'algebra_residual_{pol}']=record['fine']['residual'][pol]
        rows.append(row)
    path=destination/'fresh_reference.csv'
    with path.open('w') as output:
        writer=csv.DictWriter(output,fieldnames=tuple(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write(destination/'fresh_reference.json',dict(count=len(rows),
          material_count_by_family=Counter(row['family'] for row in rows),
          wave_diameter=summary([row['diameter_waves'] for row in rows]),
          min_epsilon=min(row['eps_min'] for row in rows),max_epsilon=max(row['eps_max'] for row in rows),
          state_dofs=summary([row['state_dofs'] for row in rows]),
          reference_1_percent_failures=[row['id'] for row in rows if not row['refinement_passed']],
          full_complex_difference={p:summary([row[f'full_{p}'] for row in rows]) for p in ('tm','te')},
          double_complex_difference={p:summary([row[f'double_{p}'] for row in rows]) for p in ('tm','te')}))


def write_spectra(root,destination):
    source=root/'spectra'/'fresh'/'index.json'
    cohort_path=root/'sealed'/'cohort.json'
    if not source.is_file() or not cohort_path.is_file():
        return
    cohort={row['id']:row for row in json.loads(cohort_path.read_text())}
    rows=[]
    for spectrum in json.loads(source.read_text()):
        identifier=spectrum['id']
        specimen=cohort[identifier]
        view=next(row for row in specimen['observations'] if row['id'].endswith('_f05'))
        fit=np.ix_(view['tx'],view['rx'])
        reference=load(root/'sealed'/f'{identifier}_all.npz')
        spectra=load(root/'spectra'/'fresh'/f'{identifier}.npz')
        controls=spectrum['sensitivity']
        actual={}
        for pol in ('tm','te'):
            truth=reference[f'truth_{pol}'][fit]
            actual[pol]=float(np.linalg.norm(spectra[pol]-truth)/np.linalg.norm(truth))
        rows.append(dict(id=identifier,family=specimen['geometry']['family'],
                         shape_modes=spectrum['shape_modes'],
                         all_tm_visible=controls['tm']['above_noise'],
                         mix_a_visible=controls['fold_a']['above_noise'],
                         mix_b_visible=controls['fold_b']['above_noise'],
                         weak_tm_gain_a=controls['fold_a']['weak_gain_ratio'],
                         weak_tm_gain_b=controls['fold_b']['weak_gain_ratio'],
                         qualified_both_folds=spectrum['two_folds_pass'],
                         known_geometry_forward_error=actual))
    payload=dict(rows=rows,count=len(rows),
                 qualified=sum(r['qualified_both_folds'] for r in rows),
                 both_improve_weak=sum(min(r['weak_tm_gain_a'],r['weak_tm_gain_b'])>1 for r in rows),
                 both_weak_improve_at_least_20pct=sum(min(r['weak_tm_gain_a'],r['weak_tm_gain_b'])>=1.2 for r in rows),
                 weak_ratios={fold:summary([row[f'weak_tm_gain_{fold}'] for row in rows]) for fold in 'ab'},
                 known_geometry_error={pol:summary([row['known_geometry_forward_error'][pol] for row in rows])
                                       for pol in ('tm','te')})
    write(destination/'spectra_fresh.json',payload)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,default=TASK/'run')
    cli.add_argument('--out',type=Path,default=TASK/'evidence')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    matrix=args.run/'matrix_ledger.jsonl'
    ledger=jsonlines(matrix)
    starts=[r for r in ledger if r['kind']=='case_shared_startup']
    arms=[r for r in ledger if r['kind']=='arm_start']
    stops=[r for r in ledger if r['kind']=='arm_end']
    load=[r['mac_load'][0] for r in arms if r.get('mac_load')]
    payload=dict(lanes_ended=len(stops),methods=manifest(args.run),
                 task_cpu_s=summary([r['solver_cpu_s'] for r in stops if r.get('solver_cpu_s') is not None]),
                 task_wall_s=summary([r['solver_wall_s'] for r in stops if r.get('solver_wall_s') is not None]),
                 mac_one_minute_load=summary(load),
                 shared_case_start_count=len(starts),
                 shared_case_time_events=starts,
                 failed=[r for r in ledger if 'failure' in r['kind']])
    write(args.out/'campaign_cost.json',payload)
    write_reference(args.run,args.out)
    write_spectra(args.run,args.out)


if __name__=='__main__':
    main()
