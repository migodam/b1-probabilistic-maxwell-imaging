"""Verify charged timing prefixes and winning numeric files without reading truth."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def timing_verdict(trajectory):
    eligible = [event for event in trajectory['events']
                if event['kind'] == 'physical_audit' and event['eligible']]
    if any(event['audit_completed_wall_s'] > trajectory['wall_budget_s'] for event in eligible):
        raise ValueError('an audit beyond the fixed wall clock was considered eligible')
    for prefix in trajectory['prefixes']:
        candidates = [event for event in eligible
                      if event['audit_completed_wall_s'] <= prefix['wall_budget_s']]
        best = min(candidates, key=lambda event: (event['objective'], event['serial'])) if candidates else None
        if len(candidates) != prefix['audits']:
            raise ValueError('a strict prefix has the wrong count')
        if prefix['selected_audit'] != (None if best is None else best['serial']):
            raise ValueError('a strict prefix fails exact TRAIN minimum selection')
        if prefix['selected_objective'] != (None if best is None else best['objective']):
            raise ValueError('a strict prefix has the wrong winning objective')
        if prefix['selected_wall_s'] != (None if best is None else best['audit_completed_wall_s']):
            raise ValueError('a strict prefix has the wrong winning time')
    if trajectory['prefixes'][-1]['selected_audit'] != trajectory['selected_audit']:
        raise ValueError('reported endpoint is different from the last strict prefix')
    return len(eligible)


def verify_numeric(output, trajectory):
    selected = trajectory['selected_audit']
    if selected is None:
        if (output / 'selected.npz').exists():
            raise ValueError('unselected archive has an endpoint file')
        return
    with (np.load(output / 'selected.npz', allow_pickle=False) as selected_file,
          np.load(output / 'candidates' / f'{selected:04d}.npz', allow_pickle=False) as snapshot):
        if int(selected_file['selected_audit']) != selected:
            raise ValueError('selected numerical archive has the wrong audit index')
        if float(selected_file['objective']) != trajectory['selected_objective']:
            raise ValueError('selected numerical archive has the wrong objective')
        keys = {'epsilon', 'k0', 'objective', 'audit_wall_s'}
        train = {f'train_prediction_{pol.lower()}' for pol in trajectory['polarizations']}
        keys |= train
        if trajectory['method'] == 'bie':
            keys |= {'points', 'offsets', 'parent', 'panels'}
            revision = trajectory.get('method_revision')
            if revision is not None:
                keys.add('method_revision')
                if selected_file['method_revision'].item() != revision:
                    raise ValueError('selected numerical archive has the wrong method revision')
        for key in sorted(keys):
            if not np.array_equal(selected_file[key], snapshot[key]):
                raise ValueError(f'selected numerical archive differs from candidate at {key}')
        for key in train:
            if selected_file[key].dtype != np.complex128 or not np.isfinite(selected_file[key]).all():
                raise ValueError(f'{key} is not finite double-complex')


def total(run):
    records = [json.loads(line) for line in (run / 'matrix_ledger.jsonl').read_text().splitlines()]
    successes = [row for row in records if row['kind'] == 'arm_end' and row['exit_code'] == 0]
    failures = [row for row in records if row['kind'] == 'arm_failure']
    shared = [row for row in records if row['kind'] == 'case_shared_startup']
    summaries = defaultdict(list)
    topology_events = defaultdict(Counter)
    errors = []
    for row in sorted(successes, key=lambda item: (item['alias'], item['arm'])):
        output = run / 'online_predictions' / row['alias'] / row['arm']
        trace = json.loads((output / 'trace.json').read_text())
        try:
            count = timing_verdict(trace)
            verify_numeric(output, trace)
        except (FileNotFoundError, KeyError, ValueError) as error:
            errors.append(dict(alias=row['alias'], arm=row['arm'], error=str(error)))
            continue
        summaries[row['arm']].append(dict(
            alias=row['alias'], charged_wall_s=trace['wall_actual_s'],
            charged_cpu_s=trace['cpu_actual_s'], budget_s=trace['wall_budget_s'],
            eligible_physical_audits=count, endpoint=trace['selected_audit'], stop=trace['stop']))
        if trace['method'] == 'bie':
            for event in trace['events']:
                if event['kind'] == 'event_batch':
                    for name in event.get('proposed', []):
                        topology_events[name]['proposed'] += 1
                if event.get('stage') != 'topology' or 'event' not in event:
                    continue
                bucket = topology_events[event['event']]
                if event['kind'] == 'physical_audit':
                    bucket['completed_full_wave_audits'] += 1
                    bucket['eligible_full_wave_audits'] += int(event['eligible'])
                    bucket['incumbent_improvements'] += int(event['selected'])
                elif event['kind'] == 'geometry_rejected':
                    bucket['geometry_rejections'] += 1
                elif event['kind'] == 'audit_failed':
                    bucket['failed_full_wave_audits'] += 1
    planned = {(row['alias'], arm) for row in records if row['kind'] == 'case_plan' for arm in row['arms']}
    completed = {(row['alias'], row['arm']) for row in successes}
    phase_totals = Counter(row['alias'][0] for row in successes)
    return dict(completed_successes=len(successes), recorded_arm_failures=failures,
                timing_and_numeric_errors=errors, per_arm=dict(summaries),
                case_count=len({alias for alias, _ in completed}), completed_by_cohort=phase_totals,
                planned_arm_count=len(planned), pending_planned_arms=sorted(planned - completed),
                topology_events=dict(topology_events),
                shared_startups=[dict(alias=r['alias'], wall_s=r['startup_wall_s'],
                                      cpu_s=r['startup_cpu_s']) for r in shared])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = total(args.run)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"{report['completed_successes']} arms checked, "
          f"{len(report['timing_and_numeric_errors'])} timing/numerical errors")
    raise SystemExit(bool(report['timing_and_numeric_errors']))


if __name__ == '__main__':
    main()
