"""Launch public-only inverse workers and seal completed predictions."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from contract import ARMS, VIEW_NAMES

ROOT = Path(__file__).resolve().parents[1]


def profile_for(forbidden, deny_write=()):
    lines = ['(version 1)', '(allow default)', '(deny network*)']
    for path in forbidden:
        lines.append(f'(deny file-read* file-write* (subpath {json.dumps(str(path.resolve()))}))')
    for path in deny_write:
        lines.append(f'(deny file-write* (subpath {json.dumps(str(path.resolve()))}))')
    return '\n'.join(lines)+'\n'


def preflight(profile, readable, private_files, output):
    probe = """
import errno, json, sys
from pathlib import Path
available, output, *deny = map(Path, sys.argv[1:])
available.read_bytes()
output.write_text('allowed')
def denied(path, mode):
    try:
        with path.open(mode):
            pass
    except OSError as issue:
        if issue.errno not in (errno.EACCES, errno.EPERM):
            raise
        return issue.errno
    raise SystemExit('Protected path was accessible for a disallowed operation')
print(json.dumps({'public_read': True, 'prediction_write': True,
                  'private_read_denied': all(denied(path, 'rb') for path in deny),
                  'n_private_checks': len(deny), 'public_write_denied': bool(denied(available, 'rb+'))}))
"""
    return json.loads(subprocess.check_output(
        ['/usr/bin/sandbox-exec', '-f', str(profile), sys.executable, '-B', '-c', probe,
         str(readable), str(output), *[str(p) for p in private_files]], text=True))


def run(public, private, output, budget, workers, mode, arms, limit):
    public, private, output = map(Path.resolve, (public, private, output))
    if any(a == b or a in b.parents for a, b in ((private, public), (private, output),
                                               (public, private), (output, private))):
        raise ValueError('Separate public, private and result directories are required')
    schedule = json.loads((public/'schedule.json').read_text())[:limit]
    output.mkdir(parents=True, exist_ok=True)
    logdir = output.parent/(output.name+'_logs')
    logdir.mkdir(exist_ok=True)
    if (output/'SEALED.json').exists():
        raise FileExistsError('Predictions are already sealed')
    if mode == 'blind' and (set(arms) != set(ARMS) or len(schedule) != 22):
        raise ValueError('The blind session must cover the frozen cohort and all arms')
    blocked = [private]
    if mode == 'blind':
        blocked += [ROOT/'development', ROOT/'blind_scores']
    gate_profile = logdir/'online.sb'
    protected = (public, ROOT/'code', ROOT/'nine_point.py', ROOT/'fine_forward.py', ROOT/'FROZEN_PROTOCOL_ZH.md')
    gate_profile.write_text(profile_for(blocked, deny_write=protected))
    probes = (private/'labels.json', private/f'{schedule[0]}_full05.npz',
              private/f'{schedule[0]}_material.npz')
    tested = preflight(gate_profile, public/'schedule.json', probes, logdir/'public_write_probe.txt')
    start = time.time()
    env = os.environ.copy()
    env.update({'PYTHONPATH': os.pathsep.join((str(ROOT/'code'), str(ROOT))),
                'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                'VECLIB_MAXIMUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'PYTHONDONTWRITEBYTECODE': '1'})
    running = []
    for ix in range(workers):
        path = logdir/f'worker_{ix}.log'
        with path.open('ab') as log:
            command = ['/usr/bin/sandbox-exec', '-f', str(gate_profile), sys.executable, '-B',
                       str(ROOT/'code'/'invert.py'), str(public), str(output), '--budget', str(budget),
                       '--workers', str(workers), '--worker', str(ix), '--arms', *arms]
            if limit is not None:
                command += ['--object-limit', str(limit)]
            running.append(subprocess.Popen(command, cwd=ROOT/'code', env=env, stdout=log, stderr=log))
    print(f'{mode}: launched {workers} isolated workers; expected predictions {len(schedule)*len(arms)*len(VIEW_NAMES)}', flush=True)
    statuses = [child.wait() for child in running]
    if any(statuses):
        raise RuntimeError(f'Worker failure {statuses}; see {logdir}')
    required = {f'{tag}_{view}_{arm}.npz' for tag in schedule for view in VIEW_NAMES for arm in arms}
    output_paths = {name.name for name in output.glob('*.npz')}
    if required != output_paths:
        raise RuntimeError(f'Incomplete workers: missing {len(required-output_paths)}, extras {len(output_paths-required)}')
    emission = [row for path in output.glob('emission_*.jsonl')
                for row in path.read_text().splitlines() if row]
    timing = {record['file']: record for line in emission if (record := json.loads(line))}
    if required != set(timing):
        raise RuntimeError('Incomplete output time accounting')
    for name in sorted(required):
        path = output/name
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    receipt = {'mode': mode, 'start_unix_s': start, 'seal_unix_s': time.time(),
               'public_gate': tested, 'process_return_codes': statuses,
               'wall_budget_s': budget, 'arm_names': list(arms), 'records': sorted(required),
               'n_records': len(required), 'read_only_posix_bits': True,
               'workers': workers, 'timing':timing}
    marker = output/'SEALED.json'
    with marker.open('x') as handle:
        json.dump(receipt, handle, indent=2)
        handle.write('\n')
    marker.chmod(0o444)
    print(f'{mode}: sealed {len(required)} predictions in {receipt["seal_unix_s"]-start:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('public', type=Path)
    parser.add_argument('private', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--budget', required=True, type=float)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--mode', choices=('dev', 'blind'), required=True)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    args = parser.parse_args()
    run(args.public, args.private, args.output, args.budget, args.workers,
        args.mode, args.arms, args.limit)
