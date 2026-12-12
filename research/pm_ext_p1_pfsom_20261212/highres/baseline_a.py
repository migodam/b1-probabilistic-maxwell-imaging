"""Read a paid four-frequency prefix from the original M4 optimizer trajectories.

No labels or holdout measurements are opened. Parent reconstruct.record did an
original-VIE evaluation *before* recording the time at every final-band point.
The time already includes the preliminary bands and any passive-network fit.
"""
from pathlib import Path
from itertools import product
import argparse
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = 'port_maxwell_highres_3d_benchmark_20261211'
SOURCE = ROOT / '.artifacts' / STUDY
OUT = ROOT / '.artifacts' / HERE.parent.name / HERE.name
sys.path.insert(0, str(ROOT / 'research' / STUDY))
from contract import TARGETS, FIT_FREQS, MATERIAL_BOUNDS, write_npz
from score import write_csv

NOISE = (70, 80)
BASELINES = ('pm_one_stage', 'vvna_passive_cov')
CAP = 48.


def prefix(source, target, snr, method, cap=CAP):
    """Return the last accepted original-physics point at or before cap."""
    if target not in TARGETS or snr not in NOISE or method not in BASELINES:
        raise ValueError((target, snr, method))
    rel = f'trajectories/{target}_{snr}_{method}.npz'
    with np.load(source / rel, allow_pickle=False) as trace:
        wall = trace['seconds']
        if not np.isfinite(wall).all() or np.any(np.diff(wall) < 0) or wall[0] < 0:
            raise ValueError(f'Invalid recorded times in {rel}')
        j = int(np.searchsorted(wall, cap, side='right')) - 1
        # Stopping before the first point or past the end of this trajectory
        # would require a different protocol (e.g. supported extensions).
        if j < 0 or j == len(wall) - 1:
            raise ValueError(f'{rel} has no bracket for {cap} seconds')
        x = trace['x'][j].reshape(12, 12, 12)
        if not np.isfinite(x).all() or x.min() < MATERIAL_BOUNDS[0] or x.max() > MATERIAL_BOUNDS[1]:
            raise ValueError(f'Invalid material in {rel}')
        fields = {key: trace[key][j].item() for key in
                  ('seconds', 'cpu_seconds', 'final_eval', 'iterations', 'objective', 'mvp', 'optimality')}
        if not all(np.isfinite(list(fields.values()))) or fields['final_eval'] < 1:
            raise ValueError(f'Unqualified point in {rel}')
        fields.update(source_trace=rel, trace_index=j, eligible_points=j+1,
                      first_seconds=wall[0].item(), next_seconds=wall[j+1].item(),
                      first_cpu_seconds=trace['cpu_seconds'][0].item())
    stage_time = stage_cpu = cv_cost = 0.
    if method == 'vvna_passive_cov':
        with np.load(source / 'stage1' / f'{target}_{snr}_passive.npz', allow_pickle=False) as p:
            stage_time, stage_cpu = map(float, p['stats'][:, :2].sum(0))
            cv_cost = float(p['cv_shared_seconds'])
            if np.max(p['stats'][:, 3]) > 1 + 1e-8:
                raise ValueError('Passive network constraint violated')
        cv = json.loads((source / 'network_selection.json').read_text())
        for f in FIT_FREQS:
            other = cv[f'{target}/{snr}/{f:.2f}']['other_targets']
            if sorted(other) != sorted(set(TARGETS) - {target}):
                raise ValueError('Invalid held-object split')
        if stage_time > fields['first_seconds'] or stage_cpu > fields['first_cpu_seconds']:
            raise ValueError('Invalid stage accounting')
    return dict(target=target, snr_db=snr, method=method, x=x, cap_seconds=cap,
                stop='archive_last_accepted_by_cap', acquisition_seconds=48.,
                stage1_seconds=stage_time, stage1_cpu_seconds=stage_cpu,
                stage1_wall_s_allocated_cv=cv_cost, **fields)


ARCHIVE = ('pm_archive', 'vvna_archive')


def archive_prefixes(source, out):
    receipts = []
    for target, snr, method in product(TARGETS, NOISE, BASELINES):
        row = prefix(source, target, snr, method)
        row['original_method'] = method
        row['method'] = ARCHIVE[BASELINES.index(method)]
        fname = f"{target}_{snr}_{row['method']}.npz"
        path = out / 'fit' / fname
        for k in ('wall_total', 'state_defect'):
            row[k] = np.nan  # old trace has no interruption or per-point residual log
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                if not np.array_equal(old['x'], row['x']) or old['seconds'] != row['seconds']:
                    raise ValueError(f'Different existing material or budget in {path}')
        else:
            if (out/'sealed_predictions.json').exists():
                raise RuntimeError('Refusing changes to sealed set')
            write_npz(path,**row)
        receipts.append({k:v for k,v in row.items() if k not in ('x','wall_total','state_defect')})
    (HERE/'evidence').mkdir(exist_ok=True)
    write_csv(HERE/'evidence'/'archive_prefixes.csv',receipts)
    print(f'{len(receipts)} historical four-band prefixes, latest entry '
          f"{max(r['first_seconds'] for r in receipts):.3f} s")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    archive_prefixes(args.source,args.out)
