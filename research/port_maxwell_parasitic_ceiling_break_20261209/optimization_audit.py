"""Single-thread, fixed-start 120-evaluation replay of the 95 dB pair."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from threadpoolctl import threadpool_limits

import fit
from acquire import HERE
from evaluate import Holdouts, holdout_metrics, material_metrics, near_gate, reference_useful
from inverse import material_vna, native


ARMS = [('full_s95', 'full_vna'), ('p4_r5_l0_s95', 'native')]
BUDGET = 120
PREFIXES = [15, 30, 45, 75, BUDGET]


def replay(kind, evidence, work):
    fit.initialize(kind, evidence, work, BUDGET)
    legal, contract, models, _, _ = fit.STATE
    records = {}
    for condition, method in ARMS:
        cfg = contract['conditions'][condition]
        model = models[cfg['grid']]
        sigma = np.hypot(cfg['thermal_sigma'], cfg['model_sigma'])
        fixed = dict(sigma=sigma, x0=.12, bounds=(0., 4.), prior=.75, smooth_prior=.55,
                     max_nfev=BUDGET, max_seconds=None)
        for case in range(6):
            data = legal[condition+'_raw'][case]
            if method == 'full_vna':
                result = material_vna(model, data, **fixed)
            else:
                blank = {'S': fit._blank_s(legal, cfg['grid']), 'gamma': legal[condition+'_gamma_blank'],
                         'data': legal[condition+'_blank'][case], 'sigma': cfg['blank_sigma']}
                result = native(model, legal['p4_active'], legal[condition+'_gamma'], data, regime=2,
                                blank=blank, **fixed)
            records[condition, case] = result
        print(kind, condition, 'replay complete', flush=True)
    return records


def row(kind, condition, case, tag, prefix, actual, stop, seconds, objective, data_sse, x, sealed, holdouts):
    truth = sealed['truth'][case]
    x = np.asarray(x, dtype=float).reshape(truth.shape)
    metrics = material_metrics(x, truth, 1.)
    h1, h2 = holdouts.predict(x.tobytes())
    first = holdout_metrics('h1', h1, sealed, case)
    second = holdout_metrics('h2', h2, sealed, case, triangle=True)
    return dict(record='replay', kind=kind, condition=condition, case=case, run=tag, prefix=prefix,
                nfev=actual, stop=stop, seconds=seconds, objective_sse=objective, data_sse=data_sse,
                rel_l2=metrics['rel_l2'], iou=metrics['iou'], inside_rel_l2=metrics['inside_rel_l2'],
                bg_rms=metrics['bg_rms'], h1_clean_norm=first['h1_clean_norm'],
                h2_clean_norm=second['h2_clean_norm'])


def score(kind, evidence, work, results):
    rows = []
    original = {}
    with np.load(evidence/f'sealed_{kind}.npz') as sealed:
        holdouts = Holdouts(kind, fit.STATE[2]['fine'].model.n, sealed)
        for condition, method in ARMS:
            for case in range(6):
                result = results[condition, case]
                trace = result['trace']
                frozen = work/kind/f'{condition}__{method}__{case:02d}.npz'
                if frozen.exists():
                    with np.load(frozen) as f:
                        receipt = json.loads(str(f['receipt'].item()))
                        original[condition,case] = f['x'].copy()
                        rows.append(row(kind,condition,case,'official',45,receipt['nfev'],receipt['stop'],
                                    receipt['seconds'],min(r['objective_sse'] for r in receipt['trace']),
                                    receipt['data_sse'],f['x'],sealed,holdouts))
                for prefix in PREFIXES:
                    count = min(prefix,len(trace))
                    best = min((r for r in trace[:count] if 'x' in r), key=lambda r:r['objective_sse'])
                    x = result['x'] if count == len(trace) else np.asarray(best['x'])
                    item = row(kind,condition,case,'extended',prefix,count,
                               result['stop'] if count==len(trace) else 'paid prefix',
                               result['seconds'] if count==len(trace) else trace[count-1]['elapsed'],
                               best['objective_sse'],best['data_sse'],x,sealed,holdouts)
                    if (condition,case) in original:
                        ref = original[condition,case].ravel()
                        item['relative_x_change_from_official'] = np.linalg.norm(x.ravel()-ref)/np.linalg.norm(ref)
                    rows.append(item)
        Holdouts.predict.cache_clear()
    refs = {(r['case'],r['run'],r['prefix']):r for r in rows if r['condition']==ARMS[0][0]}
    for item in rows:
        ref = refs.get((item['case'],item['run'],item['prefix']))
        if ref is None:
            continue
        item['useful_reference'] = reference_useful(ref)
        if item['condition']==ARMS[1][0]:
            gate=near_gate(item,ref)
            item.update(gate,near_full=all(gate.values()))
    return rows


def inventory(work):
    counts = Counter()
    for file in sorted(work.glob('*/*.npz')):
        condition,method,_ = file.stem.split('__')
        with np.load(file) as data:
            receipt=json.loads(str(data['receipt'].item()))
        counts[file.parent.name,condition,method,receipt['stop']] += 1
    return [dict(record='official_stop_inventory',kind=k,condition=c,method=m,stop=s,count=n)
            for (k,c,m,s),n in sorted(counts.items())]


def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,keys)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)


def verify_scores(root):
    """Recompute four metrics and every object-level gate directly from saved arrays."""
    def norms(x):
        return np.linalg.norm(x.reshape(len(x), -1), axis=1)

    def index(table, kind):
        with (root/f'scored_{table}.csv').open(newline='') as stream:
            return {(r['condition'], r['method'], int(r['object_index'])): r
                    for r in csv.DictReader(stream) if r['kind'] == kind}

    for kind in ('te', '3d'):
        objects, pairs = index('objects', kind), index('pairs', kind)
        with np.load(root/f'predictions_{kind}.npz') as f:
            ix = f['object_index']
            truth = f['truth'][ix]
            x = f['x'].reshape(truth.shape)
            axes = tuple(range(1, x.ndim))
            metrics = [norms(x-truth)/norms(truth),
                       np.sum((x >= .35) & (truth >= .35), axis=axes)
                       / np.sum((x >= .35) | (truth >= .35), axis=axes)]
            for label in ('h1', 'h2'):
                y, u, b = f[label+'_pred'], f[label+'_clean'][ix], f[label+'_empty']
                if label == 'h2':
                    i, j = np.triu_indices(y.shape[-1])
                    y, u, b = y[..., i, j], u[..., i, j], b[..., i, j]
                metrics.append(norms(y-u)/norms(u-b))
            packed = np.array(metrics).T
            lookup = {key: i for i, key in enumerate(zip(f['condition'], f['method'], ix))}
        max_error, checked = 0., 0
        for key, pos in lookup.items():
            metric = packed[pos]
            saved = objects[key]
            columns = ('rel_l2', 'iou', 'h1_clean_norm', 'h2_clean_norm')
            max_error = max(max_error, max(abs(v-float(saved[c])) for c, v in zip(columns, metric)))
            if key not in pairs:
                continue
            pair = pairs[key]
            ref = packed[lookup[pair['full_condition'], 'full_vna', key[2]]]
            passes = (metric[0] <= 1.25*ref[0] and abs(metric[0]-ref[0]) <= .10
                      and metric[1] >= ref[1]-.10 and metric[2] <= ref[2]+.15
                      and metric[3] <= ref[3]+.15)
            useful = ref[0] <= .65 and ref[1] >= .45
            if passes != (pair['near_full']=='True') or useful != (pair['full_useful']=='True'):
                raise ValueError(f'{kind} gate discrepancy at {key}')
            checked += 1
        if max_error > 1e-10 or checked != len(pairs) or len(lookup) != len(objects):
            raise ValueError(f'{kind} scoring metric or row-count discrepancy')
        print(kind, 'material predictions', len(lookup), 'verified full-array pairs', checked,
              'max score discrepancy', max_error, flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence', type=Path, default=HERE/'evidence')
    ap.add_argument('--work', type=Path, default=HERE.parents[1]/'.artifacts'/HERE.name/'checkpoints_frozen')
    ap.add_argument('--refresh-inventory',action='store_true')
    ap.add_argument('--verify-scores',action='store_true')
    args=ap.parse_args()
    if args.verify_scores:
        verify_scores(args.evidence)
        return
    path=args.evidence/'optimization_audit.csv'
    if args.refresh_inventory:
        with path.open(newline='') as f:
            rows=[r for r in csv.DictReader(f) if r['record']=='replay']
        write(path,rows+inventory(args.work))
        return
    rows=[]
    with threadpool_limits(limits=1):
        for kind in ('te','3d'):
            results=replay(kind,args.evidence,args.work)
            rows.extend(score(kind,args.evidence,args.work,results))
            write(path,rows+inventory(args.work))


if __name__=='__main__':
    main()
