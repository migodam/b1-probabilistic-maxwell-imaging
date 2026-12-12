"""Offline evaluation of sealed 12³ materials and complex predictions.

The two noise settings share each object. Contrasts, masks, complex noise scales,
H2 upper triangle and seven thresholds come from the parent experiment.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import csv
import json

import numpy as np

from baseline_a import HERE, OUT, ROOT, SOURCE, STUDY, NOISE, BASELINES, CAP, TARGETS
from score import (material_reference, material_metrics, wave_metrics, rel_l2,
                   upper_triangle, verified_predictions, write_csv, THRESHOLDS)
from contract import coded, NC, take_upper, FIT_FREQS, BUDGETS, write_json
from reconstruct import regularizer

EVIDENCE = HERE / 'evidence'
IOU = tuple(f'iou_{round(100*t):02d}' for t in THRESHOLDS)
WAVE = ('sigma', 'clean_sigma', 'raw_relative', 'raw_clean_relative',
        'contrast_relative', 'clean_contrast_relative')
QUALITY = ('rel_l2', 'fine_rel_l2', 'target_interior_rel_l2', 'target_support_rel_l2',
           'background_rms', *IOU, 'volume_ratio',
           *(f'{g}_{k}' for g in ('h1','h2') for k in WAVE),
           'train_coded_wave_sigma', 'replayed_raw_objective')
COST = ('seconds', 'cpu_seconds', 'prediction_seconds', 'charged_seconds', 'mvp',
        'stage1_seconds', 'stage1_wall_s_allocated_cv')


def get_ids(name, snr):
    return {f'{role}_id': f'pm_highres3d_20261211_{name}_{snr}_{role}'
            for role in ('coded', 'h1', 'h2')}


def quality(x, h1, h2, s_fit, z, legal, gamma, snr, penalty):
    coarse, fine = z['x_projected'], z['x_fine']
    metrics = material_metrics(x, coarse, fine, material_reference(coarse, fine))
    for key, pred in (('h1',h1), ('h2',h2)):
        noisy, clean, blank = z[f'{key}_{snr}'], z[f'{key}_clean'], z[f'{key}_blank']
        sig = float(z[f'{key}_sigma_{snr}'])
        metrics.update(wave_metrics(key, pred, noisy, clean, blank, sig))
        if key == 'h2':
            pred, noisy, clean = map(upper_triangle, (pred, noisy, clean))
        metrics[f'{key}_raw_relative'] = rel_l2(pred, noisy)
        metrics[f'{key}_raw_clean_relative'] = rel_l2(pred, clean)
    y = np.array([coded(s, gamma[i]) for i,s in enumerate(s_fit)])
    sig = float(legal[f'coded_sigma_{snr}'])
    r = take_upper(y-legal[f'coded_{snr}']) / sig
    if r.size*2 != NC:
        raise ValueError('Mismatch in training-wave coordinates')
    prior = penalty @ x.ravel()
    metrics.update(train_coded_wave_sigma=float(np.linalg.norm(r)/np.sqrt(NC)),
                   replayed_raw_objective=float((np.vdot(r,r).real + prior @ prior) / (2*NC)))
    return metrics


def summary(rows, methods):
    result = []
    for snr, method in product(NOISE,methods):
        group = [r for r in rows if (r['snr_db'], r['method']) == (snr,method)]
        if Counter(r['target'] for r in group) != Counter(TARGETS):
            raise ValueError(f'Expected exactly one row per object for {snr} dB {method}')
        out = dict(snr_db=snr,method=method,objects=len(group),
                   stops=json.dumps(Counter(r['stop'] for r in group), sort_keys=True))
        for key in (*QUALITY,*COST):
            v = np.array([r[key] for r in group], float)
            valid = np.isfinite(v)
            out[key] = np.median(v[valid]) if valid.any() else np.nan
            out[key+'_mean'] = np.mean(v[valid]) if valid.any() else np.nan
            out[key+'_n'] = int(valid.sum())
        result.append(out)
    return result


def timings(rows, methods):
    from forecast_a import ARCHIVE
    keys = ('first_seconds','eligible_points','iterations','mvp','seconds','cpu_seconds',
            'wall_total','cpu_total','overshoot_seconds','stage1_seconds','stage1_wall_s_allocated_cv',
            'prediction_seconds','prediction_cpu_seconds','charged_seconds','charged_with_cv_seconds',
            'wall_with_forecast','total_evaluated_mvp','state_defect','prediction_state_residual',
            'matched_current_max_relative_gap','objective_replay_relative_difference')
    totals = []
    for snr,method in product(NOISE,methods):
        group = [r for r in rows if (r['snr_db'], r['method']) == (snr,method)]
        item = dict(snr_db=snr,method=method,objects=len(group),
                    archived=method in ARCHIVE,cap_seconds=CAP,
                    single_eligible_point=sum(r['eligible_points']==1 for r in group),
                    stop_codes=json.dumps(Counter(r['stop'] for r in group), sort_keys=True))
        for key in keys:
            v = np.asarray([r.get(key,np.nan) for r in group],float)
            a = v[np.isfinite(v)]
            if len(a):
                item[key+'_min'],item[key+'_median'],item[key+'_max'] = np.min(a),np.median(a),np.max(a)
        totals.append(item)
    return totals


def paired(rows, methods, pf, names=TARGETS):
    """Positive gain always means PF improved. No pooling across SNR."""
    idx = {(r['snr_db'],r['target'],r['method']):r for r in rows}
    detail, totals = [], []
    for snr, baseline in product(NOISE,methods):
        if baseline == pf:
            continue
        six = []
        for name in names:
            a, b = idx[snr,name,pf], idx[snr,name,baseline]
            out = dict(snr_db=snr,target=name,candidate=pf,reference=baseline)
            for key in QUALITY:
                if key == 'volume_ratio':
                    continue
                gain = (1 if key in IOU else -1)*(a[key]-b[key])
                out[key+'_gain'] = gain
            six.append(out)
            detail.append(out)
        for key in QUALITY:
            if key == 'volume_ratio':
                continue
            v = np.array([r[key+'_gain'] for r in six])
            v = v[np.isfinite(v)]
            totals.append(dict(snr_db=snr,candidate=pf,reference=baseline,metric=key,
                               positive_favours=pf,n=len(v),
                               wins=int(np.sum(v>1e-10)),ties=int(np.sum(abs(v)<=1e-10)),
                               losses=int(np.sum(v < -1e-10)),
                               median_gain=np.median(v) if len(v) else np.nan,
                               mean_gain=np.mean(v) if len(v) else np.nan))
    return detail,totals


def replay_sensitivity(rows):
    from forecast_a import ARCHIVE
    comparison = []
    index = {(r['target'],r['snr_db'],r['method']):r for r in rows}
    for name,snr in product(TARGETS,NOISE):
        for primary,previous in zip(BASELINES,ARCHIVE):
            new,old,pf = (index[name,snr,m] for m in (primary,previous,'pf'))
            d = dict(target=name,snr_db=snr,method=primary,reference=previous)
            for k in ('eligible_points','seconds','cpu_seconds','mvp','rel_l2','iou_30',
                      'target_interior_rel_l2','background_rms','h1_sigma','h2_sigma'):
                d[k+'_rerun'] = new[k]
                d[k+'_archive'] = old[k]
                d[k+'_rerun_minus_archive'] = new[k]-old[k]
            for k in ('rel_l2','iou_30','h1_sigma','h2_sigma'):
                gaps = [r[k]-pf[k] for r in (new,old)]
                d[k+'_rank_vs_pf_flips'] = int(min(gaps)<-1e-10 and max(gaps)>1e-10)
            comparison.append(d)
    return comparison


def recovery(out,rows):
    # An initial exception prevented per-job timing from being logged on the
    # missing first pass. Later attempts recorded those fields independently.
    path = out/'first_round_files.txt'
    if not path.is_file():
        return []
    first = set(path.read_text().splitlines())
    complete, receipts = [], []
    logs = [out/'replay.log',*sorted(out.glob('serial*.log'))]
    logged = {f.name:f.read_text() for f in logs if f.exists()}
    for name in TARGETS:
        ok = True
        for snr,m in product(NOISE,BASELINES):
            key = f'{name}_{snr}_{m}'
            if key+'.npz' in first:
                continue
            ok = False
            receipts.append(dict(target=name,snr=snr,method=m,attempt='initial',
                                 reason='no_admitted_four_band_file',wall='',cpu='',cap=CAP,
                                 log='baselines.log',qualified=0))
            failure = out/'failures'/f'{key}.jsonl'
            if failure.exists():
                for i,line in enumerate(failure.read_text().splitlines(),1):
                    failed = [log for log,content in logged.items()
                              if f"FAIL ('{name}', {snr}, '{m}'," in content]
                    receipts.append(dict(**json.loads(line),attempt=f'retry_{i}',
                                         log=failed[i-1] if i<=len(failed) else '',qualified=0))
            finished = [log for log,content in logged.items() if f'done {name} {snr} {m} ' in content]
            chosen = next(r for r in rows if (r['target'],r['snr_db'],r['method'])==(name,snr,m))
            receipts.append(dict(target=name,snr=snr,method=m,attempt='retained',
                                 reason=chosen['stop'],wall=chosen['wall_total'],cpu=chosen['cpu_total'],
                                 cap=CAP,log=finished[-1] if finished else '',qualified=1))
        if ok:
            complete.append(name)
    if receipts:
        write_csv(EVIDENCE/'recovery.csv',receipts)
        if complete:
            _,initial = paired(rows,BASELINES,'pf',complete)
            write_csv(EVIDENCE/'first_pass_paired_summary.csv',initial)
    return complete


def historical(source, penalty, gamma):
    """Re-evaluate both archived budgets. Never use these endpoints for selection."""
    manifest = verified_predictions(source, snrs=NOISE)
    summary_file = ROOT / 'research' / STUDY / 'evidence' / 'highres_3d_scores.csv'
    reference = {}
    if summary_file.exists():
        with summary_file.open() as stream:
            reference = {(r['target'],int(r['snr_db']),r['method'],r['budget']):r for r in csv.DictReader(stream)}
    result = []
    for name in TARGETS:
        with np.load(source/'vault'/f'{name}.npz') as z, np.load(source/'legal'/f'{name}.npz') as legal:
            for snr,arm in product(NOISE,BASELINES):
                with np.load(manifest[name,snr,arm],allow_pickle=False) as p:
                    for i,budget in enumerate(BUDGETS):
                        r = dict(target=name,snr_db=snr,method=arm,budget=budget,**get_ids(name,snr))
                        r.update(quality(p['x'][i], p['h1'][i], p['h2'][i], p['s_fit'][i], z, legal, gamma, snr, penalty))
                        for k in (*COST,'stop','prediction_state_residual','iterations','final_eval','objective'):
                            r[k] = p[k][i].item() if p[k].ndim else p[k].item()
                        if reference:
                            archived = reference[name,snr,arm,budget]
                            for k in ('rel_l2','fine_rel_l2','target_interior_rel_l2','background_rms',
                                      'iou_30','h1_sigma','h2_sigma','seconds','cpu_seconds'):
                                if not np.isclose(r[k],float(archived[k]),rtol=1e-9,atol=1e-10,equal_nan=True):
                                    raise ValueError(f'Parent score mismatch in {name} {snr} {arm} {budget} {k}')
                        result.append(r)
    return result


def score_sealed(source,out):
    # Validate *all* fit/prediction pairs before the first offline label is read.
    from forecast_a import ARCHIVE, verified
    seal,files = verified(out)
    methods = tuple(seal['methods'])
    EVIDENCE.mkdir(exist_ok=True)
    with np.load(source/'legal'/'design.npz',allow_pickle=False) as design:
        gamma = design['gamma']
    penalty = regularizer(12)
    rows = []
    for name in TARGETS:
        with np.load(source/'vault'/f'{name}.npz',allow_pickle=False) as z, np.load(
                source/'legal'/f'{name}.npz',allow_pickle=False) as legal:
            for snr,method in product(NOISE,methods):
                with np.load(files[name,snr,method],allow_pickle=False) as p:
                    row = {key:p[key].item() for key in p.files if p[key].ndim == 0}
                    row.update(get_ids(name,snr))
                    row['cohort'] = 'parent_wall_prefix' if method in ARCHIVE else 'rerun'
                    row['budget'] = 'equal_wall'
                    row.update(quality(p['x'],p['h1'],p['h2'],p['s_fit'],z,legal,gamma,snr,penalty))
                    # Parent convention prices the retained point plus independent
                    # forecasts. Also report total elapsed time where available.
                    if method not in ('vvna_archive','vvna_passive_cov'):
                        # The two-stage optimizer uses a different S-space objective.
                        row['objective_replay_relative_difference'] = abs(
                            row['replayed_raw_objective'] - row['objective'])/max(abs(row['objective']),1e-15)
                    row['charged_seconds'] = row['seconds']+row['prediction_seconds']
                    row['wall_with_forecast'] = row['wall_total']+row['prediction_seconds']
                    row['overshoot_seconds'] = (max(0,row['wall_total']-CAP)
                                                if np.isfinite(row['wall_total']) else np.nan)
                    row['charged_with_cv_seconds'] = row['charged_seconds']+row['stage1_wall_s_allocated_cv']
                    row['total_mvp'] = row['mvp']+row['prediction_mvp']
                    rows.append(row)
    hist = historical(source,penalty,gamma)
    detail,totals = paired(rows,methods,'pf')
    hist_summary = []
    for budget in BUDGETS:
        hist_summary.extend(dict(budget=budget,**r) for r in summary(
            [h for h in hist if h['budget']==budget],BASELINES))
    initial = recovery(out,rows)
    if initial:
        for row in rows:
            row['complete_first_round_material'] = int(row['target'] in initial)
    write_csv(EVIDENCE/'scores.csv',rows)
    write_csv(EVIDENCE/'timings.csv',timings(rows,methods))
    write_csv(EVIDENCE/'summary.csv',summary(rows,methods))
    write_csv(EVIDENCE/'pairs.csv',detail)
    write_csv(EVIDENCE/'archive_sensitivity.csv',replay_sensitivity(rows))
    write_csv(EVIDENCE/'paired_summary.csv',totals)
    write_csv(EVIDENCE/'parent_fast_full.csv',hist)
    write_csv(EVIDENCE/'parent_fast_full_summary.csv',hist_summary)
    write_json(EVIDENCE/'sealed_predictions.json',seal)
    print(f"{len(rows)} equal-wall rows and {len(hist)} archived budget checks")
    print("snr method     RelL2    int     bg       IoU   H1/sig  H2/sig    wall     CPU")
    for r in summary(rows,methods):
        values = ('rel_l2','target_interior_rel_l2','background_rms','iou_30',
                  'h1_sigma','h2_sigma','seconds','cpu_seconds')
        print(r['snr_db'],f"{r['method']:>18}",' '.join(f'{r[k]:7.4f}' for k in values))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--out',type=Path,default=OUT)
    args = p.parse_args()
    score_sealed(args.source,args.out)
