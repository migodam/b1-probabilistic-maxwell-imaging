"""Exploratory fixed-budget replays declared after scoring the primary 438 solutions."""
from freq_paths import OUT, OBS, SAMPLES, table
import numpy as np
import json
from itertools import product
import sys
from datetime import datetime, timezone

DEST = OUT/'stability'
SCANS = (0,4,5,6)
FACTORS = tuple(product(['GLS','Student'], ['square','Student'], [8,32]))

def run():
    from inverse import Fit, real, F
    from front import now
    assert (OUT/'closed.json').exists()
    if (DEST/'closed.json').exists():
        raise RuntimeError('Stability batch already closed')
    DEST.mkdir(exist_ok=True)
    count = 0
    for i,j in product(range(6),SCANS):
        p = DEST/f'{i}_{j}.npz'
        if not p.exists():
            with np.load(OUT/'front'/p.name) as raw:
                front = dict(raw)
            with np.load(OUT/'in'/f'{i}.npz') as data:
                y = data['waves'][j]
            with np.load(OUT/'pred'/p.name) as candidate:
                q0 = candidate['local_GLS_q']
            out = {}
            for data,prior,budget in FACTORS:
                key = f'{data}_{prior}_{budget}'
                t = now()
                fit = Fit(front,y,data)
                init = real(q0[:,*fit.upper])
                x,status,steps,obj,w = fit.band(init,max_steps=budget,tail_prior=prior=='Student')
                q = fit.unpack(x)
                hold = fit.predict_x(q)
                out[key+'_dt'] = now()-t
                assert np.isfinite(q).all() and np.isfinite(hold).all()
                out[key+'_q'] = q
                out[key+'_x'] = hold
                out[key+'_stop'] = np.array([int(status[0]),int(steps[0])])
            with p.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f,**out)
            p.with_suffix('.part').replace(p)
            print(i,j,'updated',flush=True)
        with np.load(p) as z:
            assert sum(name.endswith('_q') for name in z)==8
        count += 8
    assert count==192
    (DEST/'closed.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),closed=count),indent=2)+'\n')

def score():
    assert json.loads((DEST/'closed.json').read_text())['closed']==192
    n = lambda x:np.linalg.norm(x,axis=(-2,-1))
    rows = []
    for i,j in product(range(6),SCANS):
        with np.load(OUT/'vault'/f'{i}.npz') as v:
            q,bg,x = (v[k] for k in ('q','bg','x'))
        with np.load(OUT/'pred'/f'{i}_{j}.npz') as ref,np.load(DEST/f'{i}_{j}.npz') as fitted:
            base = 100*n(ref['local_GLS_q']-q)/n(q-bg)
            xbase = 100*n(ref['local_GLS_held']-x)/n(x)
            for data,prior,budget in FACTORS:
                key = f'{data}_{prior}_{budget}'
                qp,xp = fitted[key+'_q'], fitted[key+'_x']
                qerr = 100*n(qp-q)/n(q-bg)
                xerr = 100*n(xp-x)/n(x)
                old = {('GLS','square'):'GLS',('Student','square'):'Student',('GLS','Student'):'curvature_t'}.get((data,prior))
                delta = np.max(abs(ref['band_'+old+'_q']-qp)) if old and not j and budget==8 else None
                status,steps = fitted[key+'_stop']
                wall,cpu = fitted[key+'_dt']
                rows.append(dict(i=i,source_id=OBS[i],condition=SAMPLES[j],data=data,prior=prior,budget=budget,
                                 q_pass=int(qerr.max()<=5),q_worst_pct=qerr.max(),x_worst_pct=xerr.max(),
                                 q_mse=np.mean(qerr**2),x_mse=np.mean(xerr**2),base_q_mse=np.mean(base**2),
                                 base_x_mse=np.mean(xbase**2),base_pass=int(base.max()<=5),
                                 stop=['cap','tolerance','reject'][status],steps=steps,
                                 wall_increment=wall,cpu_increment=cpu,common_max_abs_diff=delta))
    table('stability.csv',rows)
    results = []
    for data,prior,budget in FACTORS:
        group = [r for r in rows if (r['data'],r['prior'],r['budget'])==(data,prior,budget)]
        summary = dict(data=data,prior=prior,budget=budget,passed=sum(r['q_pass'] for r in group),
                       over_all=sum(all(r['q_pass'] for r in group if r['i']==i) for i in range(6)),
                       original_pass=sum(r['q_pass'] for r in group if r['condition']=='clean'),
                       original_max=max(r['q_worst_pct'] for r in group if r['condition']=='clean'),
                       original_x_max=max(r['x_worst_pct'] for r in group if r['condition']=='clean'),
                       q_all_max=max(r['q_worst_pct'] for r in group),x_all_max=max(r['x_worst_pct'] for r in group),
                       cap=sum(r['stop']=='cap' for r in group),reject=sum(r['stop']=='reject' for r in group))
        for k in ['q_mse','x_mse']:
            summary[k+'_ratio'] = np.median([sum(r[k] for r in group if r['i']==i)/
                                              sum(r['base_'+k] for r in group if r['i']==i) for i in range(6)])
        results.append(summary)
    table('stability_summary.csv',results)

if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1]=='full':
        run()
    score()
