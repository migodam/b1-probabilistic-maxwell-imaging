"""Post-seal independent per-fault audit. No fitting or updated candidates."""
from freq_paths import OUT, OBS, METHODS, SUMMARY, table
import csv
from math import comb
import json
import numpy as np

def run():
    assert json.loads((OUT/'closed.json').read_text())['closed']==438
    rows = []
    for i in range(len(OBS)):
        with np.load(OUT/'vault'/f'{i}.npz') as v:
            true,bg,hx,indices = (v[k] for k in ['q','bg','x','jumped'])
        for j in [1,2]:
            with np.load(OUT/'pred'/f'{i}_{j}.npz') as z:
                a = dict(z)
            with np.load(OUT/'pred'/f'{i}_0.npz') as z:
                clean = dict(z)
            untouched = np.ones(len(bg),bool)
            untouched[indices[:j]] = False
            for method in METHODS:
                k = 'local_'+method
                diff = abs(a[k+'_q'][untouched]-clean[k+'_q'][untouched]).max()
                Xdiff = abs(a[k+'_held'][:,untouched]-clean[k+'_held'][:,untouched]).max()
                for h,f in enumerate(indices[:j]):
                    q = a[k+'_q'][f]
                    y = a[k+'_held'][:,f]
                    denom = np.linalg.norm(true[f]-bg[f])
                    err = np.linalg.norm(q-true[f])
                    xerr = max(np.linalg.norm(p-t)/np.linalg.norm(t) for p,t in zip(y,hx[:,f]))
                    status = ['cap','tol','reject'][int(a[k+'_status'][f])]
                    rows.append(dict(i=i,source_id=OBS[i],jump_count=j,index=f,frequency_mhz=500+25*f,method=method,
                                     shift_deg=15*(-1)**h,fit_deg=np.rad2deg(a['phi'][f]) if method=='Phase' else None,
                                     B_weight=a[k+'_weights'][f,0],C_weight=a[k+'_weights'][f,1],
                                     q_norm=np.linalg.norm(q),target_norm=np.linalg.norm(true[f]),denominator=denom,
                                     abs_delta_y=err,q_pct=100*err/denom,x_pct=100*xerr,
                                     status=status,steps=a[k+'_steps'][f],untouched_max_shift=diff,
                                     untouched_max_x_shift=Xdiff))
    table('faults.csv',rows)
    with (SUMMARY/'paired.csv').open() as fp:
        paired = {(r['condition'],r['mode'],r['method'],int(r['i'])):r for r in csv.DictReader(fp)}
    effects = []
    for name,mode,control,alternative in [('clean','band','GLS','curvature_t'),
                                          ('clean','local','GLS','Phase'),
                                          ('jump2','local','GLS','Phase'),
                                          ('jump2','local','GLS','Student'),
                                          ('shift','local','GLS','Register')]:
        ref = [paired[name,mode,control,i] for i in range(6)]
        alt = [paired[name,mode,alternative,i] for i in range(6)]
        diff = [int(b['q_pass'])-int(a['q_pass']) for a,b in zip(ref,alt)]
        ng,nl = diff.count(1),diff.count(-1)
        n = ng+nl
        p = min(1., 2*sum(comb(n,k) for k in range(min(ng,nl)+1))/2**n)
        effects.append(dict(condition=name,mode=mode,control=control,alternative=alternative,gain=ng,loss=nl,
                            ties=diff.count(0),exact_p_if_exchangeable=p))
    table('paired_gates.csv',effects)
    print('Independent fault summaries', len(rows), 'max shifts on intact bins',
          max(row['untouched_max_shift'] for row in rows),max(row['untouched_max_x_shift'] for row in rows))

if __name__=='__main__':
    run()
