"""Post hoc scoring of all factorial cells, without model selection."""
from core import *
from refit import arm_conditions

def run():
    t=now()
    truth=parents()
    saved=read(OUT/'refit_predictions.npz')
    rows=[];errors=[]
    source=csvfile('refit_log.csv')
    for name in NAMES:
        m=fixture(name)
        d=D[name]
        legal,score,fit,n8=oldset(name)
        h0=score['held_empty']
        y0=legal['blank']
        h5=read(OUT/f'{name}_reference5.npz')['held']
        train=read(OUT/f'{name}_train.npz')
        for i,obj in enumerate(CASES):
            fine=truth['fine'][i]
            p5=project(fine)
            y6,h6=score['target'][i],score['held'][i]
            for n,noise,penalty in arm_conditions():
                key=f'{name}_{i+1:02}_n{n}_{noise}_{penalty}'
                r,=[r for r in source if r['key']==key]
                x=saved[key+'_x']
                active,hidden=evaluate(m,d,x)
                errors.extend([rel(active,saved[key+'_active']),rel(hidden,saved[key+'_hidden'])])
                assert max(errors)<1e-10
                match=h5[i] if n==5 else h6
                clean=train[f'g{n}_clean'][i]
                residual=rms(active-train[f'g{n}_{noise}'][i])/CSIG
                assert abs(residual-float(r['obs_res']))<1.e-9
                row=dict(arm=name,object=obj,key=key,n=n,noise=noise,penalty=penalty,
                    nfev=int(r['nfev']),capped=int(int(r['status'])==0),status=int(r['status']),
                    **old.geometry(x.reshape((5,)*3),fine),proj=rel(x,p5),obs_res=residual,
                    clean_res=rms(active-clean)/CSIG,clean_rel=rel(active-y0,clean-y0),
                    matched_rel=rel(hidden-h0,match-h0),matched_abs=rms(hidden-match),
                    H5=rel(hidden-h0,h5[i]-h0),H6=rel(hidden-h0,h6-h0),
                    H8=rel(hidden-h0,n8['held'][i]-h0),H6_raw=rms(hidden-score['raw'][i])/CSIG,
                    H6_absolute=rms(hidden-h6),archive_dx=rel(x,fit['x'][i]),peak_S=float(r['peak_S']))
                rows.append(row)
    tab('refit_scores.csv',rows)
    group=['arm','n','noise','penalty']
    keys=['nfev']+list(rows[0])[9:]
    sm=summary(rows,group,keys)
    for r in sm:
        g=[t for t in rows if all(t[k]==r[k] for k in group)]
        r['capped']=sum(t['capped'] for t in g)
        print(*[r[k] for k in group],*(f'{r[k]:.5g}' for k in ['rel','IoU','matched_rel','H6','capped']))
    tab('refit_medians.csv',sm)
    # Conditional effects retain grid x noise x penalty interactions. No averaging of arms as replicates.
    cols=['rel','IoU','H6','matched_rel','matched_abs','clean_rel','proj']
    effects=[]
    for name,obj in product(NAMES,CASES):
        g={(t['n'],t['noise'],t['penalty']):t for t in rows if t['arm']==name and t['object']==obj}
        for n,noise,penalty in product([5,6],['clean','noise'],['none','both']):
            a=[n,noise,penalty]
            for k,(label,to) in enumerate([('grid',6),('noise','noise'),('penalty','both')]):
                if a[k]==to:continue
                b=a.copy();b[k]=to
                l,h=(g[tuple(u)] for u in [a,b])
                effects.append(dict(arm=name,object=obj,term=label,lhs='_'.join(map(str,a)),rhs='_'.join(map(str,b)),
                    any_cap=max(l['capped'],h['capped']),**{key:h[key]-l[key] for key in cols}))
    tab('paired_effects.csv',effects)
    tab('effect_medians.csv',summary(effects,['arm','term','lhs','rhs'],cols))
    receipt('score',t,replay_rel_max=max(errors),count=len(rows),peak_S=max(r['peak_S'] for r in rows))

if __name__=='__main__':run()
