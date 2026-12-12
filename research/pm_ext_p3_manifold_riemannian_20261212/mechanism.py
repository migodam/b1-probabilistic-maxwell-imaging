"""Collect legal-only choices and controlled ablations for all SNR pairs."""
from common import *
import siegel
from stages import _canonical,LAMBDA_GRID
import run_imaging as run
from time import perf_counter
from score import write_csv

ALL=[(t,k) for k in (70,80,65) for t in c.TARGETS]
def study():
    E.mkdir(exist_ok=True,parents=True)
    for t,k in ALL:
        blank,g,w,sigma=inputs(t,k)
        cay=original(t,k)
        sie=siegel.network(t,k)
        for method,stage in [('cayley',cay),('siegel',sie)]:
            fp=O/'choice'/f'{method}_{t}_{k}.npz'
            if not fp.exists():
                run.coupling(t,k,stage,method)
        path=O/'controls'/f'{t}_{k}.npz'
        if path.exists():continue
        bank={}
        for m,r in [(False,False),(False,True),(True,False)]:
            label=('B' if m else 'E')+('M' if r else 'A')
            result=[]
            for i,lam in enumerate(choices(t,k)):
                start=perf_counter()
                s=(blank[i]+blank[i].T)/2
                count=0
                for ridge in [q for q in LAMBDA_GRID if q>lam]+[lam]:
                    s,info=siegel.fit_band(s,blank[i],g[i],w[i],sigma,ridge,metric=m,mobius=r)
                    count+=info['nfev']
                s,z,gap,_=_canonical(s,blank[i],c.ACTIVE)
                result.append(s)
                bank[f'{label}_{i}_info']=np.array([count,perf_counter()-start,info['objective_sse'],gap])
                bank[f'{label}_{i}_stop']=np.array(info['stop'])
            bank[label]=np.array(result)
        c.write_npz(path,**bank)
    summarize(save=True)


def summarize(save=False):
    E.mkdir(exist_ok=True,parents=True)
    rows=[]
    for t,k in ALL:
        for method in ('cayley','siegel'):
            pilot=load(O/('pilot' if method=='cayley' else 'pilot_siegel')/f'{t}_{k}.npz')
            stage=original(t,k) if method=='cayley' else load(O/'network'/f'{t}_{k}.npz')
            rec=load(O/'choice'/f'{method}_{t}_{k}.npz')
            correction={}
            for i in (2,3):
                s,p=stage['scattering'][i],pilot['pred'][i-2]
                z=rec[f'change_{i}']
                B,ev=run.certificate(s,p,z)
                cand,a,b,f=run.pilot.compare(s,stage['whiten'][i],p)
                assert np.array_equal(cand[a.argmax()],z)
                h=np.setdiff1d(np.arange(len(s)),c.ACTIVE)
                C=np.column_stack([np.ones(len(cand)),cand[:,h]])
                value=np.sum((C@B)*C,axis=1)/2
                assert np.max(np.abs((value-value[0])-(a-a[0])))<1e-11
                correction[f'B_{i}']=B
                correction[f'ev_{i}']=ev
                rows.append(dict(target=t,snr_db=k,method=method,ghz=c.FIT_FREQS[i],
                    flipped=mask(z),star=mask(cand[b.argmax()]),fisher=mask(cand[f.argmin()]),
                    affinity=a.max(),old=a[0],gap=a.max()-np.partition(a,-2)[-2],
                    dual_min=ev[0],dual_gap=ev[1],certified=int(ev[0]>=-1e-12 and ev[1]>1e-12),
                    wave_delta=float(rec[f'wave_err_{i}']),pilot_defect=float(pilot['state']),
                    pilot_seconds=float(pilot['seconds']),decision_seconds=float(rec['decision_seconds'])))
            if save:
                c.write_npz(O/'certificates'/f'{method}_{t}_{k}.npz',**correction)
    write_csv(E/'signs.csv',rows)
    if save:
        c.write_json(O/'controls'/'complete.json',dict(cases=ALL,choices=len(rows)))
    print(len(rows),'choices,',sum(r['certified'] for r in rows),'with unique SDP certificate')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--score-only', action='store_true')
    if parser.parse_args().score_only:
        summarize()
    else:
        study()
