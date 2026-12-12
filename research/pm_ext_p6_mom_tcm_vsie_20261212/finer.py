"""Post hoc n=6 inversion of the archived n=8 transfer experiment."""
from extra import *
def run():
    rows=[];summary=[];des=setup()
    r=json.loads((OUT/'calibration.json').read_text())['chosen']
    for name in ('closed','mixed','cal'):
        base=name if name!='cal' else r['layout']
        d=des[base].copy()
        m=model(base,'ref')
        if name=='cal':
            d.update(active=list(map(int,r['active'].split('-'))),off=r['offset'])
            m=add(m,d['active'],r['d_active'])
        y=np.load(OUT/f'{name}_grid8.npz')['y']
        t=time.perf_counter();c=time.process_time()
        pred=[fit_one(m,d,v,120) for v in y]
        ts=time.perf_counter()-t;cs=time.process_time()-c
        np.savez_compressed(OUT/f'{name}_finer.npz',x=[p[0].x for p in pred],pred=[p[1] for p in pred],held=[p[2] for p in pred])
        ref=np.load(OUT/'parents.npz')['fine']
        h=np.load(OUT/f'{name}_grid8.npz')['held']; b=np.load(OUT/f'{name}_score.npz')['held_empty']
        np.testing.assert_allclose(hold(m[0],d),b,atol=1e-11)
        for j,(opt,pr,hh,sv) in enumerate(pred):
            rows.append(dict(arm=name,id=j+1,**geometry(opt.x.reshape((6,)*3),ref[j]),
                train=rms(pr-y[j])/(SIG*np.sqrt(2)),held_rel=rel(hh-b,h[j]-b),held_abs=rms(hh-h[j]),
                nfev=opt.nfev,status=opt.status,smax=sv))
        summary.append(dict(arm=name,**{k:np.median([q[k] for q in rows[-6:]]) for k in rows[-1] if k not in ('id','arm','status')},
            capped=sum(a[0].status==0 for a in pred),sec=ts,cpu=cs,peak_MiB=rss()))
        print(summary[-1],flush=True)
        table(OUT/'finer.csv',summary);table(OUT/'finer_scores.csv',rows)
if __name__=='__main__':run()
