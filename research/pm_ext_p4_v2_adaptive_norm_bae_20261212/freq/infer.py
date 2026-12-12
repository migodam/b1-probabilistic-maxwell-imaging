"""One anonymous input at a time. No access to load labels or scorer."""
from settings import WORK,now,np,json,savez
from concurrent.futures import ProcessPoolExecutor,as_completed
from inverse import Fit
from mechanism import evidence,corrected,same
from rational import fit_model
import argparse,os,sys,platform
from datetime import datetime,timezone

LOCAL=('thermal','GLS','Huber','Student')
ALL=(*LOCAL,'tCurve','fixedVF','alignGLS','alignCurve','adaptive')
def rec(fit,x,status,steps):
    t=now()
    q=fit.unpack(x)
    pred=fit.predict_x(q)
    if not np.isfinite(q).all() or not np.isfinite(pred).all():
        raise FloatingPointError('invalid q or X')
    return dict(q=q,X=pred,status=status,steps=steps,pick=fit.pick,held_s=now()-t)

def local(fit,start):
    x,status,steps,_,_=fit.local()
    dt=now()-start
    return x,dict(**rec(fit,x,status,steps),fit_s=dt)

def curve(fit,init,init_t):
    t=now()
    x,status,steps,_,_=fit.band(init,tail_prior=True)
    dt=now()-t
    return x,dict(**rec(fit,x,status,steps),fit_s=dt+init_t)

def rational(fit,init,init_t,xc,r_curve):
    t=now()
    x,info=fit_model(fit,init)
    dt=now()-t
    if not info['passed']:
        row=dict(r_curve)
        row['fit_s']=row['fit_s']+dt
    else:
        history=info['history'][info['order']]
        row=dict(**rec(fit,x,np.array([0 if history['stop']==0 else 1]),np.array([history['steps']])),fit_s=init_t+dt)
    if x is not None:
        row['vf_q']=fit.unpack(x)
    return row,info

def infer(front,c):
    t=now()
    d=evidence(front,c)
    detection=now()-t
    pair=np.stack([front['B'],c])
    arrays={k:np.asarray(v) for k,v in d.items()}
    arrays.update(detector_s=detection,front_s=front['front_seconds'],max_b=front['max_b'],
                  rebuilt=front['recovered'],failed_chart=front['failed'],valid=front['valid'],roots=front['roots'])
    methods={}
    for m in LOCAL:
        t=now()
        f=Fit(front,pair,m)
        x,methods[m]=local(f,t)
        if m=='GLS':
            raw_fit=f
            raw_init=x
    raw_cost=methods['GLS']['fit_s']
    rc,methods['tCurve']=curve(raw_fit,raw_init,raw_cost)
    if same(d):
        methods['alignGLS']=dict(methods['GLS'])
        methods['alignCurve']=dict(methods['tCurve'])
        methods['adaptive'],meta=rational(raw_fit,raw_init,raw_cost,rc,methods['tCurve'])
        methods['fixedVF']=dict(methods['adaptive'])
        control=meta
    else:
        start=now()
        af=corrected(front,c,d)
        ai,methods['alignGLS']=local(af,start)
        ac=methods['alignGLS']['fit_s']
        zc,methods['alignCurve']=curve(af,ai,ac)
        methods['adaptive'],meta=rational(af,ai,ac,zc,methods['alignCurve'])
        methods['fixedVF'],control=rational(raw_fit,raw_init,raw_cost,rc,methods['tCurve'])
    for m in ('alignGLS','alignCurve','adaptive'):
        methods[m]['fit_s']=methods[m]['fit_s']+detection
    for m,row in methods.items():
        arrays.update({m+'_'+k:v for k,v in row.items()})
    return arrays,dict(adaptive=meta,fixedVF=control)

def one(file):
    target=WORK/'pred'/file.name
    if target.exists() and target.with_suffix('.json').exists():return
    t=now()
    with np.load(file,allow_pickle=False) as obs:
        c=obs['c']
        fid=str(obs['ab'])
    with np.load(WORK/'cache'/(fid+'.npz'),allow_pickle=False) as src:
        f=dict(src)
    arrays,info=infer(f,c)
    arrays['all_seconds']=now()-t
    target.parent.mkdir(exist_ok=True)
    dest=target.with_suffix('.json')
    dest.write_text(json.dumps(info,allow_nan=False,default=float)+'\n')
    savez(target,**arrays)
    print('solved',file.stem,arrays['all_seconds'].round(2).tolist(),flush=True)

def run():
    if (WORK/'closed.json').exists():raise RuntimeError('Already closed')
    paths=sorted((WORK/'inputs'/'c').glob('*.npz'))
    assert len(paths)==120
    workers=int(os.environ.get('PM_V2_F_WORKERS','1'))
    if workers==1:
        for p in paths:one(p)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(one,p) for p in paths]
            for item in as_completed(futures):item.result()
    for file in paths:
        p=WORK/'pred'/file.name
        with np.load(p,allow_pickle=False) as arr:
            for name in ALL:
                n=arr[name+'_q'].shape[-1]
                assert arr[name+'_q'].shape==(141,n,n)
                assert arr[name+'_X'].shape==(3,141,n,n)
        assert set(json.loads(p.with_suffix('.json').read_text()))=={'fixedVF','adaptive'}
    (WORK/'closed.json').write_text(json.dumps(dict(closed=120*len(ALL),utc=datetime.now(timezone.utc).isoformat(),
        methods=ALL,system=platform.platform(),python=platform.python_version(),numpy=np.__version__,workers=workers),indent=2)+'\n')
    print('closed',120*len(ALL),flush=True)
if __name__=='__main__':run()
