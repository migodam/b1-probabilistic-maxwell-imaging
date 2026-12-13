"""Supplement after the manufacturing failure. No DUT-dependent tuning."""
import numpy as np,sys,json
from instrument import metal,use,runpath,circuit
import design as d,hardware as h,model
def path(arm,env):
    return d.DATA/'legal'/f'bench_{use(arm)}_{env}.npz'
def standards(arm,env):
    from acquire import profiles
    p=path(arm,env)
    if p.exists():return
    exact=profiles(metal(arm),float(env[3:])/100)
    rng=np.random.default_rng(121328)
    # Independent residual measurement errors in the simulated jig.
    for key,values in list(exact.items()):
        if key=='roof':continue
        err=.05 if key in ['tilt','bt'] else .00002/(299792458./3.e9)
        exact[key]=(np.array(values)+err*rng.uniform(-1,1,len(values))).tolist()
    cfg=[circuit(use(arm),f,env) for f in h.FS]
    l,ix,w,t,ph=[np.stack(v) for v in zip(*cfg)]
    np.savez_compressed(p,geom=json.dumps(exact),l=l,ix=ix,phase=ph,w=w,t=t)
def measured(arm,env,f,cal):
    a=np.load(path(arm,env));k=h.FS.index(f)
    cfg=a['l'][k],a['ix'][k],a['w'][k],float(a['t'][k])
    ph=a['phase'][k]
    if cal=='survey':
        # Phase residual after the fixture reading ±0.05 degrees and ±0.5% resistance jitter, common across slots.
        rng=np.random.default_rng(131201+k)
        l=cfg[0].copy()
        err=rng.uniform(-.005,.005,12)
        real=l.real.copy()
        real[np.arange(20)[:,None],cfg[1]]-=50
        l+=err[None,:]*real
        ph=ph*np.exp(1j*np.deg2rad(rng.uniform(-.05,.05,12)[cfg[1]]))
        cfg=(l,*cfg[1:])
    return cfg,ph
def asbuilt(arm,env,f):
    g=json.loads(str(np.load(path(arm,env))['geom']))
    return model.model(metal(arm)+'_survey_'+env,f,8,'main',g)
if __name__=='__main__':
    from invert import run
    for condition in sys.argv[1:]:
        for arm in ['S1','S2','S3','VV']:
            standards(arm,'tol100')
            run(arm,'tol100','new','primary',condition,48)
