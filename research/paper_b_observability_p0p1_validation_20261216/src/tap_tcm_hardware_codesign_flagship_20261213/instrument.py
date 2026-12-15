"""Discrete measurement protocols. Only simulator routines need offline inputs."""
import design as d,hardware as h,model,numpy as np,os,sys
from pathlib import Path
def metal(arm):return 'S1' if arm in ('S1','VV','D0') else 'S2'
def use(arm):return 'S1' if arm in ('VV','D0') else arm
def physical(env):return env if env in ('coarse','fine','tol50','tol100','tolM100') else 'main'
def circuit(arm,f,env,seed=2026121308):
    codes,route,w=h.plan(use(arm),f)
    Q=int(env[1:]) if env.startswith('Q') else 50
    l,ix=h.states(f,codes,route,Q)
    phase=np.ones((20,4),complex)
    if env.startswith('tol') or env in ('phase','esr','electric'):
        fac=float(env[3:])/100 if env.startswith('tol') else 1.
        r=np.random.default_rng(seed)
        de,dt=r.uniform(-1,1,(2,12,3))
        ids=h.OTHERS[route]
        actual=l.copy()
        for j in range(12):
            isact=ix==j
            ispass=ids==j
            k=np.full(len(codes),2 if f<=3.01 else (1 if f<3.4 else 0))
            k[ispass.any(1)]=codes[ispass]
            resistance=h.components(f,Q)[k].real
            if env!='phase':l[:,j]+=fac*.10*resistance*de[j,k]
            if env=='esr':continue
            # ±1 degree of passive reflection phase; corresponding one-way active reference error.
            t=np.exp(1j*np.deg2rad(fac*dt[j,k]))
            phase[isact]=t[isact.any(1)]
            passive=ispass.any(1)
            a=l[passive,j]
            gam=(a-50)/(a+50)*t[passive]
            l[passive,j]=50*(1+gam)/(1-gam)
    return l,ix,w,h.gain(use(arm)),phase
def received(z,cfg):
    if len(cfg)==6:return h.block(z,cfg)[0]
    s=h.block(z,cfg[:4])[0]
    ph=cfg[-1]
    return s*ph[:,h.U[0]]*ph[:,h.U[1]]
def runpath(arm,env,cohort):
    return d.DATA/'legal'/f'{use(arm)}_{env}_{cohort}.npz'
def generate(arm,env,cohort):
    dest=runpath(arm,env,cohort)
    if dest.is_file():return
    from acquire import file
    st=d.clock()
    targets=[];empties=[];zw=[];weights=[]
    for f in h.FS:
        cfg=circuit(arm,f,env)
        if env=='split':
            import split
            cfg=split.config(use(arm),f)
        if env=='pin':
            import pin
            cfg=pin.extended(use(arm),f)
        net=np.load(file(metal(arm),physical(env),cohort,f))
        targets.append([received(z,cfg) for z in net['z']])
        empties.append(received(net['blank'],cfg))
        zw.append(net['blank']);weights.append(cfg[2])
    clean=np.stack(targets,1);blank=np.stack(empties)
    r=np.random.default_rng(dict(new=13122026,old=6121206,confirm=13122029)[cohort])
    noise=h.SIG*(r.standard_normal(clean.shape)+1j*r.standard_normal(clean.shape))/np.sqrt(np.array(weights)[None,:,:,None])
    dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.writing.npz')
    np.savez_compressed(tmp,y=clean-blank+noise,empty=blank,zopen=zw,**d.runtime(st))
    os.replace(tmp,dest)
if __name__=='__main__':
    arm,env,cohort=sys.argv[1:]
    generate(arm,env,cohort)

