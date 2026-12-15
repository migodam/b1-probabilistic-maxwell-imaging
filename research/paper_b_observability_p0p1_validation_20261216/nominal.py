"""Compute open-circuit matrices and calibration-sphere tolerance responses from the archived Galerkin model."""
from study import *
import rugged as rg
from rugged import tang
def cache(n):return WORK/'nominal'/(label(n)+'.npz')
def setup(n):
    dest=cache(n)
    if dest.exists():return
    t=d.clock();bs=[];mats=[];fluid=[];costs=[]
    h.plan=lambda nm,f:plan(n,f)
    for f in h.FS:
        t0=d.clock()
        # Reuse the assembled field operator while producing the archived derivative.
        oldinit=tang.init
        tmp={}
        def storebox(box):
            a,r=oldinit(box)
            tmp['a']=a
            return a,r
        tang.init=storebox
        try:A,B,res=rg.deriv(geo(n),n,f,d.ball(8))
        finally:tang.init=oldinit
        a=tmp.pop('a')
        z,e,G,q=a
        p=cb.model.path(label(n),f)
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():
            temp=p.with_suffix('.part.npz')
            np.savez(temp,z=z,e=e,G=G,q=q,g=json.dumps(geo(n)));temp.replace(p)
        bs.append(B);mats.append(A)
        c=cfg(n,f)
        fluid.append(d.jac(e,h.block(z,c)[1],q)*np.repeat(np.sqrt(c[2])/h.SIG,10)[:,None])
        assert res<1.e-8
        costs.append(list(d.runtime(t0).values()))
        del z,e,G,a
        print(n,f,'prepared',costs[-1],flush=True)
    A=d.real(np.vstack(mats));B=d.real(np.vstack(bs))
    A0=d.real(np.vstack(fluid))
    u,s,_=la.svd(B,full_matrices=False,check_finite=False)
    safe(dest,B=B,sv=s,costs=costs,**d.runtime(t))
    return ('calibration',n,B.shape,d.runtime(t)['sec'])
if __name__=='__main__':
    (WORK/'nominal').mkdir(exist_ok=True)
    tang.lib()
    pool(setup,LAYOUTS,sys.argv[1])
    model('S1',h.TEST)
