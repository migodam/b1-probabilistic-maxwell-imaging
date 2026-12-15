"""Paired fixed covariance fit using only sphere derivatives and the same raw inputs."""
from fit_b import *
import rugged as rg
from fit import Weighted
root=OUT/'cross'
envs=('nom8','m30','new')
def names():return list(dict.fromkeys(read(OUT/'stress_picks.json').values()))
def path(n,k,j,lim=48):return root/('fits' if lim==48 else 'long')/k/n/f'{j+1:02d}.npz'
def calc(name):
    st=d.clock();rg.hook(name)
    dest=root/f'{name}.npz'
    if not dest.exists():
        q=[];b=[]
        for f in h.FS:
            a,r,res=rg.deriv(geom(name),name,f,d.ball(8))
            q.append(a);b.append(r)
        A=d.real(np.vstack(q));B=d.real(np.vstack(b))
        last=np.load(OUT/'robust'/f'{name}.npz')
        errors=[d.rel(mat,last[label]) for mat,label in [(A.T@A,'AtA'),(A.T@B,'AtB'),(B.T@B,'BtB')]]
        assert max(errors)<1e-7
        safe(dest,B=B,checks=errors,**d.runtime(st))
    st=d.clock()
    u,s,_=la.svd(np.load(dest)['B'],full_matrices=False)
    modelset=[assembled(name,f) for f in h.FS]
    cs=[config(getplan(name),f) for f in h.FS]
    pre=d.runtime(st)
    for k in envs:
        for j in range(8):
            y=loady(name,k,j)[None]
            for lim in (48,144):
                out=path(name,k,j,lim)
                if not out.exists():
                    out.parent.mkdir(parents=True,exist_ok=True)
                    t=d.clock()
                    pr=Weighted(modelset,cs,dict(y=y),0,name,'S',u,s)
                    a=v.solve(pr,'primary',lim)
                    safe(out,**a,limit=lim,setup=pre['sec'],setup_cpu=pre['cpu'],**d.runtime(t))
                    pre=dict(sec=0.,cpu=0.)
                    print(name,k,j+1,lim,a['stop'],len(a['hist']),round(d.runtime(t)['sec'],2),flush=True)
                if str(np.load(out)['stop'])!='limit':break
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    rg.tang.lib()
    with get_context('spawn').Pool(int(sys.argv[1])) as w:w.map(calc,sys.argv[2:] or names(),chunksize=1)
