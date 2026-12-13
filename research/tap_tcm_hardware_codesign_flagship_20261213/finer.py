"""Fixed 10-cubed fine-grid continuation. Never uses truth, held waves, or other designs."""
import invert as v,numpy as np
from invert import d,h,model,metal,runpath,fitpath,Raw,solve
from pathlib import Path
import sys
def configure():
    v.N=10;v.n=1000;v.eye=np.eye(v.n)
    v.left,v.right=v.lines()
    def continuum(x,method):
        delta=x[v.left]-x[v.right]
        scale=.22*.8
        t=np.sqrt(delta**2+scale**2)
        q=.22*.8**3;r=1.3*.8**3;c=1.45*.8**2
        return .5*q*x@x+r*x.sum()+c*(t-scale).sum(),v.matrix(c/t)+q*v.eye,r
    v.penalty=continuum
def run(arm):
    a=metal(arm)
    ms=[model.model(a,f,10) for f in h.FS]
    cfg=[h.config(v.use(arm),f) for f in h.FS]
    packet=dict(np.load(runpath(arm,'main','new')))
    for j in range(8):
        dest=fitpath(arm,'main','new','n10','empty',j)
        if dest.is_file():continue
        st=d.clock()
        xp=np.load(fitpath(arm,'main','new','primary','empty',j))
        start=d.resample(xp['x'].reshape((8,)*3),10).ravel()
        obs=Raw(ms,cfg,packet,j,'empty',arm)
        out=solve(obs,'n10',24,start=start)
        tm=d.runtime(st)
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,**out,**tm,setup_sec=float(xp['sec']),setup_cpu=float(xp['cpu']),limit=24)
        print(arm,j+1,len(out['hist']),out['stop'],tm,flush=True)
if __name__=='__main__':
    configure()
    for arm in sys.argv[1:]:
        if arm=='prep':
            for a in ('S1','S2'):
                for f in (*h.FS,h.TEST):model.model(a,f,10)
        else:run(arm)
