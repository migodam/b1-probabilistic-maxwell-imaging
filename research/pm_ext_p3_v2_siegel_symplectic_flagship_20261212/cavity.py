"""V8 dual-matched PEC resonator. The online operator never reads an object's fields."""
from base import *
from network import z_to_s,load_transfer
import geometry, design, stages
from intrinsic import waves,canonical
from scipy import linalg
B=O/'blind'
N=12
A0=np.array([1,4,7,8])
B0=np.setdiff1d(np.arange(N),A0)
freq=[.995,1.,1.115,1.12,1.006]
ntrain=4
dbs=(65,80)
ids=[f'B{k:02}' for k in range(1,9)]
upper=np.triu_indices(12)
FAMILY='closed_modal_dual'
def codes():
    rng=np.random.default_rng(191055)
    tol=1.+.02*rng.uniform(-1.,1.,size=(8,3,3))
    pat=np.array([rng.permutation(np.tile([0,1,2],8)) for _ in range(8)]).T
    return np.array([design.loads(pat,f,ron=2.,loss=2.,tolerance=tol) for f in freq])
def make(f,n):
    return geometry.build(frequency=f,fine=n,holdout=True,geometry=FAMILY)
def field(mod,x,jac=False,audit=False):
    z,j=mod.forward(x,jac=jac,audit=audit);s,d=z_to_s(z,j)
    return sym(s),(d+d.swapaxes(0,1))*.5 if jac else None
def reduce6(x):
    return x.reshape(6,2,6,2,6,2).mean(axis=(1,3,5))
def held(s,g):
    return s[12:,:12]@load_transfer(s[:12,:12],A0,g)
def groups():
    # Fifteen configurations of the same four Tx/Rx ports, matched elsewhere.
    chunks=np.array([A0,B0[:4],B0[4:]])
    pats=list(chunks)
    for k,l in [(0,1),(0,2),(1,2)]:
        for p in chunks[k].reshape(2,2):
            for q in chunks[l].reshape(2,2):pats.append(np.r_[p,q])
    from itertools import combinations
    seen={tuple(sorted((i,j))) for row in pats for i,j in combinations(row,2)}
    assert len(seen)==66
    return np.array(pats)
rows,cols=groups()[:,None,:,None],groups()[:,None,None,:]
def cross(s):
    idx=groups()
    return s[...,idx[:,:,None],idx[:,None,:]]
def merge(y):
    z=np.zeros(y.shape[:-3]+(N,N),complex);ct=np.zeros((N,N))
    for k,idx in enumerate(groups()):
        z[...,idx[:,None],idx[None,:]]+=y[...,k,:,:]
        ct[np.ix_(idx,idx)]+=1
    assert ct.min()>=1
    return z/ct,ct
def dev():
    # One development sphere never used as a blind target.
    axis=(np.arange(12)-5.5)/6.
    p=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1)
    x=7.*(norm(p-[.08,.21,-.08],axis=-1)<.68)
    rows=[]; g=codes()
    for l,f in enumerate(freq):
        mod=make(f,6)
        t=times();sc,d=field(mod,reduce6(x),True,True)
        dt=elapsed(t)
        v=np.random.default_rng(123).normal(size=(6,6,6));h=1.e-5
        fd=(field(mod,reduce6(x)+h*v)[0]-field(mod,reduce6(x)-h*v)[0])/(2*h)
        er=rel(d@v.ravel(),fd)
        blank=field(mod,x.ravel()[:216]*0)[0][:12,:12]
        t=times();fine=make(f,12)
        sf=field(fine,x,False,True)[0][:12,:12];del fine
        df=elapsed(t)
        raw=waves(sf,A0,g[l]);raw6=waves(sc[:12,:12],A0,g[l])
        r=dict(f=f,maxsv=norm(sf,2),schange=rel(sf,blank),trueflips=mask(canonical(sf,blank,A0)[1]),
          grid_s=rel(sc[:12,:12],sf),wave_rms=rms(raw),grid_rms=rms(raw-raw6),grid_rel=rel(raw6,raw),
          derivative=er,coarse_cpu=dt[1],fine_cpu=df[1])
        print(r,flush=True); rows.append(r)
        save(B/'dev'/f'sphere_{l}.npz',blank=blank,sf=sf,sc=sc,raw=raw,g=g[l],x=x)
    write(E/'sphere.csv',rows)
if __name__=='__main__':dev()
