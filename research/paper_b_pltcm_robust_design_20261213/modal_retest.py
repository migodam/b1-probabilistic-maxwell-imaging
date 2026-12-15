"""Supplementary check of the mesh dependence of the classical TCM control."""
from common_b import *
from fast import FastBox
from multiprocessing import get_context
def measure(name):
    t=d.clock();modes=[];checks=[];powers=[];eigs=[];ng=[]
    for f in h.FS:
        b=FastBox(geom(name),f)
        eig,U=la.eigh(b.z.imag,b.z.real,driver='gvd')
        P=U.T@b.b[:,d.active];q=P/(1+1j*eig)[:,None]
        u=U@q
        checks.append(d.rel(b.z@u,b.b[:,d.active]))
        w=(abs(q)**2).sum(axis=1)
        cuts=np.flatnonzero(np.r_[True,np.diff(eig)>1e-7*(1+abs(eig[:-1]))])
        a=np.add.reduceat(w,cuts)
        modes.append(a.sum()**2/(a@a))
        ng.append(len(a));eigs.append(eig);powers.append(w)
        del b,U
    assert max(checks)<1.e-6
    s=OUT/'tcm';s.mkdir(exist_ok=True)
    safe(s/(name+'.npz'),eig=eigs,power=powers,groups=ng,res=checks,part=modes)
    out=dict(id=name,coarse=read(OUT/'coarse'/f'{name}.json')['TCM'],main=np.mean(modes),res=max(checks),**d.runtime(t))
    print(out,flush=True);return out
if __name__=='__main__':
    names=[r['id'] for r in csvread(OUT/'balanced.csv')]
    with get_context('spawn').Pool(int(sys.argv[1])) as w:rows=w.map(measure,names,chunksize=1)
    d.table(OUT/'tcm.csv',rows)
    print('Winner',max(rows,key=lambda r:r['main'])['id'])
