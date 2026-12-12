"""Offline, deterministic quadrature and noisy observations. Not imported by fit.py."""
from model import *
SHAPES=('shell','hollow','gap')
def density(p,family):
    if family=='shell':
        a=np.sum(((p-[-.018,.026,-.019])/[.463,.412,.452])**2,axis=1)<1
        b=np.sum(((p-[.102,-.047,.061])/[.244,.219,.254])**2,axis=1)<1
        return a*(.625+.375*b)
    if family=='hollow':
        c,s=np.cos(.17),np.sin(.17)
        q=(p-[.013,.021,-.017])@np.array([[c,-s,0],[s,c,0],[0,0,1]])
        a=np.all(abs(q)<[.425,.408,.439],axis=1)
        b=np.all(abs(q)<[.259,.254,.278],axis=1)
        cut=((q[:,0]-.05)**2+(q[:,1]+.05)**2<.171**2)&(q[:,2]>0)
        return a&~b&~cut
    assert family=='gap'
    axis=np.array([1.,.17,.12]);axis/=norm(axis)
    q=p-[-.006,.013,-.007]
    return (norm(q+.264*axis,axis=1)<.246)|(norm(q-.206*axis,axis=1)<.188)
def averages(family,n):
    p=grid(n)
    return np.mean([density(p+off/n,family) for off in grid(4)],axis=0)
def project(x,n):
    lo=np.maximum(np.arange(n)[:,None]/n,np.arange(N)[None,:]/N)
    hi=np.minimum((1+np.arange(n)[:,None])/n,(1+np.arange(N)[None,:])/N)
    B=np.maximum(hi-lo,0)*N
    return np.einsum('abc,ai,bj,ck->ijk',x.reshape(n,n,n),B,B,B,optimize=True).ravel()
def main(dest=BASE,dev=False):
    rows=[]
    for n,cut in ([(24,0)] if dev else [(24,0),(32,0),(32,4)]):
        phi,lam=basis(n,cut)
        B,H,ref=measure(FREQ,lam,np.zeros((len(lam),)*2))
        for idx,family in enumerate(SHAPES[:2] if dev else SHAPES):
            x=averages(family,n)
            a=phi.reshape(n**3*3,len(lam))
            mat=a.T@(a*np.repeat(x,3)[:,None])
            for eps in ([9] if dev else [6,9,12]):
                name=f'{family}_e{eps:02d}'
                key=f'pm_p2_v2_pec500_20261212_{name}_n{n}'+('_cut' if cut else '')
                t=perf_counter()
                peak=eps-1
                S,h,audit=measure(FREQ,lam,peak*mat)
                assert audit['smax']<=1+1e-10
                noise=np.random.default_rng(193919+idx)
                def perturb(Z):
                    return Z+NOISE*(noise.normal(size=Z.shape)+1j*noise.normal(size=Z.shape))/np.sqrt(2.)
                sn,hn=perturb(S),perturb(h)
                path=dest/(str(n)+('_cut' if cut else ''))
                for part in ['legal','vault']:(path/part).mkdir(exist_ok=True,parents=True)
                np.savez_compressed(path/'legal'/(name+'.npz'),data=sn[:-1])
                np.savez_compressed(path/'vault'/(name+'.npz'),x=project(x*peak,n),xs=x*peak,b=B,
                   hb=H,S=S,H=h,sn=sn,hn=hn,mat=mat*peak)
                rows.append(dict(id=key,shape=family,eps=eps,n=n,cut=cut,scalar_voxels=n**3,
                    modes=len(lam),n_train=sn[:-1].size,n_h1=hn[:-1].size,n_h2=sn[-1].size,
                    volume_frac=float(x.mean()),seconds_net=perf_counter()-t,**audit))
    save_csv(dest/'generated.csv',rows)
    print(len(rows),'systems, maximum column residual',max(r['residual'] for r in rows),flush=True)
if __name__=='__main__':main(dev='--dev' in sys.argv)

