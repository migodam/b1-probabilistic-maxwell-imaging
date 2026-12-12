"""Small algebra and adjoint tests on each true PP mask (training only)."""
from physics import *
from masked import reference
from evaluate import csvwrite

def check(t,f):
    with np.load(OUT/t/f'input/{f}.npz') as z:b=S(f=f,**dict(z))
    rng=np.random.default_rng(1212)
    a=rng.normal(size=b.e.shape)+1j*rng.normal(size=b.e.shape)
    u=rng.normal(size=b.e.shape)+1j*rng.normal(size=b.e.shape)
    block,eprime,d=reference(b)
    H=b.h/b.scale
    a1=block.green(a)
    a2=block.green_adjoint(u)
    left=np.vdot(a1,u); right=np.vdot(a,a2)
    err_adj=abs(left-right)/max(abs(left),1e-30)
    # Independently loop over actual receiver sets, no vectorized mask.
    direct=b.e+b.g@a
    v=direct.copy()
    for k in range(a.shape[1]):
        ids=np.flatnonzero(b.mask[:,k])
        h=H[ids]
        v[:,k]-=1j*d*h.T@(h@a[:,k]-b.data[ids,k]/b.scale)
    err_mix=norm(v-eprime-a1)/norm(v)
    b.data=(b.h@a).copy()
    b.data[~b.mask]=np.nan+1j*np.nan
    block2,eprime2,_=reference(b)
    err_exact=norm(eprime2+block2.green(a)-direct)/norm(direct)
    assert max(err_mix,err_adj,err_exact)<2e-11
    return dict(target=t,f_MHz=f,d=d,mask_mixture=err_mix,adjoint=err_adj,noiseless_invariance=err_exact)
if __name__=='__main__':
    rows=[check(t,f) for t in TARGETS for f in FIT_MHZ]
    print({k:max(r[k] for r in rows) for k in ('mask_mixture','adjoint','noiseless_invariance')},flush=True)
    csvwrite('mask_checks.csv',rows)
