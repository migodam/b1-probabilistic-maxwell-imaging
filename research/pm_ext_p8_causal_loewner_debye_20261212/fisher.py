"""Debye single-voxel bounds, real-array rank, and finite-sampling counterexamples."""
from pathlib import Path
import csv, json
import numpy as np
from scipy.linalg import svdvals
from scipy.fft import idctn
from b_model import FREQ, TAU, EPS0, BASE, Fixture, contract, RUN, debye

HERE=Path(__file__).resolve().parent
OUT=HERE/'evidence'
W0=6*np.pi*1e9
SIG0=W0*EPS0

def fisher(f,tau=TAU,p=None):
    f=np.atleast_1d(f).astype(float)
    t=3/f
    x=2*np.pi*1e9*tau*f
    d=1/(1+x*x)
    c=np.array([np.ones_like(x),d*(1+1j*x),1j*t]).T
    p=np.ones(len(f))/len(f) if p is None else p/p.sum()
    g=(c.conj().T@(p[:,None]*c)).real
    mu,nu=p@d,p@t**2
    beta=W0*tau*mu/nu
    gap=p@((d-mu)**2+(x*d-t*beta)**2)
    np.testing.assert_allclose(g,[[1,mu,0],[mu,mu,W0*tau*mu],[0,W0*tau*mu,nu]],atol=2e-14)
    np.testing.assert_allclose(np.linalg.det(g),nu*gap,atol=1e-14)
    vals=svdvals(np.vstack((c.real*np.sqrt(p[:,None]),c.imag*np.sqrt(p[:,None]))))
    rank=int(np.count_nonzero(vals>1e-12*vals[0]))
    if rank==3:
        kappa=(vals[0]/vals[-1])**2
        lo=max(1,nu)*(1+mu**2+beta**2)/gap
        hi=np.trace(g)**3/(4*nu*gap)
        assert lo <= kappa*(1+1e-7) and kappa <= hi*(1+1e-7)
    else:
        lo=kappa=hi=np.inf
    return dict(tau_ps=tau*1e12,f_GHz=' '.join(map(str,f)),rank=rank,mu=mu,nu=nu,
                beta=beta,delta=gap,lower=lo,kappa=kappa,upper=hi)

def array():
    with np.load(RUN/'legal/design.npz') as m:
        gamma=m['gamma']
    noise=contract.acquisition_times(70)['coded']['thermal_sigma']
    cols=[]
    weights=[]
    net=[]
    for i,f in enumerate(FREQ[:-1]):
        op=Fixture(12,f)
        support=(abs(op.points)<=.52).all(1)
        assert support.sum()==1000
        s,j,_,_=op.evaluate(np.zeros(12**3),jac=True)
        _,load=contract.coded(s,gamma[i],derivative=True)
        # Left multiplication by a complex isometry preserves the real Gram matrix.
        r=np.linalg.qr(load,mode='r')
        w=r@(j[contract.UPPER][:,support])/(BASE*noise)
        net.append(svdvals(r))
        weights.append(np.sum(abs(w)**2,axis=0))
        b=1/(1-2j*np.pi*f*1e9*TAU)
        u=np.column_stack((w,w*b,w*(3j/f)))
        cols.extend((u.real,u.imag))
    weights=np.array(weights)
    k=np.array([fisher(FREQ[:-1],p=p)['kappa'] for p in weights.T])
    m=np.vstack(cols)
    # Low-order spatial example, exactly orthonormal DCT-II basis on the search cube.
    modes=np.zeros((27,10,10,10))
    modes[(np.arange(27),*np.unravel_index(np.arange(27),(3,)*3))]=1
    basis=idctn(modes,axes=(1,2,3),norm='ortho').reshape(27,-1).T
    sv=svdvals(m)
    reduced=svdvals(np.column_stack([h@basis for h in np.hsplit(m,3)]))
    np.savez_compressed(OUT/'fisher_spectra.npz',network=np.array(net),full=sv,dct27=reduced,
                        weight=weights,voxel_kappa=k,points=op.points[support])
    def stats(v):
        return dict(max=float(v[0]),min=float(v[-1]),rank_rtol_1e9=int(sum(v>v[0]*1e-9)),
                    above_noise=int(sum(v>1)),above_1pct=int(sum(v>.01*v[0])))
    return dict(sigma_unit_S_m=SIG0,sigma_real=noise,compressed_shape=m.shape,full=stats(sv),
                dct27=stats(reduced),network=[stats(ni) for ni in net],
                voxel_kappa_min_med_max=np.quantile(k,[0,.5,1]).tolist())

def counterexamples():
    # A rank-one passive branch with a finite grid of exact transmission zeros.
    f=np.linspace(.5,4,141)
    def invisible(t):
        if t in f: return 0j
        z=1j*t
        return 1/(1+.001*np.sum(z/(z**2+f**2)))
    hidden=np.array([invisible(t) for t in f])
    mid=np.array([invisible(t) for t in (f[1:]+f[:-1])*.5])
    # A high-Q, low-order series branch with its peak centered between samples.
    peak=2.5375
    res=[]
    for q in (53.4,500,5000,50000):
        z=1j*f/peak
        y=1/(1+q*(z+1/z))
        res.append(dict(Q=q,peak_GHz=peak,sampled_max=float(abs(y).max()),true_max=1.))
    # A pair of passive tissue-like parameter triples exactly equal at 3 GHz.
    theta=np.array([3.116,1.592,.05])
    x=W0*TAU
    v=np.array([-1/(1+x*x),1.,-SIG0*x/(1+x*x)])
    other=theta+v
    assert (other>0).all()
    diffs={str(f):float(abs(debye(theta,f)-debye(other,f))) for f in (2.4,2.99,3.,3.01,4.2,4.6)}
    return dict(invisible_grid_max=float(abs(hidden).max()),invisible_mid_min=float(abs(mid).min()),
                invisible_mid_max=float(abs(mid).max()),series_resonance=res,
                same_at_3GHz=[theta.tolist(),other.tolist()],eps_abs_difference=diffs)

def main():
    OUT.mkdir(exist_ok=True)
    rows=[dict(test=name,**fisher(f,tau)) for name,f,tau in [
        ('single',[3],TAU),('pair',[2.4,4.2],TAU),('B',FREQ[:-1],TAU),
        ('narrow',[2.99,3.01],TAU),('very_narrow',[2.999,3.001],TAU),
        ('fast_relaxation',FREQ[:-1],1e-13),('zero_tau',FREQ[:-1],0),
        ('low_high',[.5,4],TAU)]]
    with (OUT/'fisher.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
    result=dict(array=array(),counter=counterexamples())
    (OUT/'fisher.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
