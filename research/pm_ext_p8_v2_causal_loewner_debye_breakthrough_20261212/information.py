"""Pre-inversion experiment: spectral rank, coded-array Fisher and a loss-only counterexample."""
from time import perf_counter,process_time
import csv, json
import numpy as np
from scipy.linalg import svdvals
from scipy.fft import idctn
from b_model import FREQ, BASE, EPS0, Fixture, contract, HERE, RUN, ensure_design
SIG0=2*np.pi*3e9*EPS0
OUT=HERE/'evidence'
NA=np.array([2.4,3.,3.6,4.2])
WI=np.array(FREQ[:6])
def columns(f,kind='fixed',tau=13.,de=1.,alpha=0.):
    f=np.atleast_1d(f)
    def law(t,a):
        z=(-2j*np.pi*f*t*.001)**(1-a)
        return 1/(1+z)
    d=law(tau,alpha)
    v=np.ones_like(f)
    if kind=='two':return np.column_stack((v,law(8.,0.),law(20.,0.),3j/f))
    cols=[v,d,3j/f]
    if kind in ('free','cole'):
        cols.append(-(1-alpha)*de*d*(1-d)) # d/d log(tau)
    if kind=='cole':cols.append(de*d*(1-d)*np.log(-2j*np.pi*f*tau*.001))
    return np.column_stack(cols)
def stats(c,weights):
    v=np.sqrt(weights)[:,None]*c
    A=np.vstack((v.real,v.imag))
    s=svdvals(A)
    k=(s[0]/s[-1])**2 if s[-1]>s[0]*1e-12 and len(s)==c.shape[1] else np.inf
    a=np.delete(A,1,axis=1)
    unique=np.linalg.norm(A[:,1]-a@np.linalg.lstsq(a,A[:,1],rcond=None)[0])**2
    return int((s>1e-12*s[0]).sum()),float(k),float(unique)
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def score():
    rows=[]
    for band,f in [('narrow',NA),('wide',WI),('narrow6',np.linspace(2.4,4.2,6)),('wide4',np.linspace(1.5,6.5,4))]:
        for m in ['fixed','two','free','cole']:
            for scale in ([1] if m in ('fixed','two') else [0.,.01,1.,1.708,41.48]):
                c=columns(f,m,de=scale,alpha=.05 if m=='cole' else 0.)
                rank,k,u=stats(c,np.ones(len(f))/len(f))
                rows.append(dict(panel=band,law=m,delta_e=scale,rank=rank,kappa=k,delta_info=u))
                if m=='fixed':
                    print(band,rank,'kappa %.3f, Schur %.6f'%(k,u))
    write('info_spectral.csv',rows)
    for a in (0.,.051):
        f=WI
        def d(t,x):return 4.7/ (1+(-2j*np.pi*f*t*.001)**(1-x))
        diff=1e-6
        deriv=columns(f,'cole',de=4.7,alpha=a)[:,3:]
        ref=np.column_stack([(d(13*np.exp(diff),a)-d(13*np.exp(-diff),a))/(2*diff),
            (d(13,a+diff)-d(13,a-diff))/(2*diff)])
        np.testing.assert_allclose(ref,deriv,rtol=2e-8)
def array(n,f,label):
    with np.load(RUN/'legal/design.npz') as m:codes=m['codes']
    noise=contract.acquisition_times(70)['coded']['thermal_sigma']
    g=columns(f)
    weights=[]
    svals=[]
    cols=[]
    for i,t in enumerate(f):
        op=Fixture(n,float(t),fine=True)
        support=(np.abs(op.points)<=.52).all(1)
        m=n-2
        assert support.sum()==m**3
        s,j,_,_=op.evaluate(np.zeros(n**3),jac=True)
        _,load=contract.coded(s,contract.load_states(codes,t),derivative=True)
        r=np.linalg.qr(load,mode='r')
        w=r@j[contract.UPPER][:,support]/(BASE*noise)
        svals.append(svdvals(r))
        weights.append(np.sum(abs(w)**2,axis=0))
        T=np.column_stack([w*a for a in g[i]])
        cols.extend((T.real,T.imag))
    weights=np.array(weights)
    G=np.einsum('fa,fb,fv->vab',g.conj(),g,weights,optimize=True).real
    k=np.linalg.cond(G)
    info=1/np.linalg.inv(G)[:,1,1]
    local_std=1/np.sqrt(info)
    M=np.vstack(cols)
    del cols
    modes=np.zeros((27,m,m,m))
    modes[(np.arange(27),*np.unravel_index(np.arange(27),(3,)*3))]=1.
    basis=idctn(modes,axes=(1,2,3),norm='ortho').reshape(27,-1).T
    reduced=svdvals(np.column_stack([h@basis for h in np.hsplit(M,3)]))
    sv=svdvals(M,overwrite_a=True)
    del M
    def summary(x):
        return dict(rank=int((x>1e-9*x[0]).sum()),above_one=int((x>1).sum()),maximum=float(x[0]),minimum=float(x[-1]))
    quant=lambda x:np.quantile(x,[0,.5,1.]).tolist()
    out=dict(n=n,band=label,unknowns=3*m**3,real_upper=272*len(f),summary=summary(sv),dct27=summary(reduced),
        network_ranks=[summary(v)['rank'] for v in svals],voxel_kappa=quant(k),voxel_delta_std=quant(local_std))
    np.savez_compressed(OUT/f'info_{n}_{label}.npz',network=np.array(svals),sigma=sv,dct=reduced,w=weights,
                         single_voxel_kappa=k,delta_std=local_std,xyz=op.points[support])
    print(json.dumps(out),flush=True)
    return out,weights
def attenuation(weights):
    # Local single-voxel FIM under a separately specified raw-signal transfer model.
    # Not a Maxwell simulation for a different bath.
    c=columns(WI)
    rows=[]
    for length in [.02,.04,.08]:
        for sigma in [0,.125,.25,.5,1,2,3,4,6,8,10,20,50]:
            omega=2*np.pi*WI*1e9
            k=omega/299792458.*np.sqrt(BASE+1j*sigma/(omega*EPS0))
            amp=np.exp(-k.imag*length)
            atten=weights*amp[:,None]**2
            gram=np.einsum('fa,fb,fv->vab',c.conj(),c,atten,optimize=True).real
            # Stable projection and smallest attainable information over the fixed voxel family.
            d=c[:,1]
            p=atten/np.sum(atten,axis=0)
            mu=p.T@d.real
            beta=(p.T@(d.imag*3/WI))/(p.T@((3/WI)**2))
            unique=np.sum(atten*abs(d[:,None]-mu[None,:]-3j/WI[:,None]*beta[None,:])**2,axis=0)
            assert np.min(unique)>0
            q=np.quantile(1/np.sqrt(unique),[0,.5,1])
            rows.append(dict(path_mm=length*1e3,sigma_b=sigma,transfer_1p5=amp[0],transfer_6p5=amp[-1],
                 min_delta_std=q[0],med_delta_std=q[1],max_delta_std=q[2],fraction_unresolved_1p592=float(np.mean(1.592*np.sqrt(unique)<1)),
                 med_kappa=np.median(np.linalg.cond(gram))))
    write('info_loss.csv',rows)
def main():
    start,cpu=perf_counter(),process_time()
    OUT.mkdir(exist_ok=True)
    ensure_design()
    score()
    arrays=[]
    for n in (12,16):
        for f,label in [(NA,'narrow'),(WI,'wide')]:
            rec,w=array(n,f,label)
            arrays.append(rec)
    attenuation(w)
    contract.write_json(OUT/'info_array.json',dict(sigma_scale=SIG0,arrays=arrays,wall_s=perf_counter()-start,cpu_s=process_time()-cpu))
if __name__=='__main__': main()
