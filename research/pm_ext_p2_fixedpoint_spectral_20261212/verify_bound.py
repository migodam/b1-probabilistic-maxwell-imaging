"""Prove full-grid spectral bounds by a positive Fourier envelope.

Use a scalar circulant majorant for every dyadic block. A Schur complement
reduces the certificate to a small Hermitian matrix on the retained Fourier bins.
"""
from t4_endpoint import *
from scipy.linalg import eigvalsh
def envelope(k,beta):
    h=k.hat.reshape(-1,6)
    sv=[]
    for i in range(0,len(h),4096):
        part=h[i:i+4096,:][:,[[0,1,2],[1,3,4],[2,4,5]]]
        part+=beta*np.eye(3)
        sv.append(np.linalg.svd(part,compute_uv=False)[:,0])
    return np.concatenate(sv).reshape(k.hat.shape[:3])
def upper(sv,r,limit=380,verbose=False):
    pad=sv.shape
    tau=np.partition(sv.ravel(),-1-limit)[-1-limit]
    keep=sv>tau+1e-10
    tau=max(tau,sv[~keep].max())
    coords=np.argwhere(keep)
    ix=tuple(np.moveaxis(coords[:,None]-coords[None,:],-1,0))
    v=np.sqrt(sv[keep]-tau)
    ceiling=sv.max()*r.max()
    floor=tau*r.max()
    low,high=floor,ceiling+1e-9
    if verbose: print('initial',limit,len(coords),tau,floor,high,flush=True)
    def witness(t):
        den=t-tau*r
        q=fftn(r/den,pad)/sv.size
        m=(v[:,None]*q[ix])*v[None,:]
        return float(eigvalsh(m,subset_by_index=(len(m)-1,len(m)-1),check_finite=False)[0])
    if len(v)==0:return high,0,tau,0.,floor
    for j in range(12):
        mid=(low+high)/2
        if witness(mid)<1-1e-8:high=mid
        else:low=mid
    return high,len(v),tau,witness(high),floor
def all_bounds():
    receive()
    out=[]
    for f in reversed(FIT_MHZ):
        start=perf_counter();cpu=process_time()
        k=Kernel3(24,.16,wave_number(f))
        for beta in [0,6]:
            sv=envelope(k,beta)
            for name in CASES.values():
                x=np.load(OUT/(name+'.npz'))['x'].astype(float)
                r=x/(1+beta*x)
                circ=sv.max()*r.max()
                target,count,tau,wit,lo=upper(sv,r,limit=360)
                if target>.95:
                    target,count,tau,wit,lo=upper(sv,r,limit=760)
                final=min(circ,target)
                assert wit<1 and target>lo
                row=dict(name=name,mhz=f,beta=beta,chi_max=float(x.max()),n_nonzero=np.count_nonzero(x),
                   bound=final,pad=circ,majorant=target,tau=tau,base=lo,n_bins=count,schur_max=wit)
                out.append(row)
        print(f,[round(x['bound'],6) for x in out[-4:]],flush=True)
        for r in out[-4:]:r.update(frequency_wall=perf_counter()-start,frequency_cpu=process_time()-cpu)
        with (HERE/'results'/'t4_bound.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(out[0]))
            w.writeheader();w.writerows(out)


def tighten(source=None):
    """Only repeat inconclusive bounds at increased rank. Preserve the first pass."""
    source=source or HERE/'results'/'t4_bound.csv'
    with source.open() as fp:rows=list(csv.DictReader(fp))
    for row in rows:
        if float(row['bound'])<1:continue
        f=int(row['mhz']);b=int(row['beta']);name=row['name']
        start=perf_counter();cpu=process_time()
        sv=envelope(Kernel3(24,.16,wave_number(f)),b)
        x=np.load(OUT/(name+'.npz'))['x'].astype(float)
        r=x/(1+b*x)
        val,n,tau,test,lo=upper(sv,r,limit=1050,verbose=True)
        assert test<1 and val>lo
        row.update(bound=val,majorant=val,tau=tau,base=lo,n_bins=n,schur_max=test,
                   extra_wall=perf_counter()-start,extra_cpu=process_time()-cpu)
        print('refined',name,f,b,val,test)
    with (HERE/'results'/'t4_certified.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

if __name__=='__main__':
    if '--resume' not in sys.argv:all_bounds()
    tighten()
