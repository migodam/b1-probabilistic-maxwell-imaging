"""Full ROI test of the causal explanation of the historical T4 timeouts."""
from pathlib import Path
import os,sys,csv,json
from time import perf_counter,process_time
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigs
from scipy.fft import fftn,ifftn
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SRC=ROOT/'research/port_maxwell_gpu_fresnel_20261207/refine'
sys.path.insert(0,str(SRC))
from fresnel_dbim import wave_number,FIT_MHZ
from kernel3 import Kernel3
BASE=ROOT/'.artifacts/port_maxwell_gpu_fresnel_20261207/colab_t4/fresnel_verified_sealed/iop_processed'
OUT=HERE/'results'/'t4'
OUT.mkdir(exist_ok=True)
CASES={'target-01':'TwoCubes','target-03':'CubeSpheres'}
def receive():
    for name,label in CASES.items():
        d=BASE/name/'cie'
        file=OUT/(label+'.npz')
        if file.exists():continue
        x=np.load(d/'material.npz')['material']
        assert not np.any(x[1]) and x[0].min()>=0 and x[0].max()<=7
        assert np.array_equal(x,np.load(d/'checkpoint_material.npz')['material'])
        f=json.loads((d/'sealed_receipt.json').read_text())['fit_receipt']
        assert f['cie_stages'][0]['beta_current']==6
        keep={k:f[k] for k in ('cie_stages','audit','stop_reason','final_training_rel_l2')}
        (OUT/(label+'.json')).write_text(json.dumps(keep,indent=2)+'\n')
        np.savez_compressed(file,x=x[0])
def bound(k,beta):
    # Norm of a padded circulant majorizes its principal compression. Compute block SVD.
    h=k.hat.reshape(-1,6)
    top=0.
    for i in range(0,len(h),4096):
        part=h[i:i+4096,:][:,[[0,1,2],[1,3,4],[2,4,5]]]
        part+=beta*np.eye(3)
        top=max(top,np.linalg.svd(part,compute_uv=False)[:,0].max())
    return top
def schur(k,beta,r):
    # Entrywise absolute comparison operator. Positive weight iteration then Collatz bound.
    st=ifftn(k.hat,axes=(0,1,2))
    st[0,0,0,[0,3,5]]+=beta
    h=np.moveaxis(fftn(abs(st),axes=(0,1,2)),-1,0)
    v=np.ones(len(r))
    best=np.inf
    for j in range(7):
        z=k.apply(v*r,spectrum=h).real.ravel()
        best=min(best,np.max(z/v))
        v=np.maximum(z,1.e-6)
    return best
def full():
    receive()
    rows=[]
    for f in [7250]+[x for x in FIT_MHZ if x!=7250]:
        mark=perf_counter();cpu=process_time()
        k=Kernel3(24,.16,wave_number(f))
        for beta in [0,6]:
            bound_circ=bound(k,beta)
            for name in CASES.values():
                x=np.load(OUT/(name+'.npz'))['x'].astype(float).ravel()
                r=np.repeat(x/(1+beta*x),3)
                up=bound_circ*r.max()
                other=schur(k,beta,r) if up>.92 else None
                row=dict(name=name,mhz=f,beta=beta,chi_max=x.max(),nonzero=np.count_nonzero(x),
                         padded_norm=bound_circ,bound_circ=up,bound_schur=other,
                         bound=min(up,other if other is not None else np.inf))
                if f in (4000,7250):
                    def mv(u):return (k.apply(u*r).ravel()+beta*r*u)
                    A=LinearOperator((len(r),len(r)),dtype=complex,matvec=mv)
                    rng=np.random.default_rng(3941)
                    vals=[]
                    for q in range(2):
                        v0=rng.standard_normal(len(r))+1j*rng.standard_normal(len(r))
                        eig,vec=eigs(A,v0=v0,k=2,tol=1e-8,ncv=24,which='LM',maxiter=100)
                        p=abs(eig).argmax()
                        vals.append(abs(eig[p]))
                        row['res'+str(q)]=np.linalg.norm(mv(vec[:,p])-eig[p]*vec[:,p])
                    row.update(ritz=max(vals),spread=abs(vals[0]-vals[1]))
                    assert row['ritz']<row['bound']+1.e-9
                rows.append(row)
        print(f,[(r['name'],r['beta'],round(r['bound'],5),r.get('ritz')) for r in rows[-4:]],flush=True)
        for r in rows[-4:]:
            r.update(frequency_wall=perf_counter()-mark,frequency_cpu=process_time()-cpu)
        with (HERE/'results'/'t4_endpoint.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
if __name__=='__main__':full()
