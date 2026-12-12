"""Independent current-space, complex128 holdout replay on a predeclared subset."""
import os,sys,csv,json
from time import perf_counter
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import cupy as cp
here=Path(__file__).resolve().parent
base=here.parents[1]
art=base.parent/'.artifacts'/here.parent.name
sys.path.insert(0,str(base/'port_maxwell_highres_3d_benchmark_20261211'))
from physics import Fixture
from contract import coded,held_probe_response,FREQUENCIES

def solve(f,x):
    ids=np.flatnonzero(x.ravel()>0)
    if not len(ids): return f.background_S,0.
    m=len(ids)
    xyz=np.column_stack(np.unravel_index(ids,(f.n,)*3))
    inds=(np.arange(3)[:,None]*f.n**3+ids[None]).T.ravel()
    B=f._B128_t[:,inds].T
    X=f.alpha*np.repeat(x.ravel()[ids],3)
    q=cp.asarray(xyz)
    r=(q[:,None,:]-q[None,:])%f.pad
    K=cp.asarray(f._stencil,dtype=cp.complex128)[:,r[...,0],r[...,1],r[...,2]]
    order=cp.asarray([[0,1,2],[1,3,4],[2,4,5]])
    # Voxel-major degree ordering, independent of the component-major FFT implementation.
    G=K[order].transpose(2,0,3,1).reshape(3*m,3*m)
    del K,r
    chi=cp.asarray(X)
    A=-chi[:,None]*G
    A[cp.diag_indices(3*m)]+=1
    rhs=chi[:,None]*cp.asarray(B[:,:16])
    j=cp.linalg.solve(A,rhs)
    residual=cp.linalg.norm(j-chi[:,None]*(cp.asarray(B[:,:16])+G@j),axis=0)/cp.linalg.norm(rhs,axis=0)
    Z=f._Z0.copy()
    Z[:,:16]+=f.port_factor*(B.T@cp.asnumpy(j))
    S,_=f._terminal(Z,None)
    return S,float(cp.max(residual))

def rel(y,z):return float(np.linalg.norm(y-z)/np.linalg.norm(z))

def main():
    path=art/'synthetic'
    codes=np.load(art/'acquisition'/'legal'/'design.npz')['gamma']
    meta=json.loads((path/'formal'/'sealed.json').read_text())
    assert meta['complete']
    models=[Fixture(12,f,held=True) for f in FREQUENCIES]
    with (path/'held_audit.csv').open('w',newline='') as fd:
        out=None
        for target in meta['cases']:
            methods=['Shape-Port']
            if target in ('shell_e09','hollow_e09'):methods+=['DBIM-LM']
            for method in methods:
                name=target+'_'+method+'.npz'
                t=perf_counter()
                with np.load(path/'formal'/'predictions'/'wall180'/name) as pred:
                    x=pred['x']
                    rows=[solve(f,x) for f in models]
                    wave=[s for s,_ in rows]
                    h1=np.stack([held_probe_response(s,code) for s,code in zip(wave[:4],codes)])
                    h2=coded(wave[4][:16,:16],codes[4])
                    with np.load(path/'formal'/'runs'/name) as b:
                        S=b['scat'][int(pred['selected'])]
                    result=dict(target=target,method=method,dimensions=int(3*np.count_nonzero(x)),
                        train_network_relative=rel(np.array(wave[:4])[:,:16,:16],S),
                        h1_relative=rel(h1,pred['h1']),h2_relative=rel(h2,pred['h2']),
                        current_residual=max(r for _,r in rows),seconds=perf_counter()-t)
                    print(result,flush=True)
                    if out is None:
                        out=csv.DictWriter(fd,fieldnames=list(result))
                        out.writeheader()
                    out.writerow(result)
                    fd.flush()
                cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':main()
