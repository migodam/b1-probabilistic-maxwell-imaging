"""Exact diagonal in an orthonormal, prior-scaled block basis. No holdout channels."""
from itertools import product
import time
import numpy as np
import torch

def basis():
    signs=np.array(list(product((-1.,1.),repeat=3)))
    bits=np.array(sorted(product((0,1),repeat=3),key=sum))
    return np.prod(signs[:,None,:]**bits[None,:,:],axis=2)/np.sqrt(8)

def resolve(st,sigma,s70):
    tick=time.perf_counter()
    G=st.jac[0]
    assert G.dtype==torch.float64 and G.shape==(1088,13824) and G.is_cuda
    x=st.x
    w=18.*(sigma/s70)**2/np.minimum(2.,np.sqrt(.15**2+x*x))
    scale=torch.as_tensor((1.+x/3.)**2/np.sqrt(w*2.),device=G.device)
    B=G*scale[None,:]
    H=B@B.T
    H.diagonal().add_(1.)
    L=torch.linalg.cholesky(H)
    T=torch.linalg.solve_triangular(L,B,upper=False)
    W=torch.as_tensor(basis(),device=G.device)
    tc=T.view(1088,12,2,12,2,12,2).permute(0,1,3,5,2,4,6).reshape(-1,8)
    pattern=(tc@W).view(1088,-1,8).square().sum(0)
    # Test trace identity independently via the wave-space inverse.
    tr=1088.-torch.cholesky_inverse(L).diagonal().sum()
    discrepancy=float(abs(pattern.sum()-tr)/tr)
    assert discrepancy<1e-7,discrepancy
    # Also check a single signed column directly against B and the wave solve.
    i=1728//3+13;k=2
    orig=B.reshape(1088,12,2,12,2,12,2)
    index=np.unravel_index(i,(12,12,12))
    v=orig[:,index[0],:,index[1],:,index[2],:].reshape(1088,8)@W[:,k]
    direct=v@torch.cholesky_solve(v[:,None],L).flatten()
    error=float(abs(pattern[i,k]-direct))
    assert error<1.e-7 and pattern.min()>=0 and pattern.max()<=1.+1e-7
    lev=pattern.T.contiguous().reshape(8,12,12,12).cpu().numpy()
    return lev,dict(trace=float(tr),err=discrepancy,probe=error,minimum=float(lev.min()),maximum=float(lev.max()),
                    by_degree=[float(u.mean()) for u in (lev[:1],lev[1:4],lev[4:7],lev[-1:])],
                    resolution_s=time.perf_counter()-tick)
