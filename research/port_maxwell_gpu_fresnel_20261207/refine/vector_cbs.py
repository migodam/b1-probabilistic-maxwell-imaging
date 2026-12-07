"""Vector CBS and real CIE fixed-point controls on the exact embedded VIE."""
from collections import Counter
from time import perf_counter

import numpy as np

from batched_vie import DyadicGPU
from fourier_local import inverse_symbol, physical_six


def audit_rows(worker, x, inc, state):
    cp=worker.cp
    contrast=cp.asarray(x,dtype=cp.complex128)
    final=np.empty(len(state))
    for start in range(0,len(state),8):
        last=min(start+8,len(state))
        j=cp.asarray(state[start:last],dtype=cp.complex128)
        b=cp.asarray(inc[start:last],dtype=cp.complex128)*contrast
        g=worker.apply(j,audit=True)
        resid=b-(j-contrast*g)
        denominator=cp.linalg.norm(b,axis=1)
        final[start:last]=cp.asnumpy(cp.linalg.norm(resid,axis=1)/cp.where(denominator>0,denominator,1.))
    return final


def vector_cbs(physical, x, inc, *, width=8, max_iterations=384, plans=None):
    """Common-discrete vector CBS. Uses a complex reference on the padded grid.

    The cropped exact equation is unchanged when the iteration converges.
    Free-space radiation and passivity sufficient conditions of the continuous
    reference are not asserted for this particular periodic embedding.
    """
    cp=__import__("cupy")
    worker=DyadicGPU(physical,plans)
    n,p=physical.n,physical.pad
    volume=p**3
    green=physical_six(physical)
    beta=.5*(np.max(x.real)+min(0.,np.min(x.real)))
    alpha=1.10*max(.025,float(np.max(abs(x-beta))),float(abs(beta)))
    mu=beta+1j*alpha
    q=inverse_symbol(green,mu)
    ga=q.copy()
    ga[[0,3,5]]-=1
    ga/=mu
    q=cp.asarray(q,dtype=cp.complex64);ga=cp.asarray(ga,dtype=cp.complex64)
    real_x=cp.zeros((3,p,p,p),dtype=cp.complex64)
    real_x[:,:n,:n,:n]=cp.asarray(x.reshape(n,n,n,3).transpose(3,0,1,2),dtype=cp.complex64)
    v=real_x-cp.complex64(mu)
    gamma=cp.complex64(1j/alpha)*v
    x_cell=cp.asarray(x,dtype=cp.complex64)
    counters=Counter()
    out=np.zeros_like(inc,dtype=np.complex64)
    for first in range(0,len(inc),width):
        stop=min(first+width,len(inc)); b=stop-first
        field=cp.zeros((b,3,p,p,p),dtype=cp.complex64)
        plan=worker.get_fft_plan(field,axes=(-3,-2,-1),value_type="C2C")
        target=field[:,:,:n,:n,:n]
        target[...]=cp.asarray(inc[first:stop].reshape(b,n,n,n,3).transpose(0,4,1,2,3),dtype=cp.complex64)
        scale=np.float32(1/volume)
        tasks=b*volume

        def spectral(value, symbol, label):
            plan.fft(value,value,worker.cufft.CUFFT_FORWARD)
            worker.multiply(((tasks+255)//256,),(256,),
                            (value,symbol,np.int32(volume),np.int32(tasks),np.int32(0)))
            plan.fft(value,value,worker.cufft.CUFFT_INVERSE)
            counters[label]+=b
            counters["full_grid_fft_batches"]+=1
            value*=scale
            return value

        forcing=spectral(field,q,"background_rhs")
        electric=cp.zeros_like(field)
        b_physical=cp.asarray(inc[first:stop],dtype=cp.complex64)*x_cell
        denominator=cp.maximum(cp.linalg.norm(b_physical,axis=1),1e-25)
        for iteration in range(max_iterations):
            induced=spectral(electric*v,ga,"cbs_rhs")
            electric += gamma*(forcing+induced-electric)
            if (iteration+1)%12 and iteration+1<max_iterations:
                continue
            interior=electric[:,:,:n,:n,:n].transpose(0,2,3,4,1).reshape(b,-1)
            current=x_cell*interior
            ratio=cp.linalg.norm(b_physical-(current-x_cell*worker.apply(current)),axis=1)/denominator
            worst=float(cp.max(ratio).get())
            if not np.isfinite(worst) or worst>1e8 or worst<=4e-6:
                break
        out[first:stop]=current.get()
    start=perf_counter()
    residual=audit_rows(worker,x,inc,out)
    counters["fp64_audit_seconds"]=perf_counter()-start
    counters["fp64_audit_rhs"]=len(inc)
    return residual,{**counters,**worker.calls,"alpha":alpha,"background_contrast":beta}


def real_cie_fixed_state(physical, x, inc, *, width=16, beta=1., max_iterations=384, plans=None):
    """Fixed-material CIE contraction update, not an inverse CIE-I experiment."""
    worker=DyadicGPU(physical,plans)
    cp=worker.cp
    xd=cp.asarray(x,dtype=cp.complex64)
    local=1/(1+beta*xd)
    r_discrete=cp.asarray(inc,dtype=cp.complex64)*xd
    out=np.zeros_like(inc,dtype=np.complex64)
    for start in range(0,len(inc),width):
        stop=min(start+width,len(inc))
        rhs=r_discrete[start:stop]
        j=cp.zeros_like(rhs)
        denominator=cp.linalg.norm(rhs,axis=1)
        for iteration in range(max_iterations):
            resid=rhs-(j-xd*worker.apply(j))
            j+=local*resid
            if (iteration+1)%12 and iteration+1<max_iterations:
                continue
            maximum=float(cp.max(cp.linalg.norm(resid,axis=1)/cp.maximum(denominator,1e-25)).get())
            if not np.isfinite(maximum) or maximum>1e8 or maximum<=4e-6:
                break
        out[start:stop]=j.get()
    begin=perf_counter()
    err=audit_rows(worker,x,inc,out)
    return err,{**worker.calls,"fp64_audit_seconds":perf_counter()-begin,"fp64_audit_rhs":len(inc),"beta":beta}

