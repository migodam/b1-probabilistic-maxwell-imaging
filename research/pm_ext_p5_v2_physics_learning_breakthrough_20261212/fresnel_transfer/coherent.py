"""Trace-matched coherent PP loss on an existing full-wave working set."""
import numpy as np
from scipy.linalg.blas import dsyrk
from time import perf_counter as clock

SETTINGS=dict(metric="all_legal_pp_gram",trace_weight=1.,support="positive_candidate",
              max_product_error=1.e-9,gram_dtype="float64",block_rows=128,random_sketch=False)


def jacobian(p,inst,norm,tx,rx,indices):
    """Real stack of complex rows. Do not conjugate the receive mode field."""
    source=p._source_rows.ravel()
    receiver=p._receive_rows.ravel()
    assert len(p.keys)==len(receiver)==len(source) and (p.keys[:,4]==0).all()
    X=np.ascontiguousarray(tx[:,:,indices])
    Y=np.ascontiguousarray(rx[:,:,indices])
    n=len(source)
    stack=np.empty((2*n,len(indices)),dtype=np.float64)
    for start in range(0,n,SETTINGS["block_rows"]):
        end=min(n,start+SETTINGS["block_rows"])
        a=source[start:end]
        b=receiver[start:end]
        raw=Y[b,0,:]*X[a,0,:]
        for c in [1,2]:
            raw+=Y[b,c,:]*X[a,c,:]
        raw*=p.rx_scale
        if inst.conjugate_model:np.conjugate(raw,out=raw)
        raw*=inst.gain_pp*inst.fit_weight/norm
        stack[start:end]=raw.real
        stack[n+start:n+end]=raw.imag
    return stack


def relative(x,y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1.e-30))


def gram(z,working,fields,norm):
    """Form the Gram matrix and independently check its action on a deterministic vector."""
    tic=clock()
    ids=np.flatnonzero(z>0.)
    ix=np.searchsorted(working,ids)
    assert np.array_equal(working[ix],ids)
    k=len(ids)
    nkeys=0
    audit_s=assemble_s=product_s=0.
    max_jv=normal_rel=direct_trace=0.
    states=[]
    G=np.zeros((k,k),dtype=np.float64,order="F")
    check=np.zeros(k)
    probe=np.zeros(len(working))
    probe[ix]=np.sin((ids+1.)*np.sqrt(2.))+np.cos((ids+1.)*np.sqrt(3.))
    for f,(eng,tx,rx) in fields.items():
        nkeys+=len(eng.port.keys)
        if not k:continue
        tick=clock()
        a=jacobian(eng.port,eng.inst,norm,tx,rx,ix)
        assemble_s+=clock()-tick
        tick=clock()
        G=dsyrk(1.,a.T,beta=1.,c=G,lower=0,overwrite_c=1)
        product_s+=clock()-tick
        tick=clock()
        tr=float(np.vdot(a,a))
        direct_trace+=tr
        raw=eng.port.jv(tx,rx,probe)
        i=eng.inst
        signal=(raw.conj() if i.conjugate_model else raw)*i.gain_pp*i.fit_weight/norm
        jv=relative(a@probe[ix],np.r_[signal.real,signal.imag])
        max_jv=max(max_jv,jv)
        check+=eng.port.jh(tx,rx,eng.pull(signal,norm)).real[ix]
        states.append(dict(mhz=f,rows=len(signal),trace=tr,relative_jv=jv))
        audit_s+=clock()-tick
        del a
    tick=clock()
    upper=np.triu(G,1)
    G=np.triu(G)+upper.T
    trace=float(np.trace(G))
    normal_rel=relative(G@probe[ix],check)
    trace_rel=abs(trace-direct_trace)/max(1.e-30,direct_trace)
    if not (np.isfinite(G).all() and trace>=0. and
            max(max_jv,normal_rel,trace_rel)<=SETTINGS["max_product_error"]):
        raise ArithmeticError("PP Jacobian product verification failed")
    audit_s+=clock()-tick
    if trace>0.:G/=trace
    return ids,G,dict(size=k,n_keys=nkeys,tones=states,trace=trace,
              basis_trace=float(np.trace(G)),active=trace>0.,jv_error=max_jv,
              normal_error=normal_rel,trace_error=trace_rel,assemble_s=assemble_s,
              syrk_s=product_s,audit_s=audit_s,total_s=clock()-tic)


def evaluate(res,w,ids,G):
    e=res.ravel()[ids].astype(np.float64)
    y=G@e
    wave=float(e@y)
    image=float(np.sum(w*res**2))
    assert np.isfinite(wave) and wave>=-1.e-11
    return dict(image=image,pp=wave,total=image+wave),y
