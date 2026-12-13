"""Continuous-connection reciprocal 5+1 and 6+1 calibration.

This is an importable in-memory solver. It never opens an archive and does not
need any held-wave measurements. The three underscored files are local copies
of P3-v2 functions with the array-size restriction removed and signs exposed.
"""
from time import perf_counter,process_time
import itertools
import numpy as np
from numpy.linalg import inv,solve,cond,norm
if __package__:
    from ._tmtt_native import reciprocal_frame_multi_diag,joint_diag_eigenvectors
    from ._tmtt_intrinsic import gn,J,sym,Chart,lft
    from ._tmtt_bm import solve_bm,grounded_certificate,dual_upper
else:
    from _tmtt_native import reciprocal_frame_multi_diag,joint_diag_eigenvectors
    from _tmtt_intrinsic import gn,J,sym,Chart,lft
    from _tmtt_bm import solve_bm,grounded_certificate,dual_upper


def exact_ring2(C):
    """Dynamic program on a cyclic graph with edges of length 1 or 2."""
    n=len(C);i,j=np.nonzero(C)
    if n<5 or np.any(np.minimum(abs(i-j),n-abs(i-j))>2):
        raise ValueError('requires n>=5 and edges at most two cyclic steps apart')
    # Anchor 0 = +1. Keep a deterministic representative in ties.
    best=(-np.inf,None)
    for s1 in (1,-1):
        states={(1,s1):(C[0,1]*s1,(1,s1))}
        for k in range(2,n):
            new={}
            for (a,b),(v,path) in states.items():
                for x in (1,-1):
                    score=v+x*(a*C[k-2,k]+b*C[k-1,k])
                    if (b,x) not in new or score>new[b,x][0]:
                        new[b,x]=(score,path+(x,))
            states=new
        for (a,b),(v,path) in states.items():
            v+=b*C[0,n-1]+a*C[0,n-2]+s1*b*C[1,n-1]
            if v>best[0]:best=v,path
    return np.array(best[1],float)


def recover_columns(y,w):
    n=len(y[0]);eye=np.eye(n);b=sym(w[1:]-w[0])
    g1,g2=np.trace(y[1:3],axis1=-1,axis2=-2)/n
    i1,i2=inv(b[:2])
    p=sym((i1-i2)/(1/g1-1/g2));t=sym(i1-p/g1)
    B=[p@d@inv(eye-t@d) for d in b[2:-1]]
    V=joint_diag_eigenvectors(B,list(y[3:-1]),n_refine=3)
    G=inv(V);L=V*np.sqrt(-np.diag(G@p@G.T))
    obs=sym(-L.T@b[-1]@inv(eye-t@b[-1])@L)
    C=(obs*y[-1].conj()).real
    C[abs(y[-1])<1e-10]=0.;np.fill_diagonal(C,0)
    return sym(C),L,t,obs


def seed_chart(L,t,s,w0):
    F=L*s
    k=-solve(t,F);q=sym(k.T@F)
    return Chart(sym(w0-k@solve(q,k.T)),k,q)


def predict(M,w,y,target,loads):
    g=inv(M)
    before=lft(g,w[0]);after=lft(g,target)
    u=sym(after)-sym(before)
    h=lft(M,sym(after)+loads)
    return u,h,after-before,lft(M,after+loads)


def fit(loads,waves,target,*,heldloads=None,method='bm',seed=7209,outer=3,inner=15):
    """Estimate a fixed-multiplier shunt chart and predict additional target loads.

    loads,waves : complex arrays [5 or 6,n,n], OFF, gI, 2gI, label(s), bridge.
    target : complex array [n,n], target OFF, measured scattering.
    heldloads : optional [k,n,n] or [n,n] additional shunts, NOT measured waves.
    All shunts and returned admittances are dimensionless, 50 ohm * Y in siemens.
    methods : bm (rank 2 and 4 + reciprocal GN), dp (cyclic bandwidth <=2 + GN),
              native (original algebraic multi-label solver, raw and sym readout).
    Returns dict M, delta_y, held_waves, signs, target_y, off_y, raw_delta_y,
    raw_held_waves, diagnostics, trace, and a dict of sign certificates.
    """
    t0=perf_counter();cpu=process_time()
    y,w,tgt=[np.asarray(a,dtype=np.complex128) for a in (loads,waves,target)]
    if y.ndim!=3 or len(y) not in (5,6) or y.shape!=w.shape or y.shape[1:]!=tgt.shape:
        raise ValueError('Need 5 or 6 square standard-load and wave matrices and one target')
    n=y.shape[-1]
    if n<2 or tgt.shape!=(n,n):raise ValueError('Need n>=2 and square ports')
    h=np.empty((0,n,n),complex) if heldloads is None else np.asarray(heldloads,complex)
    if h.ndim==2:h=h[None]
    if h.ndim!=3 or h.shape[1:]!=(n,n) or not all(np.isfinite(a).all() for a in (y,w,tgt,h)):
        raise ValueError('Nonfinite or incompatible RF inputs')
    if not np.allclose(y,y.transpose(0,2,1),atol=1e-10,rtol=1e-10):
        raise ValueError('Expected reciprocal shunts')
    if norm(y[0])>1.e-10 or not np.allclose(y[1],np.eye(n)*y[1,0,0]) or not np.allclose(y[2],2*y[1]):
        raise ValueError('First standards must be OFF, gI, 2gI')
    label=np.diagonal(y[3:-1],axis1=1,axis2=2)
    if norm(y[3:-1]-np.stack(list(map(np.diag,label))))>1e-10:
        raise ValueError('Label shunts must be diagonal')
    if len(np.unique(label.T,axis=0))!=n:raise ValueError('Port labels must identify distinct ports')
    proof={};trace=np.empty(0)
    info=dict(method=method,n=n,background_states=len(y))
    if method=='native':
        M,aux=reciprocal_frame_multi_diag(y[:3],y[3:-1],y[-1],w[:3],w[3:-1],w[-1])
        s=aux['signs']
        info.update(stop='algebraic',gn_steps=0,lsmr_iters=0,strict=-1)
    elif method in ('bm','dp'):
        C,L,tm,_=recover_columns(y,w)
        start=perf_counter()
        weight=np.sum(abs(C));upper_set=[]
        if method=='bm':
            two=solve_bm(C,rank=2,seed=seed,start='random')
            four=solve_bm(C,rank=4,seed=seed+1,start='spectral')
            select=two if two['rounded']>four['rounded']+1.e-12*weight else four
            s=select['s']
            info['chosen_rank']=select['V'].shape[1]
            for name,k in (('r2',two),('r4',four)):
                info.update({name+'_'+p:k[p] for p in ('steps','stop','rounded','value','normalized_grad')})
                proof[name+'_V']=k['V'];proof[name+'_trace']=k['trace']
                upper_set.append(k)
        elif n<5:
            cand=np.asarray([(1.,)+z for z in itertools.product((-1.,1.),repeat=n-1)])
            s=cand[np.argmax(np.sum((cand@C)*cand,axis=1))]
        else:s=exact_ring2(C)
        cert=grounded_certificate(C,s)
        upper_set.append(dual_upper(C,s[:,None]))
        best=min(upper_set,key=lambda z:z['upper'])
        score=float(s@(C@s))
        proof.update(C=C,L=L,ground_factor=cert['ground_factor'],
                     dual_factor=best['dual_factor'],dual_int=best['dual_int'])
        info.update(sign_s=perf_counter()-start,strict=cert['strict'],ground_margin=cert['ground_margin'],
                    dual_second=cert['second_slack'],score=score,upper=best['upper'],scale=best['scale'],
                    bound_gap=(best['upper']-score)/max(weight,1e-250))
        start=perf_counter()
        initial=seed_chart(L,tm,s,w[0])
        M,diag,trace=gn(y,w,initial,mode='sp',outer_limit=outer,inner_limit=inner)
        info.update(gn_s=perf_counter()-start,**diag)
    else:raise ValueError('method must be bm, native, or dp')
    g=inv(M);off=lft(g,w[0]);target_y=lft(g,tgt)
    delta=sym(target_y)-sym(off);pred=lft(M,sym(target_y)+h);rawpred=lft(M,target_y+h)
    info.update(solve_s=perf_counter()-t0)
    j=J(n);train=lft(M,y)
    info.update(frame_cond=float(cond(M)),defect=float(norm(M.T@j@M+2*j)/(2*norm(j))),
                inverse_cond=float(max(cond(M[:n,:n]-q@M[n:,:n]) for q in (w[0],tgt))),
                train_pct=float(100*norm(train-w)/max(norm(w),1.e-250)),
                max_standard_cond=float(np.max(cond(M[n:,:n]@y+M[n:,n:]))))
    answer=dict(M=M,delta_y=delta,held_waves=pred,signs=s,raw_delta_y=target_y-off,
                raw_held_waves=rawpred,off_y=sym(off),target_y=sym(target_y),trace=trace)
    if not all(np.isfinite(a).all() for a in answer.values()):raise ArithmeticError('Nonfinite prediction')
    info.update(elapsed_s=perf_counter()-t0,cpu_s=process_time()-cpu)
    return dict(**answer,diagnostics=info,proof=proof)
