"""Real synchronization on a product of spheres. Objective max <C,V V.T>.

No graph topology, reference orientation, labels, or discrete oracle are used
by solve_bm. The returned fixed-point Gram certificate bounds the full SDP.
"""
import numpy as np
from numpy.linalg import norm
from time import perf_counter

F = 1 << 27
F2 = F * F


def matrix(C):
    A = np.asarray(C)
    if (np.iscomplexobj(A) or A.ndim != 2 or A.shape[0] != A.shape[1] or
            not len(A) or not np.isfinite(A).all() or not np.array_equal(A, A.T)):
        raise ValueError('Supply a finite real symmetric score matrix')
    return np.asarray(A, dtype=float)


def normalize(C):
    # Power of two, so division is exact for the normal values used here.
    maximum = float(abs(C).sum(1).max())
    scale = float(2.**np.frexp(maximum)[1]) if maximum else 1.
    A = C/scale
    if not np.array_equal(A*scale,C) or abs(A).sum(1).max() > 1.000001:
        raise ValueError('Extreme scale, input outside certificate range')
    return A,scale


def witness(A,L):
    """Smallest integer diagonal meeting our Gram and residual inequality."""
    # Limit the squared row norm, with ample signed-int64 headroom.
    if np.max(norm(L.astype(float),axis=1)) > 4*F: raise ArithmeticError('large rows')
    G = L@L.T
    # |A*F² - A0| <= 1, with a conservative unit covering ties.
    A0 = np.rint(A*F2).astype(np.int64)
    Z = G+A0
    d = Z.diagonal().copy()+1
    np.fill_diagonal(Z,0)
    margin = abs(Z)
    if margin.sum(axis=1,dtype=float).max() > 2.**60: raise ArithmeticError('overflow')
    return d+margin.sum(1)+(len(A)-1)


def verify_upper(C,dual_factor,dual_int,scale):
    """Rebuild integer diagonal-dominance witness, return outward upper."""
    C=matrix(C)
    A,k=normalize(C)
    if k!=scale: raise ValueError('scale mismatch')
    L=np.asarray(dual_factor); d=np.asarray(dual_int)
    if (L.shape!=C.shape or d.shape!=(len(C),) or L.dtype!=np.int64 or d.dtype!=np.int64):
        raise ValueError('certificate shape or dtype')
    if np.any(d<witness(A,L)):
        raise ValueError('infeasible witness')
    return float(np.nextafter(float(sum(map(int,d)))/F2*k,np.inf))


def dual_upper(C,V):
    """Lift the row multipliers, then certify the numerical factor by integers."""
    C=matrix(C);A,k=normalize(C)
    diag=np.sum((A@V)*V,axis=1)
    S=np.diag(diag)-A
    vals,Q=np.linalg.eigh(S)
    # A diagonal shift also applies for nonstationary and rank-full points.
    shift=max(-vals[0],0.)
    H=Q*np.sqrt(np.maximum(0.,vals+shift))
    L=np.rint(F*H).astype(np.int64)
    d=witness(A,L)
    upper=verify_upper(C,L,d,k)
    return dict(dual_factor=L,dual_int=d,scale=k,dual=d.astype(float)/F2*k,
                upper=upper,dual_min=float(vals[0]*k),dual_second=float(vals[min(1,len(vals)-1)]*k))


def project(V,Z):
    return Z-V*np.sum(V*Z,axis=1,keepdims=True)


def unit(V):
    return V/np.maximum(norm(V,axis=1,keepdims=True),1.e-150)


def hessian(C,V,T):
    """Riemannian Hessian of the maximized function on row spheres."""
    return project(V,2*(C@T-T*np.sum((C@V)*V,axis=1,keepdims=True)))


def polish(C,s):
    """Coordinate-ascent rounding. Diagonal entries do not affect a sign flip."""
    s=np.where(s>=0,1.,-1.)
    for _ in range(len(s)*5):
        gain=np.diag(C)-s*(C@s)
        j=int(np.argmax(gain))
        if gain[j]<1.e-13:break
        s[j]*=-1
    return s*s[0]


def round_rows(A,V,rng):
    _,Q=np.linalg.eigh(V.T@V)
    axes=np.column_stack((Q[:,-1],rng.standard_normal((V.shape[1],16))))
    X=np.where(V@axes>=0,1.,-1.)
    X*=X[:1]
    initial=X[:,0]
    candidates=np.unique(X.T,axis=0)
    refined=[polish(A,s) for s in candidates]
    s=max(refined,key=lambda z:z@(A@z))
    return initial,s


def solve_bm(C, rank=4, seed=0, maxiter=220, start='spectral'):
    """Product-sphere PR+ ascent, tangent transport and Armijo retraction.

    Input must be an exactly symmetric float matrix. The first sign is fixed
    positive only after optimization. Noisy or disconnected data can have ties.
    """
    begin=perf_counter()
    C=matrix(C);A,k=normalize(C);n=len(C)
    if rank<2:raise ValueError('Rank must be at least two')
    rng=np.random.default_rng(seed)
    if isinstance(start,str):
        V=rng.standard_normal((n,rank))
        if start=='spectral':
            H=np.diag(abs(A).sum(1))-A
            _,Q=np.linalg.eigh(H)
            V=V*.025
            r=min(rank,n)
            V[:,:r]+=Q[:,:r]*np.sqrt(n)
        elif start!='random':
            raise ValueError('Specify random, spectral or a starting factor')
    else:
        V=np.asarray(start,dtype=float).copy()
        if V.shape!=(n,rank) or np.min(norm(V,axis=1))==0:raise ValueError('initial rows')
    V=unit(V)
    AV=A@V
    value=np.sum(V*AV)
    G=project(V,2*AV); P=G
    stop='cap';step=1.;history=[value];calls=1
    for it in range(maxiter):
        gg=np.sum(G*G)
        if gg<=n*1.e-16:
            stop='grad';break
        slope=np.sum(G*P)
        if slope<=.01*gg or it%32==0:
            P=G;slope=gg
        step=min(step*1.75,32.)
        for _ in range(24):
            W=unit(V+step*P)
            AW=A@W
            trial=np.sum(W*AW);calls+=1
            if trial>=value+1.e-4*step*slope and trial>value:break
            step*=.5
        else:
            stop='line';break
        newG=project(W,2*AW)
        beta=np.clip(np.sum(newG*(newG-project(W,G)))/gg,0.,4.)
        P=newG+beta*project(W,P)
        V,G,value=W,newG,trial
        history.append(value)
    t0=perf_counter()
    base,s=round_rows(A,V,rng)
    t1=perf_counter()
    cert=dual_upper(C,V)
    end=perf_counter()
    return dict(V=V,s=s,value=float(value*k),rounded=float(s@(C@s)),
                principal=base,principal_score=float(base@(C@base)),
                grad=float(norm(G)*k),normalized_grad=float(norm(G)/np.sqrt(n)),
                row_error=float(np.max(abs(np.sum(V*V,axis=1)-1.))),
                steps=len(history)-1,stop=stop,evals=calls,trace=np.array(history)*k,
                fit_s=t0-begin,round_s=t1-t0,cert_s=end-t1,**cert)


def grounded_certificate(C,s):
    """Strict positivity on the quotient via an integer residual at the grounded minor."""
    C=matrix(C);A,k=normalize(C)
    W=A*s[:,None]*s
    H=np.diag(W.sum(1))-W
    ev=np.linalg.eigvalsh(H)
    block=H[1:,1:]
    lam,R=np.linalg.eigh(block)
    L=np.rint(F*(R*np.sqrt(np.maximum(0.,lam-.5*max(0.,lam[0]))))).astype(np.int64)
    margin=verify_grounded(C,s,L)
    return dict(ground_factor=L,ground_margin=margin,strict=int(margin>0),
                min_slack=ev[0]*k,second_slack=ev[1]*k,ground_eig=lam[0]*k)


def verify_grounded(C,s,L):
    """An outward lower bound on the smallest grounded eigenvalue."""
    C=matrix(C);A,k=normalize(C)
    n=len(C)
    if n>512 or L.shape!=(n-1,n-1) or L.dtype!=np.int64:raise ValueError('size')
    s=np.asarray(s)
    if s.shape!=(n,) or not np.all(abs(s)==1):raise ValueError('signs')
    if np.max(norm(L.astype(float),axis=1))>4*F:raise ArithmeticError('large rows')
    U=np.rint(A*(s[:,None]*s)*F2).astype(np.int64)
    H=np.diag(U.sum(1))-U
    Z=H[1:,1:]-(L@L.T)
    d=Z.diagonal().copy();np.fill_diagonal(Z,0)
    if abs(Z).sum(1,dtype=float).max()>2.**60:raise ArithmeticError('overflow')
    # Each of at most n-1 diagonal summands and n-2 off-diagonals errs by <=1.
    margin=min(d-abs(Z).sum(1)-2*n)
    return float(np.nextafter(float(margin)/F2*k,-np.inf))
