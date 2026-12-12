"""Independent finite-dimensional differentiation and elimination checks."""
import numpy as np
from numpy.linalg import inv, norm, solve
import json
from pathlib import Path

rng=np.random.default_rng(8831)
def z(*dims):
    return rng.standard_normal(dims)+1j*rng.standard_normal(dims)
def rel(a,b):
    return float(norm(a-b)/norm(b))
def verify():
    n,p=31,4
    f=z(n,n)
    G=(f+f.T)/45+1.1j*np.eye(n)
    X=np.diag(rng.random(n)*(1+.025j)*8)
    L=np.eye(n)-1j*X
    B=.08*z(n,p)
    H=-1j*B.T
    U=.48*np.eye(p)
    Gv=G-B@U@H
    V=H.conj().T@inv(H@H.conj().T)
    J0=solve(np.eye(n)-X@G,X@B)
    Jv=solve(np.eye(n)-X@Gv,X@B)
    D,Dv=H@J0,H@Jv
    recover=lambda u:u@inv(np.eye(p)-U@u)
    q=z(p,p)
    q=(q+q.T)/2
    analytic=(np.eye(p)+D@U)@q@(np.eye(p)+U@D)
    eps=1e-5
    diff=(recover(Dv+eps*q)-recover(Dv-eps*q))/(2*eps)
    I=np.eye(n)
    K=Gv+1j*I
    T=solve(L,I+1j*X)@(Gv-1j*I)@inv(K)
    w=(I-T)@K@V
    A=solve(L,(I-X@Gv)@V)
    Q=A.conj().T@A/(norm(V)**2/p)+1e-4*np.eye(p)
    R=np.kron(Q,np.eye(p))
    M=z(12,p*p)
    b=z(12)
    v=z(12,6)
    tau=12.
    W=inv(np.eye(12)+tau*M@inv(R)@M.conj().T)
    W2=inv(np.eye(12)+tau*(inv(Q).T[None]@M.reshape(-1,p,p)).reshape(12,p*p)@M.conj().T)
    x=solve((v.conj().T@W@v).real,-(v.conj().T@W@b).real)
    A=np.column_stack((v,M,1j*M))
    normal=(A.conj().T@A).real
    normal[6:,6:]+=np.block([[R.real,-R.imag],[R.imag,R.real]])/tau
    x0=solve(normal,-(A.conj().T@b).real)[:6]
    return {'HV':rel(H@V,np.eye(p)),'D_recovery':rel(recover(Dv),D),
        'dD_central':rel(diff,analytic),'Cayley_state':rel(w,2j*solve(L,(I-X@Gv)@V)),
        'kron_covariance':rel(W,W2),'real_augmented_GN':rel(x,x0)}
if __name__=='__main__':
    result=verify()
    assert max(result.values())<1e-7
    print(json.dumps(result,indent=2))
