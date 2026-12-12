"""Independent check of the eliminated rank-one correction after complex wave elimination."""
from pathlib import Path
import numpy as np,json
from numpy.linalg import norm,solve,cholesky,inv
def verify():
    rng=np.random.default_rng(11071351)
    def z(*shape):return rng.normal(size=shape)+1j*rng.normal(size=shape)
    def rel(a,b):return float(norm(a-b)/norm(b))
    def real(x):return np.vstack((x.real,x.imag))
    k,n,m,p=18,7,3,8
    M=z(k,m*m)
    b=z(k,1)
    J=z(k,n)
    K=z(m,m)
    Q=K.conj().T@K+1e-4*np.eye(m)
    R=np.kron(Q,np.eye(m))
    delta=z(k,1)
    outcomes=[]
    for tag,tau,floor in [('raw',0.,.1),('no_cap',1.5,8.),('cap',4.,.01)]:
        L=cholesky(np.eye(k)+tau*M@inv(R)@M.conj().T)
        G=real(solve(L,J))
        r=real(solve(L,b))
        u=real(solve(L,delta))
        power=norm(u)
        d=u/power
        lam=min(15.,(power/floor)**2)
        scale=lam/power**2
        P=np.eye(2*k)-(1.-1./np.sqrt(1.+lam))*d@d.T
        X=solve(G.T@P@P@G,-G.T@P@P@r)
        W=real(np.column_stack([J,delta*np.sqrt(scale),M,1j*M] if tau else [J,delta*np.sqrt(scale)]))
        H=W.T@W
        H[n,n]+=1.
        if tau:H[n+1:,n+1:]+=np.block([[R.real,-R.imag],[R.imag,R.real]])/tau
        fitted=solve(H,-W.T@real(b))
        residual=real(b)+W@fitted
        objective=norm(residual)**2+float(fitted[n,0]**2)
        if tau:
            z0=fitted[n+1:n+1+m*m]+1j*fitted[n+1+m*m:]
            objective+=float((z0.conj().T@R@z0)[0,0].real/tau)
        outcomes.append(dict(test=tag,tau=tau,lam=lam,step=rel(X,fitted[:n]),
           cost=abs(norm(P@(r+G@X))**2/objective-1),
           eigen_min=float(np.linalg.eigvalsh(P.T@P)[0])))
    return outcomes
if __name__=='__main__':
    a=verify()
    assert max(max(x['step'],x['cost']) for x in a)<1e-10
    out=json.dumps(a,indent=2)+'\n'
    print(out)
    Path(__file__).with_suffix('.json').write_text(out)
