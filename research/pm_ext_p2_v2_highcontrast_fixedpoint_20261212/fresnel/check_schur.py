"""Independent dense tiny verification. No measurement readers, NumPy only."""
from pathlib import Path
import json
import numpy as np

def exercise(seed=20261212):
    rng=np.random.default_rng(seed)
    def z(shape):return rng.standard_normal(shape)+1j*rng.standard_normal(shape)
    def err(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-15))
    n,m,k=18,7,4
    M=np.eye(m)[[0,2,3,6]]
    H=M@z((m,n))
    e0=z((n,))
    G=.024*z((n,n))
    G=G+G.T
    X=np.diag(rng.random(n)*1.4)
    A=np.eye(n)-X@G
    J=np.linalg.solve(A,X@e0)
    E=e0+G@J
    R=H@np.linalg.inv(A)
    D=R*np.broadcast_to(E,(k,n))
    scale=(1.35-.74j)
    gain=(.82+1.03j)
    yraw=z((k,))
    y=(yraw/gain).conj()/scale
    e=H@J-y
    delta=.1*rng.standard_normal(n)
    eps=1e-6
    def signal(x):
        return gain*(scale*H@np.linalg.solve(np.eye(n)-x@G,x@e0)).conj()
    numerical=(signal(X+eps*np.diag(delta))-signal(X-eps*np.diag(delta)))/(2*eps)
    result={'D_gain':err(gain*(scale*D@delta).conj(),numerical),
            'deconjugation':err(gain*(scale*e).conj(),signal(X)-yraw)}
    # Derivatives are taken at fixed virtual load, including the material chart q(X).
    gamma=.9;beta=.6;lam=2.3
    u=z((n,))
    for name,factor in [('Cayley',1-1j*gamma*X.diagonal()),('CIE',1+beta*X.diagonal())]:
        Abar=np.diag(1/factor)
        result[name]={}
        ref=None
        for tag,d in [('zero',0),('loaded',.03)]:
            K=1j*d*X@H.T
            B=np.eye(k)+R@K
            Estar=E-1j*d*(H.T@e)/factor
            Dstar=R*Estar[None,:]
            p=e+Dstar@delta
            # Explicit physical current variation Delta_J. No multiplication by A^{-1} here.
            # Differentiate the complete state defect, including the denominator.
            def chart(x,j):
                poly=1+(-1j*gamma if name=='Cayley' else beta)*x.diagonal()
                return (j-x@(e0+G@j-1j*d*H.T@(H@j-y)))/poly
            fd=(chart(X+eps*np.diag(delta),J+eps*u)-chart(X-eps*np.diag(delta),J-eps*u))/(2*eps)
            derivative=err(fd,Abar@((A+K@H)@u-Estar*delta))
            assert derivative<1e-7
            U=np.vstack([H,np.sqrt(lam)*Abar@(A+K@H)])
            q=np.r_[e,np.sqrt(lam)*Abar@(K@e-Estar*delta)]
            dj=np.linalg.lstsq(U,-q,rcond=None)[0]
            value=float(np.linalg.norm(U@dj+q)**2)
            C=B@B.conj().T+(R*abs(factor)**2)@R.conj().T/lam
            v=np.linalg.solve(C,p)
            r=B.conj().T@v
            F=-(R.conj().T@v)*abs(factor)**2/lam
            recovered=np.linalg.solve(A,Estar*delta+F-K@r)
            Ev=e0+1j*d*H.T@y+(G-1j*d*H.T@H)@u
            defect=u-X@Ev
            state=A@u-X@e0+K@(H@u-y)
            if name=='Cayley':
                S=(1+1j*gamma*X.diagonal())/factor
                transformed=((Ev+1j*gamma*u)-S*(Ev-1j*gamma*u))/(2j*gamma)
            else:
                transformed=u-(X.diagonal()/factor)*(Ev+beta*u)
            out={'objective':err(p.conj()@v,value),'state':err(state,defect),
                 'transformed':err(transformed,defect/factor),'current':err(recovered,dj),
                 'residual':err(r,e+H@dj)}
            if ref is None:ref=Dstar.conj().T@v
            else:result[name]['port_effect']=err(Dstar.conj().T@v,ref)
            assert max(out.values())<1e-11
            out['derivative']=derivative
            result[name][tag]=out
    assert max(result[k] for k in ('D_gain','deconjugation'))<1e-7
    return result
if __name__=='__main__':
    p=Path(__file__).resolve().parent/'evidence'
    p.mkdir(exist_ok=True)
    data=json.dumps(exercise(),indent=1)
    (p/'schur.json').write_text(data)
    print(data)

