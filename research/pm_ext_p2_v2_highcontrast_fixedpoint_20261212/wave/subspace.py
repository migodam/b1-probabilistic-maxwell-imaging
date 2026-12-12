"""A posteriori exact graph identity for full-column block least residuals."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from numpy.linalg import norm,solve
from phase import store
def run():
    rng=np.random.default_rng(14387)
    def cn(n,m):return rng.normal(size=(n,m))+1j*rng.normal(size=(n,m))
    rows=[]
    for case in range(6):
        n,p=80,4
        F=cn(n,p)*.03;L=cn(p,n)*.14
        A=np.eye(n)+cn(n,n)*.036
        M=np.diag(1.+.2*rng.random(n))
        Av=A+F@L
        def basis(S,Q):
            V=F if Q is None else np.column_stack((Q,S@M@Q[:,-p:]))
            return np.linalg.qr(V,mode='reduced')[0]
        Q=Qv=None
        for k in range(1,16):
            Q=basis(A,Q);Qv=basis(Av,Qv)
            gap=norm(Q@Q.conj().T-Qv@Qv.conj().T,2)
            V=M@Q;D=A@V;H=L@V
            Y=np.linalg.lstsq(D,F,rcond=None)[0]
            Yv=np.linalg.lstsq(Av@V,F,rcond=None)[0]
            T=np.eye(p)-H@Yv
            rec=solve(T.T,Yv.T).T
            E0=F-D@Y
            E=F-D@rec
            W=solve((np.eye(len(Y))+H.conj().T@Y.conj().T)@(D.conj().T@D),H.conj().T)
            pred=W@(E0.conj().T@E0)
            err=norm((rec-Y)-pred)/norm(Y)
            identity=norm(E.conj().T@E-E0.conj().T@E0-(D@pred).conj().T@(D@pred))/norm(F)**2
            assert gap<1e-10 and err<1e-11 and identity<1e-11
            rows.append(dict(case=case,k=k,space_gap=gap,relative_identity=err,pythagoras=identity,
                open=norm(E0)/norm(F),restored=norm(E)/norm(F),diff=norm(rec-Y),estimate=norm(pred)))
    store('subspace.csv',rows)
if __name__=='__main__':run()
