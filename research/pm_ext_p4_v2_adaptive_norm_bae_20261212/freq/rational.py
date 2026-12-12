"""P8 positive-real vector fitting on a supplied corrected profile metric."""
from settings import np,now
from inverse import real
from branch_history import F
import a_vf as vf
import warnings

def fit_model(fit,init):
    n=fit.n
    _,_,J,_=fit.forward(init)
    R=np.linalg.qr(J,mode='r')
    y=fit.unpack(init)[:,*fit.upper]
    s=1j*(F/1e9)
    def assess(c,poles):
        u=vf.basis(s,poles)@c
        v=real(u)
        return float(fit.forward(v,jac=False).sum()),v
    N=len(s)*fit.d*2
    best=np.inf
    winner=-1
    x=None
    costs=[]
    selected_sse=np.inf
    extended=False
    for order in range(17):
        if order==9:
            if winner>=0 and selected_sse<=2*N:break
            extended=True
        t=now()
        row=dict(order=order,failed='',score=None)
        try:
            with warnings.catch_warnings(record=True) as warn:
                warnings.simplefilter('always')
                poles,iterations,reflected=vf.relocate(s,y,order)
                poles,c,T,status=vf.refine(s,y,R,poles)
                if not np.all(poles.real<0):raise ArithmeticError('unstable pole')
                final,diagnostics=vf.repair(poles,c,n,T)
                if not diagnostics['certified']:raise ArithmeticError('positive-real audit failed')
                val,v=assess(final,poles)
                if not np.isfinite(val):raise ArithmeticError('nonfinite residual')
                k=c.size+order
                score=val+2*k+2*k*(k+1)/(N-k-1)
                row.update(sse=val,score=score,warnings=len(warn),steps=int(status['nfev']),
                           stop=int(status['stop']),repair_cuts=int(diagnostics['cuts']),
                           relocate=int(iterations),reflected=int(reflected))
                if score<best:
                    winner=order
                    selected_sse=val
                    best=score
                    x=v
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as err:
            row['failed']=type(err).__name__+': '+str(err)[:120]
        row['seconds']=(now()-t).tolist()
        costs.append(row)
    audit=(winner>=0 and selected_sse<=2*N)
    return x,dict(order=winner,extended=extended,passed=audit,sse=float(selected_sse) if winner>=0 else None,
                  nreal=N,history=costs)
