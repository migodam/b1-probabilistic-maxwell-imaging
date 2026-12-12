"""Sensitivity to the guaranteed angular margin in the eight-mode mechanism test."""
from bright import *
def trial(seed):
    n=8;I=np.eye(n)
    rng=np.random.default_rng(seed)
    O=np.linalg.qr(rng.normal(size=(n,n)))[0]
    a=1+.002j
    rows=[]
    for r in (5.,8.,11.):
        target=r*rng.uniform(.98,1.,n)
        H=np.diag(np.linspace(-.1,.1,n)+r/2)
        def mat(x):return O.T@(x[:,None]*O)
        def A(x,h):return H-1j*(.002+h)*I-a*mat(x)
        def S(x):return S0*I+GAIN*solve(A(x,H0),I)
        data=S(target)+NOISE*(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))/np.sqrt(2)
        T=sym((data-S0*I)/GAIN)
        base=norm(data-S(np.zeros(n)))
        def record(key,candidates):
            t,x=min(candidates,key=lambda p:p[0])
            rel=norm(x-target)/norm(target)
            rows.append(dict(seed=seed,pilot=int(seed==2026121208),r=r,method=key,
                       train=t,material=rel,failure=int(rel>=.20),nfev=len(candidates)))
        D=((H-1j*(.002+H0)*I-solve(T,I))/a).real
        direct=np.clip(np.diag(O@D@O.T),0.,r)
        record('Direct',[(norm(S(direct)-data)/base,direct)])
        for method,h,tau,gamma in [('SoftPort',2.,r*r/4-2.5,1/r),('WidePort',2.,r*r,1/r),
                  ('Wide',H0,r*r,1/r),('Linear',H0,np.inf,0.)]:
            U=solve(I-1j*(h-H0)*T,T)
            steps=[]
            def calc(x):
                A0=A(x,h)
                E=I-A0@U
                if np.isfinite(tau):
                    L=I-1j*gamma*a*mat(x)
                    B=A0@A0.conj().T+tau*L@L.conj().T
                    Y=solve(B,E)
                    W=U+(A0.conj().T+1j*tau*gamma*L.conj().T)@Y
                else:
                    Y=E;W=U
                f=np.vdot(E,Y).real
                g=np.diag(O@(2*a*(W@Y.conj().T)).real@O.T)
                steps.append((norm(S(x)-data)/base,x.copy()))
                return f,g
            minimize(calc,np.zeros(n),jac=True,method='L-BFGS-B',bounds=[(0.,r)]*n,
                options=dict(gtol=1.e-13,ftol=1.e-15,maxiter=250,maxls=35))
            record(method,steps)
    return rows
def run():
    result=[]
    for s in [2026121208]+list(range(2026121300,2026121332)):result+=trial(s)
    save_csv(ROOT/'post/noise.csv',result)
    for r in (5.,8.,11.):
        for key in ('Direct','SoftPort','Wide','WidePort','Linear'):
            x=[v['material'] for v in result if v['r']==r and v['method']==key]
            print(r,key,'pilot %.6g, med %.5g max %.5g'%(x[0],np.median(x[1:]),max(x[1:])),sum(t>=.2 for t in x[1:]))
if __name__=='__main__':run()

