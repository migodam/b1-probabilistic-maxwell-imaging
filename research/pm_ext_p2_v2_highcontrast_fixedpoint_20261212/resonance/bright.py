"""Full observation. A noncommuting example, a direction certificate and a direct control."""
from moments import *
from scipy.optimize import minimize
DEST=HERE/'evidence'
DEST.mkdir(exist_ok=True)
def witness(r,h,tau,gamma,ell=.002,d0=1/500):
    a=1+ell**2
    d=d0+h
    k=a*(1+tau*gamma**2)
    s=np.clip((k*r-2*ell*(d+tau*gamma))/(2*(ell**2+tau*gamma**2*a+k)),0.,r)
    val=(d+ell*s)**2+tau*(1+2*gamma*ell*s+a*gamma**2*s*s)-k*s*(r-s)
    # A two-dimensional equality witness with noncommuting endpoint moments.
    u=np.array([[0.,np.sqrt(s*(r-s))],[np.sqrt(s*(r-s)),0.]])
    X=np.diag([s,r-s])+u;Y=X-2*u
    H=np.diag([s,0.])
    I=np.eye(2);alpha=1+1j*ell
    def A(x):return H-1j*d*I-alpha*x
    def L(x):return I-1j*gamma*alpha*x
    Z=A(Y)@A(X).conj().T+tau*L(Y)@L(X).conj().T
    eig=np.linalg.eigvalsh(.5*(Z+Z.conj().T))[0]
    assert abs(val-eig)<1.e-11
    return s,val,eig,norm(X@Y-Y@X)
def paths(r,h=2.):
    return {key:(h if 'Port' in key else H0,r*r/4-2.5 if 'Soft' in key else 0.,1/r)
            for key in ('Bare','Port','Soft','SoftPort')}
def worst():
    rows=[]
    for r in np.linspace(5.,11.,61):
        for method,(h,tau,gamma) in paths(r).items():
            s,v,e,c=witness(r,h,tau,gamma)
            mid=r/2
            a=1+.002j
            d=h+.002
            m=((mid-1j*d-a*r)*(mid+1j*d)+tau*(1-1j*gamma*a*r)).real
            assert (v>0)==(m>0)==(method=='SoftPort')
            rows.append(dict(r=r,method=method,h=h,tau=tau,gamma=gamma,s=s,
                    minimum=v,two_mode=e,commutator=c,scalar=m))
    save_csv(DEST/'bright_bound.csv',rows)
def numerical():
    n=8;I=np.eye(n)
    rng=np.random.default_rng(2026121208)
    O=np.linalg.qr(rng.normal(size=(n,n)))[0]
    a=1+.002j
    results=[];trace=[]
    for r in [5.,8.,11.]:
        target=r*rng.uniform(.98,1.,n)
        H=np.diag(np.linspace(-.1,.1,n)+r/2)
        mat=lambda x:O.T@(x[:,None]*O)
        def A(x,h):return H-1j*(.002+h)*I-a*mat(x)
        def S(x):return S0*I+GAIN*solve(A(x,H0),I)
        w=(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))/np.sqrt(2)
        for sd in (0.,NOISE):
            data=S(target)+sd*w
            T=sym((data-S0*I)/GAIN)
            def summary(method,idx,x,loss):
                return dict(r=r,noise=sd,method=method,index=idx,loss=loss,
                     material=norm(x-target)/norm(target),train=norm(S(x)-data)/norm(data-S(np.zeros(n))))
            direct=((H-1j*(.002+H0)*I-solve(T,I))/a).real
            direct=np.clip(np.diag(O@direct@O.T),0.,r)
            s=summary('Direct',0,direct,0.)
            results.append(dict(**s,nfev=1,stop='inverse',end_material=s['material']))
            for method,(h,tau,gamma) in paths(r).items():
                U=solve(I-1j*(h-H0)*T,T)
                steps=[]
                def loss(x):
                    A0=A(x,h)
                    L=I-1j*gamma*a*mat(x)
                    B=A0@A0.conj().T+tau*L@L.conj().T
                    E=I-A0@U
                    Y=solve(B,E)
                    f=np.vdot(E,Y).real
                    G=(2*a*((U+(A0.conj().T+1j*tau*gamma*L.conj().T)@Y)@Y.conj().T)).real
                    g=np.diag(O@G@O.T)
                    return f,g
                def evaluate(x):
                    f,g=loss(x)
                    q=summary(method,len(steps),x,f)
                    q.update(slope=-g@(target-x),boxgrad=norm(x-np.clip(x-g,0.,r)))
                    steps.append(q)
                    return f,g
                test=r*(np.linspace(.1,.9,n))
                dx=np.cos(np.arange(n));eps=1.e-6
                g=loss(test)[1]@dx
                t=(loss(test+eps*dx)[0]-loss(test-eps*dx)[0])/(2*eps)
                err=abs(g-t)/max(abs(t),1.)
                assert err<1.e-5
                ans=minimize(evaluate,np.zeros(n),jac=True,method='L-BFGS-B',bounds=[(0.,r)]*n,
                       options=dict(gtol=1.e-13,ftol=1.e-15,maxiter=250,maxls=35))
                trace.extend(steps)
                selected=min(steps,key=lambda rec:rec['train'])
                results.append(dict(**selected,nfev=ans.nfev,stop=str(ans.message),
                    end_material=norm(ans.x-target)/norm(target),grad_error=err,
                    initial_slope=steps[0]['slope'],first_boxgrad=steps[0]['boxgrad']))
    save_csv(DEST/'bright_numeric.csv',results)
    save_csv(DEST/'bright_trace.csv',trace)
    for r in results:
        print('r %.0f noise %.2g %-9s rel %.4g calls %d'%(r['r'],r['noise'],r['method'],r['material'],r['nfev']))
if __name__=='__main__':
    worst()
    numerical()

