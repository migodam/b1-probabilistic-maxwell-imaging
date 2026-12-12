"""Complex resonator fit. Preserve the published VNA phasors in this standalone sweep."""
from base import *
from intrinsic import trust
from scipy.special import expit
from scipy.optimize import least_squares
raw=O/'edge/raw'
def read_vna(file):
    x=np.loadtxt(raw/(file+'.txt'),comments='%')
    return x[:,0],x[:,1]+1j*x[:,2]
def signal(f,p,z):
    # Offset [MHz], ln Q_L, logit(coupling diameter / 2), slope [rad/MHz].
    f0=3.653+.001*z[0]
    return p*np.exp(1j*z[3]*(f-3.653)*1000)*(1-2*expit(z[2])/(1+1j*np.exp(z[1])*(f/f0-f0/f)))
def cy(p):
    w=(1-p)/(1+p)
    return np.array([np.sqrt(w.real),w.imag])
def reverse(v):
    w=v[0]**2+1j*v[1]
    return (1-w)/(1+w)
def fit1(f,y,arm,cap):
    t=times();p=.82*np.exp(1j*np.angle(y[[0,-1]].mean()))
    z=np.array([0.,np.log(350),-1.6,0.])
    def resid(p,z):
        v=signal(f,p,z)-y
        return np.r_[v.real,v.imag]
    def step(h):
        u=h[0]+1j*h[1]
        if arm=='cayley':q=reverse(cy(p)+h[:2])
        elif arm=='free':q=p+u
        elif arm=='both':
            q=p+(1-abs(p)**2)*u
            q/=max(1.,abs(q)/(1-1e-6))
        else:
            u=u*np.tanh(abs(u))/max(abs(u),1.e-16)
            q=(p+u)/(1+p.conjugate()*u)
        return q,z+h[2:]
    r=resid(p,z);loss=r@r;stop='cap';count=1;accepted=0;mu=.001;delta=.8
    while count<cap:
        J=np.column_stack([(resid(*step(u))-resid(*step(-u)))/2e-6 for u in 1e-6*np.eye(6)])
        G=J.T@J;g=J.T@r;d=np.sqrt(np.maximum(np.diag(G),1.e-14))
        if arm in ('lm','rtr','both'): d[:2]=1.
        if norm(g/d)<1e-10:
            stop='gradient';break
        if arm=='rtr':
            h,b=trust(G/d[:,None]/d,g/d,delta)
            h/=d
        else:
            h=np.linalg.solve(G+mu*np.diag(d*d),-g)
        q,x=step(h)
        trial=resid(q,x)
        if arm=='both':
            u=(q-p)/(1-abs(p)**2);h[:2]=[u.real,u.imag]
        est=-h@(2*g+G@h);cost=trial@trial
        count+=1
        rho=(loss-cost)/est if est>0 else -np.inf
        if arm=='rtr':
            if rho<.25:delta*=.25
            elif rho>.75 and b:delta=min(6.,delta*2)
        if rho>1e-4:
            p,z,r=q,x,trial;accepted+=1;loss,old=cost,loss
            mu=max(1e-12,mu*max(1/3,1-(2*min(1,rho)-1)**3))
            if old-loss<=1e-12:
                stop='relative';break
        else:mu*=4
    wall,cpu=elapsed(t)
    return p,z,dict(n=count,accepted=accepted,stop=stop,wall=wall,cpu=cpu)
def run():
    f,y=read_vna('Table6c27')
    # Original and fixed reference rotations. All odd frequency indices are held out.
    bank={};rows=[]
    for phase in [0,90,180,270]:
        a=np.exp(1j*np.deg2rad(phase))
        for arm in ['free','cayley','lm','rtr','both']:
            for cap in [12,80]:
                p,z,h=fit1(f[::2],a*y[::2],arm,cap)
                v=signal(f,p,z)/a
                bank[f'{arm}_{cap}_{phase}']=v
                rows.append(dict(arm=arm,cap=cap,deg=phase,f0_GHz=3.653+.001*z[0],q=np.exp(z[1]),
                    coupling=2*expit(z[2]),slope=z[3],mod_p=abs(p),max_fit=abs(v).max(),
                    train=rel(v[::2],y[::2]),held=rel(v[1::2],y[1::2]),**h))
    save(O/'edge/npl.npz',f=f,s11=y,**bank)
    write(E/'npl.csv',rows)
    # Independent S21 Q measurement only. Gain cannot be called a port reflection.
    ff,w=read_vna('Figure6b')
    def model(x):
        f0=3.98785+x[0]*.001
        return x[2]+1j*x[3]+(x[4]+1j*x[5])/(1+1j*np.exp(x[1])*(ff/f0-f0/ff))
    def fun(x):
        v=(model(x)-w)[::2]
        return np.r_[v.real,v.imag]
    x=least_squares(fun,[0.,np.log(5000),0.,0.,.006,0.],gtol=1e-13).x
    write(E/'npl_s21.csv',[dict(f0=3.98785+x[0]*.001,q_loaded=np.exp(x[1]),held=rel(model(x)[1::2],w[1::2]))])
    print([(r['arm'],round(r['q'],2),round(r['held'],6),r['n']) for r in rows if r['deg']==0 and r['cap']==80])
if __name__=='__main__':run()
