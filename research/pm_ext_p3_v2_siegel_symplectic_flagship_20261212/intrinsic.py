"""Exact diagonal termination. Symmetric-orthonormal frames and GN trust regions."""
from base import *
import warnings
import stages as v8
from scipy import linalg
from network import load_transfer

def waves(s,a,g,jac=False):
    T=load_transfer(s,a,g)
    w=s[a]@T
    if not jac:return w
    i,j=np.triu_indices(len(s));u,v=np.triu_indices(len(a))
    V=T[:,i,:];W=T[:,j,:]
    J=V[:,:,u]*W[:,:,v]+V[:,:,v]*W[:,:,u]*(i!=j)[None,:,None]
    return w,J.transpose(0,2,1).reshape(-1,len(i))

def frame(s):
    r,U=np.linalg.eigh(np.eye(len(s))-s@s.conj().T)
    if r.min()<=0:raise ArithmeticError('not an interior point')
    return (U*np.sqrt(r))@U.conj().T

def basis(F):
    i,j=np.triu_indices(len(F))
    return (F[i[:,None],i]*F[j[:,None],j]+F[i[:,None],j]*F[j[:,None],i])*np.where(i==j,.5,2**-.5)

def matrix(x,n):
    u,v=np.triu_indices(n)
    z=np.empty((n,n),complex)
    z[u,v]=z[v,u]=x*np.where(u==v,1.,2**-.5)
    return z

def move(s,F,U):
    a,d,v=np.linalg.svd(U,full_matrices=False)
    z=(a*np.tanh(d))@v
    return sym(s+F@z@np.linalg.solve(np.eye(len(s))+s.conj().T@z,F.T))

def trust(H,g,delta):
    """Solve the convex GN trust problem, including the singular interior case."""
    w,U=linalg.eigh(H,driver='evd',check_finite=False)
    w=w.clip(0.)
    a=U.conj().T@g
    p=-a/np.maximum(w,max(w[-1]*1.e-15,1.e-300))
    if norm(p)<=delta:return U@p,False
    lo,hi=0.,norm(a)/delta
    for _ in range(55):
        mu=(lo+hi)*.5
        if norm(a/(w+mu))>delta:lo=mu
        else:hi=mu
    return -U@(a/(w+hi)), True

def fit(s0,a,g,y,sigma,method='rtr',cap=80,reg=1/.06**2,initial=None):
    start=times()
    n=len(s0); s=sym(s0 if initial is None else initial).copy()
    if method in ('free','cayley'):
        par=v8._Coordinates(n,method=='cayley')
        obs=v8._Loaded(n,a,g,y,sigma)
        _,s,z=v8._solve(par,obs,par.initial(s),v8.pack(s0),reg,cap)
        return s,dict(n=z['nfev'],accepted=z['accepted'],stop=z['stop'],loss=z['objective_sse'],
                      wall=elapsed(start)[0],cpu=elapsed(start)[1])
    assert method in ('rtr','lm','add','etr','flatmob','scale','chord','both','project')
    use_tr=method in ('rtr','etr')
    use_disk=method in ('rtr','lm','scale','chord','both')
    fallback=0; nfev=1; stop='evaluation_limit';accepted=0
    delta=.75; damping=1e-3; fresh=True
    def evals(z,need=False):
        out=waves(z,a,g,need)
        w=out[0] if need else out
        r=np.r_[packed(w-y).ravel()/sigma,np.sqrt(reg)*packed(z-s0)]
        if need:return r,out[1]/sigma
        return np.vdot(r,r).real
    loss=evals(s)
    while nfev<cap:
        if fresh:
            F=frame(s) if use_disk else np.eye(n)
            B=basis(F)
            r,J=evals(s,True)
            jac=np.vstack((J@B,np.sqrt(reg)*B))
            grad=jac.conj().T@r
            H=jac.conj().T@jac
            scale=H.trace().real/len(H)
            strength=scale*(1-norm(s,2)**2)**2 if method in ("both","scale") else scale
            if norm(grad)/np.sqrt(scale)<=1e-6*max(1.,np.sqrt(loss)):
                stop='scaled_gradient';break
            fresh=False
        if use_tr:h,boundary=trust(H,grad,delta)
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error",linalg.LinAlgWarning)
                    h=linalg.solve(H+np.eye(len(H))*strength*damping,-grad,assume_a='pos',check_finite=False)
            except (linalg.LinAlgWarning,np.linalg.LinAlgError):
                fallback+=1
                h=linalg.lstsq(np.vstack([jac,np.eye(len(H))*np.sqrt(strength*damping)]),
                      -np.r_[r,np.zeros(len(H))],lapack_driver='gelsy')[0]
        if norm(h)<1.e-10:
            stop='small_step';break
        Z=matrix(h,n)
        projected=method in ('chord','both','project')
        if projected:
            new=s+F@Z@F.T
            if norm(new,2)>1-1e-6:
                u,t,vt=np.linalg.svd(new)
                new=sym((u*t.clip(max=1-1.e-6))@vt)
                diff=J@packed(new-s)
                v=np.r_[diff,np.sqrt(reg)*packed(new-s)]
                realpred=loss-np.vdot(r+v,r+v).real
            else: projected=False
        elif use_disk:new=move(s,F,Z)
        elif method=='flatmob':
            ff=frame(s);ii=np.linalg.inv(ff);new=move(s,ff,ii@Z@ii.T)
        else:new=s+Z
        nfev+=1
        cost=evals(new) if norm(new,2)<1-1.e-12 else np.inf
        pred=realpred if projected else -np.vdot(h,2*grad+H@h).real
        rho=(loss-cost)/pred if pred>0 else -np.inf
        if use_tr:
            if rho<.25:delta*=.25
            elif rho>.75 and boundary:delta=min(delta*2,6.)
        if rho>1.e-4:
            accepted+=1;fresh=True
            loss,s,prev=cost,new,loss
            damping=max(1.e-12,damping*max(1/3,1-(2*min(1,rho)-1)**3))
            if prev-loss<=1.e-9*max(1.,prev):
                stop='relative_objective';break
        else:
            damping*=4
            if not use_tr and damping>1.e12:
                stop='damping_limit';break
    wall,cpu=elapsed(start)
    return s,dict(fallback=fallback,n=nfev,accepted=accepted,stop=stop,loss=loss,wall=wall,cpu=cpu)

def fisher(s,a,g,sigma):
    J=waves(s,a,g,True)[1]/sigma
    return J

def canonical(s,b,a):
    return v8._canonical(s,b,a)[:2]

def selftest():
    rng=np.random.default_rng(8309);errors=[]
    for n in [2,8,12,16]:
        active=np.arange(min(4,n))
        g=.88*np.exp(2j*np.pi*rng.random((12,n-len(active))))
        z=sym(noise(rng,n,2));s=.995*z[0]/norm(z[0],2);h=z[1]/norm(z[1])
        F=frame(s);B=basis(F)
        w,J=waves(s,active,g,True)
        d=1.e-6
        v=packed(waves(s+d*h,active,g)-waves(s-d*h,active,g)).ravel()/(2*d)
        u=rng.normal(size=B.shape[1])+1j*rng.normal(size=B.shape[1])
        T=matrix(u,n)
        re=rel((move(s,F,d*T)-move(s,F,-d*T))/(2*d),F@T@F.T)
        er=rel(v,J@packed(h))
        br=rel(B@u,packed(F@T@F.T))
        tr,b=trust(B.conj().T@B,u,.05)
        v=-(B.conj().T@B@tr+u); l=np.vdot(tr,v).real/.05**2
        kr=rel(v,l*tr)
        assert b and l>0 and abs(norm(tr)-.05)<1e-12 and max(er,re,br,kr)<1.e-7
        errors.append(dict(n=n,loaded=er,retraction=re,frame=br,trust=kr))
    write(E/'tangent.csv',errors)
    print(errors)
if __name__=='__main__':selftest()
