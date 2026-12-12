"""Intrinsic damped GN for symmetric contractions. Complex coordinates are Frobenius orthonormal."""
from common import *
from stages import _canonical, LAMBDA_GRID
from scipy import linalg
from time import perf_counter,process_time

def frame(s):
    a,q=np.linalg.eigh(np.eye(len(s))-s@s.conj().T)
    if a[0]<=0:raise ArithmeticError('outside Siegel disk')
    return (q*np.sqrt(a))@q.conj().T
def basis(F):
    u,v=np.triu_indices(len(F))
    return ((F[u[:,None],u]*F[v[:,None],v]+F[u[:,None],v]*F[v[:,None],u])
        *np.where(u==v,.5,1/np.sqrt(2.))[None,:])
def unpack(x,n):
    u,v=np.triu_indices(n)
    z=np.zeros((n,n),complex)
    z[u,v]=z[v,u]=x*np.where(u==v,1.,1/np.sqrt(2.))
    return z
def retract(s,F,U):
    # Map every finite step into the centered disk, then translate by s.
    a,d,b=np.linalg.svd(U,full_matrices=False)
    z=(a*np.tanh(d))@b
    r=s+F@z@np.linalg.solve(np.eye(len(s))+s.conj().T@z,F.T)
    return (r+r.T)/2
def fit_band(s,blank,g,w,noise,penalty,cap=180,*,metric=True,mobius=True):
    def evaluate(s):
        pred,J=c.coded(s,g,derivative=True)
        r=np.r_[c.take_upper(pred-w)/noise,np.sqrt(penalty)*(s-blank)[c.UPPER]]
        return r,J/noise,float(np.vdot(r,r).real)
    damping=1e-3
    r,J,loss=evaluate(s)
    n=1; accepted=0; update=True; stop='evaluation_limit'
    trace=[]
    while n<cap:
        if update:
            F=frame(s)
            T=basis(F if metric else np.eye(len(s)))
            jac=np.vstack([J@T,np.sqrt(penalty)*T])
            grad=jac.conj().T@r
            G=jac.conj().T@jac
            scale=G.trace().real/len(G)
            stat=float(np.linalg.norm(grad)/np.sqrt(scale))
            if stat<=1e-6*max(1.,np.sqrt(loss)):
                stop='scaled_gradient';break
            update=False
        mu=damping*scale
        h=linalg.solve(G+mu*np.eye(len(G)),-grad,assume_a='pos',check_finite=False)
        if np.linalg.norm(h)<1e-10:
            stop='small_step';break
        U=unpack(h,len(s))
        if mobius:
            if not metric:
                A=np.linalg.inv(F)
                U=A@U@A.T
            new=retract(s,F,U)
        else:
            new=s+(F@U@F.T if metric else U)
            new=(new+new.T)/2
        n+=1
        if np.linalg.svd(new,compute_uv=False)[0]>=1-1e-12:
            damping*=4;continue
        rn,Jn,next_loss=evaluate(new)
        pred=float(np.vdot(h,mu*h-grad).real)
        rho=(loss-next_loss)/pred if pred>0 else -1.
        trace.append([loss,next_loss,stat,float(mu),float(rho)])
        if rho>1e-4:
            prev=loss
            s,r,J,loss=new,rn,Jn,next_loss
            damping=max(1e-12,damping*max(1/3,1-(2*min(1,rho)-1)**3))
            update=True;accepted+=1
            if prev-loss<=1e-9*max(1.,prev):
                stop='relative_objective';break
        else:
            damping*=4
            if damping>1e12:
                stop='damping_limit';break
    return s,dict(nfev=n,accepted=accepted,stop=stop,objective_sse=loss,
                  ridge=float(penalty),trace=trace)

def network(t,k):
    path=O/'network'/f'{t}_{k}.npz'
    if path.exists():return load(path)
    blank,gamma,waves,sigma=inputs(t,k)
    matrices=[];precision=[];stats=[];history=[]
    for i,lam in enumerate(choices(t,k)):
        start=perf_counter();cpu=process_time()
        s=(blank[i]+blank[i].T)/2
        path_i=[]
        for ridge in [q for q in LAMBDA_GRID if q>lam]+[lam]:
            s,h=fit_band(s,blank[i],gamma[i],waves[i],sigma,ridge)
            path_i.append(h)
        s,z,gap,_=_canonical(s,blank[i],c.ACTIVE)
        pred,J=c.coded(s,gamma[i],derivative=True)
        res=c.real_rows(c.take_upper(pred-waves[i]))/sigma
        U,v,vt=linalg.svd(c.corresponding_real_jac(J)/sigma,full_matrices=False)
        precision.append(v[:,None]*vt)
        matrices.append(s)
        nfev=sum(h['nfev'] for h in path_i)
        sm=np.linalg.svd(s,compute_uv=False)[0]
        assert sm<1 and np.linalg.norm(s-s.T)<1e-12
        history.append(dict(path=path_i,change=mask(z),gap=gap,cond=float(v[0]/v[-1])))
        stats.append([perf_counter()-start,process_time()-cpu,float(res@res),sm,
                      int((v>v[0]*1e-9).sum()),nfev,np.linalg.norm(U.T@res)])
    cv_cost=original(t,k)['cv_shared_seconds']
    data=dict(target=np.array([c.packed(s) for s in matrices]),whiten=np.array(precision),
              scattering=np.array(matrices),stats=np.array(stats),cv_shared_seconds=cv_cost)
    c.write_json(path.with_suffix('.json'),history)
    c.write_npz(path,**data)
    return data
