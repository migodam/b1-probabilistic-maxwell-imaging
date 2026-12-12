"""Fit all geometries to estimated moments, continue only the closest fit. No family input."""
from inverse import *
from solid import Fourier,init,kinds,render,parts,violation
def limits_for(ft,tag,z):
    if tag=='pair' and getattr(ft,'pair','')=='cut':
        from caps import limits
        return limits(z)
    return violation(tag,z)
def feasible(tag,z,ft=None):
    if tag=='pair' and getattr(ft,'pair','')=='cut':
        from caps import clip_seed
        return clip_seed(z)
    u=z.copy()
    if tag=='pair':
        for _ in range(5):
            for j in [0,4]:
                r=u[j+3]
                u[j:j+3]=np.clip(u[j:j+3],r-.4999,.4999-r)
            excess=u[3]+u[7]+.0001-norm(u[:3]-u[4:7])
            if excess>0:u[[3,7]]-=excess/2
    elif tag=='layers':
        for _ in range(6):
            a=parts(tag,u)
            A=a[:,3:12].reshape(2,3,3)
            extent=norm(A[0],axis=1)
            if extent.max()>.499:
                u[3:9]*=.4989/extent.max()
                continue
            u[:3]=np.clip(u[:3],extent-.4999,.4999-extent)
            excess=violation(tag,u)[-1]
            if excess<=0:break
            rate=.9999/(1.+excess)
            u[9:12]=u[:3]+(u[9:12]-u[:3])*rate
            u[12:18]*=rate
    elif tag=='bored':
        for _ in range(4):
            b=parts(tag,u)
            rad=abs(b[0,3:12].reshape(3,3)).sum(axis=1)
            if rad.max()>.4999:
                u[3:6]*=.4998/rad.max()
                continue
            u[:3]=np.clip(u[:3],rad-.4999,.4999-rad)
            u[9:12]=np.minimum(u[9:12],u[3:6]-abs(u[6:9])-.0011)
            u[15:17]=np.clip(u[15:17],.031-u[9:11],u[9:11]-.031)
            u[17]=min(u[17],min(u[9:11]-abs(u[15:17]))-.0001)
            break
    return u
def damped(g,H,damp):
    d=H.diagonal()
    return solve(H+damp*np.diag(np.maximum(d,1.e-8*max(d.max(),1.e-9))),-g)
def fit_seed(ft,tag,x,n,V):
    op=ft.op
    z,lo,hi=init(tag,x,n)
    normv=max(norm(V),.01)
    sqrt=np.sqrt(op.weights)/normv
    goal=V[op.i,op.j]
    def term(z):
        v,J,w,wz=ft.matrix(tag,z)
        # Penalty only for proximity fit. Impossible geometry cannot be selected.
        cons=np.maximum(w,0)
        E=np.r_[sqrt*(v[op.i,op.j]-goal),5*cons]
        D=np.vstack([J*sqrt[:,None],5*(w>0)[:,None]*wz])
        return E@E,D.T@E,D.T@D
    z=feasible(tag,z,ft)
    val,g,H=term(z)
    damp=.03
    for _ in range(25):
        v=np.clip(z+damped(g,H,damp),lo,hi)
        if tag=='bored' and v[5]<=v[8]+v[11]+.001:v[11]=v[5]-v[8]-.0012
        val1,g1,H1=term(v)
        if val1<val:
            small=val-val1<1e-7*val
            z,val,g,H=v,val1,g1,H1
            damp=max(1.e-7,damp*.4)
            if small:break
        else:damp*=5.
    z=feasible(tag,z,ft)
    if np.any(z<lo-1e-12) or np.any(z>hi+1.e-12) or limits_for(ft,tag,z).max()>1.e-7:return None
    return float(np.sqrt(term(z)[0])),tag,z,lo,hi
def fit_library(ft,x,n,V):
    entries=[fit_seed(ft,t,x,n,V) for t in ('pair','layers','bored')]
    return sorted([p for p in entries if p is not None],key=lambda r:r[0])

def reduced(phy,v,dv,deriv):
    """Return value, J^*r and GN metric after elimination. Linearized state may be soft."""
    a,alpha=matrices(FREQ[:phy.nf],phy.op.lam,v,phy.h)
    F=solve(a,np.broadcast_to(phy.P,(phy.nf,phy.k,M)))
    E=F[:,:M]-phy.target
    left=F.swapaxes(1,2)
    if phy.tau:
        L=phy.eye-phy.shift*alpha[:,None,None]*v
        C=left@L
        CH=C.conj().swapaxes(1,2)
        W=np.linalg.inv(np.linalg.cholesky(I+phy.tau*C@CH))
        r=W@E
        if deriv:
            z=phy.tau*CH@(W.conj().swapaxes(1,2)@r)
            right=F-solve(a,L@z)+phy.shift*z
            left=W@left
    else:r=E;right=F
    value=norm(r)**2/phy.denom
    if not deriv:return value
    op=phy.op
    d=np.empty((dv.shape[1],phy.k,phy.k))
    d[:,op.i,op.j]=d[:,op.j,op.i]=dv.T
    # A real moment Jacobian times complex incident fields. Combine tones before multiplying.
    right=right.swapaxes(0,1).reshape(phy.k,-1)
    flat=d.reshape(-1,phy.k)
    G=flat@np.ascontiguousarray(right.real)+1j*(flat@np.ascontiguousarray(right.imag))
    G=G.reshape(len(d),phy.k,phy.nf,M).transpose(0,2,1,3)
    j=(alpha[None,:,None,None]*(left@G)).reshape(len(d),-1)
    g=(j.conj()@r.ravel()).real/phy.denom
    H=(j.conj()@j.T).real/phy.denom
    return value,g,H

def optimize(t,ft,entry,method,policy='full'):
    e0,tag,z,lo,hi=entry
    phy=t.phy
    z=z.copy()
    hlist=[1.,.27,.09,H0] if 'Port' in method else [H0]*4
    taus=[.5,.08,.01,0.] if 'Soft' in method else [0.]*4
    for stage,(h,tau,count,steps) in enumerate(zip(hlist,taus,[3,5,6,6],[15,15,20,30]),7):
        phy.start(h,tau,count)
        v,J,w,_=ft.matrix(tag,z)
        loss,g,H=reduced(phy,v,J,True)
        t.log(v,loss,norm(g),stage,z,48,tag)
        damp=.02
        for _ in range(steps):
            step=damped(g,H,damp)
            raw=np.clip(z+step,lo,hi)
            u=feasible(tag,raw,ft)
            if np.any(u<lo-1.e-10) or np.any(u>hi+1.e-10) or limits_for(ft,tag,u).max()>1.e-8:
                damp*=5
                continue
            v,J,w,_=ft.matrix(tag,u)
            nv=reduced(phy,v,J,False)
            t.log(v,nv,norm(g),stage,u,48,tag)
            if nv<loss:
                stop=(norm(z-u)<1e-8 or loss-nv<=max(loss,1e-14)*1e-8)
                z=u
                loss,g,H=reduced(phy,v,J,True)
                damp=max(damp*.42,1.e-9)
                if stop:
                    t.rows[-1]['reason']='relative';break
            else:
                damp*=5
                if damp>1.e8:
                    t.rows[-1]['reason']='stalled';break
        t.rows[-1]['reason']=t.rows[-1]['reason'] or 'limit'
    return z
def run_surface(op,packet,dest,budget,assembly,method,n=20,correction=32,policy='full'):
    t=Timed(op,packet,dest,budget,assembly)
    if policy=='timed':t.track()
    try:
        if method in ('DBIM','Fisher','PortLM','BareLM'):
            from lm import dbim
            dbim(t,method,n)
        else:voxel(t,method,n)
        warm=t.best
        _,vm,x,n,_=t.info
        if policy=='full':ft=Fourier(op,correction)
        else:
            from caps import Clipped
            ft=Clipped(op,correction)
        if not np.isfinite(x).all():raise ArithmeticError()
        seeds=fit_library(ft,x,n,vm)
        save_csv(dest.with_suffix('.seeds.csv'),[dict(rank=j,tag=entry[1],relative=entry[0],warm=warm,
                 seed=json.dumps(entry[2].tolist())) for j,entry in enumerate(seeds,1)] or [dict(rank=0,tag='empty',warm=warm)])
        if seeds:optimize(t,ft,seeds[0],method,policy)
    except TimeoutError:t.rows[-1]['reason']='timeout'
    t.finish(render)
def check():
    op=Cosine()
    ft=Fourier(op,32)
    rng=np.random.default_rng(99235)
    rows=[]
    for tag in ['pair','layers','bored']:
        z,lo,hi=init(tag,rng.uniform(.05,4.,6**3),6);z=feasible(tag,z,ft)
        v,J,_,_=ft.matrix(tag,z)
        f=Physics(op,measure(FREQ[:-1],op.lam,.9*v)[0])
        dz=rng.normal(size=z.size)
        for h,tau in [(.65,.1),(H0,.0)]:
            f.start(h,tau,3)
            loss,g,H=reduced(f,v,J,True)
            val,mat=f.calc(v)
            assert abs(val-loss)<1e-11
            gt=.5*(mat[op.i,op.j]*op.weights)@J
            rel=norm(gt-g)/norm(g)
            eps=1e-7
            a=f.calc(ft.matrix(tag,z+eps*dz)[0])[0]
            b=f.calc(ft.matrix(tag,z-eps*dz)[0])[0]
            diff=abs((a-b)/(2*eps)-2*dz@g)/max(abs(2*dz@g),1.e-9)
            print(tag,h,tau,rel,diff,flush=True)
            assert rel<1e-10 and diff<1e-5
            rows.append(dict(family=tag,h=h,tau=tau,adjoint=rel,central=diff))
    save_csv(ROOT/'surface_check.csv',rows)
if __name__=='__main__':check()
