"""Finite-contrast direction search on a fixed L2 sphere restricted to a known central cube."""
from pair_core import *
from scipy.special import ndtr
def state(m,x):
    z0,e,G,q=m
    xx=np.repeat(x,3)
    M=np.asfortranarray(-xx[None,:]*G)
    M.flat[::len(M)+1]+=1
    fac=la.lu_factor(M,overwrite_a=True,check_finite=False)
    E=la.lu_solve(fac,e,check_finite=False)
    p=xx[:,None]*E
    z=z0-q*(e.T@p)
    res=la.norm(E-e-G@p)/la.norm(e)
    return z,E,res,fac

def secant(c,m,xp,xm,der=True):
    zp,Ep,rp,_=state(m,xp)
    zm,Em,rm,_=state(m,xm)
    sp,ip=h.block(zp,c)
    sm,im=h.block(zm,c)
    # Exact two-solution identity. No subtraction of large incident/reflected waves.
    dz=-m[-1]*(Em.T@(np.repeat(xp-xm,3)[:,None]*Ep))
    ds=h.upper(.5*im.transpose(0,2,1)@dz@ip)
    wt=np.sqrt(c[2])[:,None]/h.SIG
    v=(ds*wt).ravel()
    B=None
    if der:
        B=(d.jac(Ep,ip,m[-1])+d.jac(Em,im,m[-1]))*(R/2)*np.repeat(wt,10,axis=0)
    audit=np.array([max(rp,rm),la.norm((sp-sm-ds)*wt),d.rel(zp,zp.T),d.rel(zm,zm.T)])
    return v,B,audit,sp,sm,zp,zm,dz

def basis(dim):
    if dim==64:return np.eye(64)
    assert dim==8
    return np.eye(8)[np.ravel_multi_index(np.indices((4,4,4)).reshape(3,-1)//2,(2,2,2))]/np.sqrt(8)

def proj(x,cap):
    # Euclidean projection: clip(t x, -cap, cap) with t chosen for unit norm.
    n=la.norm(x)
    assert n>0
    if np.max(abs(x))<=n*cap:return x/n
    low,high=0.,2/n
    while la.norm(np.clip(x*high,-cap,cap))<1:
        high*=2
        assert high<1.e20
    for _ in range(60):
        k=(low+high)*.5
        if la.norm(np.clip(x*k,-cap,cap))<1:low=k
        else:high=k
    y=np.clip(x*high,-cap,cap)
    return y/la.norm(y)

class Problem:
    def __init__(self,arm):
        self.arm=arm
        self.ms=[(cfg(arm,f),load(SPEC['mapping'][arm][0],f,8)) for f in h.FS]
        self.audit=np.zeros(4)
        self.calls=0
        A=[]
        for c,m in self.ms:
            z,E,_,_=state(m,CENTER)
            i=h.block(z,c)[1]
            A.append(d.jac(E,i,m[-1])*np.repeat(np.sqrt(c[2]),10)[:,None]/h.SIG)
        self.J=d.real(np.vstack(A))
    def eval(self,u,W):
        self.calls+=1
        du=(R/2)*(W@u)
        assert np.max(abs(du))<2+1.e-10
        xs=[secant(c,m,CENTER+du,CENTER-du) for c,m in self.ms]
        self.audit=np.maximum(self.audit,np.max([x[2] for x in xs],axis=0))
        return d.real(np.concatenate([x[0] for x in xs])),d.real(np.vstack([x[1] for x in xs]))@W
    def directions(self,W):
        _,s,Vh=la.svd(self.J@W,full_matrices=False,check_finite=False)
        dark=Vh[-1]*np.sign(Vh[-1,np.argmax(abs(Vh[-1]))])
        rr=np.random.default_rng(6121304)
        cap=4/R*np.sqrt(64/W.shape[1])
        dirs=dict(odd=W.T@ODD,dark=dark,r1=rr.standard_normal(len(dark)),r2=rr.standard_normal(len(dark)))
        return {k:proj(q,cap) for k,q in dirs.items()},s
def optimise(problem,W,y,key,budget=24):
    start=d.clock()
    init=problem.calls
    dim=W.shape[1]
    cap=4/R*np.sqrt(64/dim)
    I=np.eye(dim)
    v,J=problem.eval(y,W)
    d0=la.norm(v);mu=1.e-3
    info=dict(arm=problem.arm,dim=dim,start=key)
    log=[];stop='limit'
    for it in range(budget):
        dv=la.norm(v)
        if dv<1.e-7:
            stop='distance';break
        # Tangent-space Gauss-Newton with norm and box projection.
        Z=la.null_space(y[None])
        A=J@Z
        g=A.T@v
        U,s,Vh=la.svd(A,full_matrices=False,check_finite=False)
        step=-Z@(Vh.T@((s/(s*s+mu))*(U.T@v)))
        p=proj(y+step,cap)
        if la.norm(p-y)<1.e-10:
            stop='step';break
        v1,J1=problem.eval(p,W)
        val=la.norm(v1)
        act=(dv-val)*(dv+val)
        pred=dv**2-la.norm(v+J@(p-y))**2
        ok=act>0
        log.append(dict(**info,iteration=it,distance=dv,trial=val,accept=int(ok),damping=mu,step=la.norm(p-y),tangent=la.norm(g)))
        if ok:
            y=p;v,J=v1,J1
            mu=max(1.e-12,mu*(.25 if pred>0 and act>.5*pred else 1.))
            if act<1.e-10*dv**2:
                stop='change';break
        else:mu*=8
    u=W@y
    dist=la.norm(v);du=R*u/2
    odd2=la.norm((u-u.reshape(4,4,4)[:,:,::-1].ravel())*.5)**2
    row=dict(**info,d_initial=d0,d_plan=dist,correct=ndtr(dist*.5),d_linear=la.norm(problem.J@(R*u)),odd2=odd2,
        x_min=2-np.max(abs(du)),x_max=2+np.max(abs(du)),rms=R*la.norm(u)/np.sqrt(512),
        calls=problem.calls-init,stop=stop,tan_grad=la.norm((I-np.outer(y,y))@(J.T@v)),**d.runtime(start))
    return row,log,u
def directional(c,m,u):
    # F(center+t*u)=F(center)+L*t+Q*t^2+O(t^3).
    z,E,res,fac=state(m,CENTER)
    G=m[2];q=m[3]
    dx=np.repeat(u,3)
    T=dx[:,None]*E
    dE=la.lu_solve(fac,G@T,check_finite=False)
    dz=-q*(E.T@T);z2=-q*(T.T@dE)
    s,i=h.block(z,c)
    L=z[None]+h.I*c[0][:,:,None]
    ii=np.linalg.solve(L,dz@i)
    ss1=.5*i.transpose(0,2,1)@dz@i
    ss2=.5*i.transpose(0,2,1)@(z2@i-dz@ii)
    wt=np.sqrt(c[2])[:,None]/h.SIG
    def flat(s):return (s*wt).ravel()
    lin=flat(h.upper(ss1));quad=flat(h.upper(ss2))
    # Independent wave-subtraction test away from the mirror nullspace, no secant identity here.
    eps=.001
    ys=[]
    for sign in [-1,1]:
        a=h.block(state(m,CENTER+sign*eps*u)[0],c)[0]
        ys.append(flat(a-s))
    lerr=la.norm((ys[1]-ys[0])/(2*eps)-lin)
    qerr=la.norm((ys[0]+ys[1])/(2*eps**2)-quad)
    return lin,quad,lerr,qerr
def rays(p,W):
    rows=[];qrows=[];store={}
    dirs,s=p.directions(W)
    for key in ('odd','dark','r1'):
        u=W@dirs[key]
        ts=[directional(c,m,u) for c,m in p.ms]
        lin=np.concatenate([x[0] for x in ts]);quad=np.concatenate([x[1] for x in ts])
        qrows.append(dict(arm=p.arm,dim=W.shape[1],start=key,d_linear=la.norm(lin),d_quadratic=la.norm(quad),
                          d1_abs_fd=la.norm([x[2] for x in ts]),d2_abs_fd=la.norm([x[3] for x in ts]),
                          d1_abs_jac=la.norm(d.real(lin)-p.J@u)))
        for t in R*2.**np.arange(-4,1):
            if t*max(abs(u))>2+1.e-10:continue
            vs=[secant(c,m,CENTER+t*u,CENTER,False) for c,m in p.ms]
            v=np.concatenate([x[0] for x in vs])
            rows.append(dict(arm=p.arm,dim=W.shape[1],start=key,rms=t/np.sqrt(512),d_1=la.norm(t*lin),
                        d_2only=la.norm(t**2*quad),d_12=la.norm(t*lin+t**2*quad),d_exact=la.norm(v),
                        linear_abs=la.norm(v-t*lin),quadratic_abs=la.norm(v-t*lin-t**2*quad),
                        correct=ndtr(la.norm(v)*.5),res=max(x[2][0] for x in vs)))
            store[f'{p.arm}_{W.shape[1]}_{key}_{len(rows)}']=np.stack([v,t*lin,t*t*quad])
    return rows,qrows,store
def main():
    t=d.clock();rows=[];logs=[];us=[];start_u=[];qa=[];profiles=[];fd=[];files={};cost=[]
    for arm in ARMS:
        a=d.clock()
        p=Problem(arm)
        for dim in (8,64):
            W=basis(dim)
            dirs,s=p.directions(W)
            for key,y in dirs.items():
                row,log,u=optimise(p,W,y,key)
                row['smax']=s[0];row['smin']=s[-1]
                rows.append(row);logs.extend(log);us.append(u);start_u.append(W@y)
                print(arm,dim,key,row['d_initial'],row['d_plan'],row['calls'],row['stop'],row['sec'],flush=True)
            rr,q,raw=rays(p,W);profiles.extend(rr);fd.extend(q);files.update(raw)
        qa.append(dict(arm=arm,max_state=p.audit[0],max_wave_sigma=p.audit[1],max_z_sym=max(p.audit[2:]),calls=p.calls,**d.runtime(a)))
        assert p.audit[0]<1.e-10 and p.audit[1]<1.e-7 and max(p.audit[2:])<1.e-10
    d.table(D/'starts.csv',rows);d.table(D/'trace.csv',logs);d.table(D/'search_audit.csv',qa)
    d.table(D/'rays.csv',profiles);d.table(D/'derivatives.csv',fd)
    d.dump(D/'search_cost.json',d.runtime(t))
    np.savez_compressed(D/'endpoints.npz',u=np.array(us),u0=np.array(start_u),arm=np.array([r['arm'] for r in rows]),
          dim=np.array([r['dim'] for r in rows]),start=np.array([r['start'] for r in rows]),d=np.array([r['d_plan'] for r in rows]))
    np.savez_compressed(D/'rays.npz',**files)
if __name__=='__main__':main()

