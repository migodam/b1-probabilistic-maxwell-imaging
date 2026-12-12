"""Goal-oriented design with echo constraints. No unknown-target data accessed."""
from alt import *
from scipy.optimize import minimize
def pack(name,X,fs):
    return dict(name=name,fs=list(fs),g=designs()[name],circuit={str(f):np.asarray(x).tolist() for f,x in zip(fs,X)})
def source(name,fs):
    return [dict(np.load(SCR/'search'/name/f'{f}.npz')) for f in fs]
def base(fs):return pack('original',[initial]*len(fs),fs)
def gram0(name,fs):
    q=source(name,fs)
    return np.array([row['H'] for row in q])
def value(K,T,beta=4.,eta=.015,grad=False):
    C0=la.cho_factor(K+REG)
    C=la.cho_solve(C0,np.eye(len(K)))
    logdet=2*np.log(np.diag(C0[0])).sum()
    score=np.einsum('ijk,jk->i',T,C)
    tr=np.trace(C)
    loss=np.log(score.mean())+beta*np.log(tr/len(K))-eta*logdet
    if not grad:return loss
    g=C@(T.mean(axis=0)/score.mean()+np.eye(len(K))*(beta/tr))@C+eta*C
    return loss,-g,np.sqrt(score),np.sqrt(tr/len(K)),logdet
def coordinate(name,fs,beta=4.,eta=.015):
    a=source(name,fs)
    if min(len(s['x']) for s in a)==0:return
    T=np.array([s['H'] for s in a])
    # Include sensitivity of one common observer array, without its target measurements.
    T=np.concatenate((T,gram0('original',fs)))
    arrays=[s['A'] for s in a]
    J=[np.argmin(np.log(s['scores'][:,1])+beta*np.log(s['scores'][:,0])-eta*s['scores'][:,2]) for s in a]
    for it in range(3):
        i0=J.copy()
        for j in range(len(fs)):
            S=sum(r[v] for k,(r,v) in enumerate(zip(arrays,J)) if k!=j)
            J[j]=np.argmin([value(S+y,T,beta,eta) for y in arrays[j]])
        if i0==J:break
    K=sum(r[v] for r,v in zip(arrays,J))
    cfg=pack(name,[s['x'][v] for s,v in zip(a,J)],fs)
    return cfg,T,J,K

def compress(e,q):
    r=e.reshape(-1,3,12)
    return (-.5*q*np.einsum('pca,pcb->abp',r,r)).reshape(144,-1)
def djac(z,B,f,x):
    l=impedance(x,f)
    inv=np.linalg.inv(z[None]+l[:,:,None]*I[None])
    ii=2*np.sqrt(50)*inv[:,:,active]
    p=ii[:,:,U[0]].transpose(0,2,1)
    t=ii[:,:,U[1]].transpose(0,2,1)
    J=(p[:,:,:,None]*t[:,:,None,:]).reshape(200,144)@B
    # d(loss)/d(Re,Im) -> readout derivative per real circuit control
    def backward(gJ):
        bc=(gJ.conj()@B.T).reshape(20,10,12,12)
        w1=np.einsum('kmpq,kmq->kmp',bc,t)
        w2=np.einsum('kmpq,kmq->kmp',bc,p)
        gv=((w1@inv)*p+(w2@inv)*t).imag.sum(1)
        if len(x)==240:return gv.ravel()
        return (gv[:,:,None]*TL).sum((0,1))
    return J,backward
def prepared(cfg):
    name=cfg['name'];fs=cfg['fs']
    rows=[]
    for f in fs:
        name=view(cfg,f)
        m=rotated(get(name,f,'main',5),orientation(cfg,f))
        z,e=material(m,ball(5))
        z0,b=calibrate(name,f)
        ref=echo(*calibrate('original',f),impedance(initial,f),f)
        rows.append((f,z,compress(e,m[-1]),z0,b,ref))
    return rows
def refine(cfg,T,beta=4.,eta=.015,lim=32):
    start=clock();fs=cfg['fs'];rows=prepared(cfg)
    x0=np.array([cfg['circuit'][str(f)] for f in fs]);nf=len(fs)
    def fun(x):
        xx=x.reshape(nf,14)
        r=[djac(z,B,f,u) for u,(f,z,B,*_) in zip(xx,rows)]
        J=np.concatenate([t[0] for t in r])
        K=real(J).T@real(J)/(nf*SIG**2)
        loss,g, *_=value(K,T,beta,eta,True)
        dJ=2*J@g/(nf*SIG**2)
        dx=np.stack([t[1](d) for t,d in zip(r,np.vsplit(dJ,nf))])
        return loss*5,dx.ravel()*5
    def constraints(x):
        r=[]; mat=[]
        for u,(f,z,B,z0,b,ref) in zip(x.reshape(nf,14),rows):
            y,G=adj(z0,b,f,u)
            r.append(y-ref);mat.append(G)
        return np.concatenate(r),la.block_diag(*mat)
    delta=np.random.default_rng(37).normal(size=x0.size)
    y,grad=fun(x0)
    err=abs(grad@delta-(fun(x0.ravel()+delta*1.e-3)[0]-fun(x0.ravel()-delta*1.e-3)[0])/.002)
    assert err<1e-5,err
    best=[y,x0.copy()]
    def cb(x):
        u=x.reshape(nf,14)
        if np.max(abs(constraints(x)[0]))>.6:return
        v=[]
        for a,(f,z,B,z0,b,ref) in zip(u,rows):
            b1,it=project(z0,b,f,a,ref,imax=8)
            if b1 is None:return
            v.append(b1)
        w=fun(np.array(v))[0]
        if w<best[0]:best[:]=[w,np.array(v)]
    opt=minimize(lambda x:(lambda r:(r[0],r[1]*60))(fun(x*60)),x0.ravel()/60,method='SLSQP',jac=True,
        bounds=list(zip(lo/60,hi/60))*nf,options=dict(maxiter=lim,ftol=1e-7),
        constraints={'type':'eq','fun':lambda x:constraints(x*60)[0],'jac':lambda x:60*constraints(x*60)[1]},callback=lambda x:cb(x*60))
    cb(opt.x*60)
    return dict(cfg,circuit=pack(cfg['name'],best[1],fs)['circuit']),dict(init=y,end=best[0],nfev=opt.nfev,nit=opt.nit,stop=opt.message,grad=err,**runtime(start))
def audit(cfg,T):
    z=[];H=[];A=[];E=[];Had=[];bal=[];S=[]
    for f in cfg['fs']:
        m=rotated(get(view(cfg,f),f,'main',5),orientation(cfg,f))
        z1,e1=material(m,ball(5));l=loads(cfg,f)
        _,J,sh,B=deriv(z1,e1,m[-1],l,f)
        A.append(J);H.append(B);E.append(deriv(m[0],m[1],m[-1],l,f)[1])
        bal.append(echo(*calibrate(view(cfg,f),f),l,f)-echo(*calibrate('original',f),impedance(initial,f),f))
        S.append(max(la.svdvals(s)[0] for s in drive(z1,l)[0]))
    n=len(A);a=real(np.vstack(A))/(np.sqrt(n)*SIG);h=real(np.vstack(H))/SIG
    u=real(np.vstack(E))/(np.sqrt(n)*SIG)
    K=a.T@a
    _,_,q,r,phi=value(K,T,grad=True)
    w,t=la.eigh(K)
    sv=np.sqrt(np.maximum(0,w))*.1*np.sqrt(125)
    ra=la.svdvals(u)*.1*np.sqrt(125)
    return dict(name=cfg['name'],rank=int((ra>=1).sum()),ball_rank=int((sv>=1).sum()),phi=phi,
                material=r,hit=np.sqrt(np.mean(q[:n]**2)),old=np.sqrt(np.mean(q[n:]**2)),h3=q[1],
                weak=la.norm(h@t[:,sv<1])/la.norm(h),jtail=la.svdvals(h@t[:,sv<1])[0],smax=max(S),
                ret=np.max(abs(np.array(bal)[:,0])),cal=np.max(abs(np.array(bal)[:,1])))
def run(label,fs):
    result={};audit_rows=[]; costs=[]
    for name in designs():
        t0=clock()
        pick=coordinate(name,fs)
        if pick is None:continue
        cfg,T,J,K=pick
        if name=='original':
            result['baseline']=base(fs)
            audit_rows.append(dict(run='baseline',**audit(base(fs),T)))
        audit_rows.append(dict(run='raw',**audit(cfg,T)))
        c,sc=refine(cfg,T,lim=36)
        result[name]=c
        row=dict(run='aligned',**audit(c,T));audit_rows.append(row)
        costs.append(dict(name=name,picks=str(J),**sc,whole=time.perf_counter()-t0[0]))
        print(label,name,'empty',row['rank'],'ball',row['ball_rank'],'mat,H,old,3',*(round(row[k],6) for k in ('material','hit','old','h3')),flush=True)
        table(DATA/f'predicted_{label}.csv',audit_rows);table(DATA/f'cost_{label}.csv',costs)
        dump(DATA/f'candidates_{label}.json',result)
if __name__=='__main__':
    run('A',freqs)
    run('B',BAND)
