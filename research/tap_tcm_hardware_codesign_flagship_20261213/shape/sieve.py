"""Source-side selection among oriented smooth interfaces and the free-volume baseline."""
from geometry import *
import time,json,csv
import invert as inv
from invert import d,h
PARAM_SCALE=np.array([1.,1.,1.,.8,.8,.8,.48,.48,.48,1.4,.9])
DAMP_STEP=np.array([.32,.32,.32,.34,.34,.34,.26,.26,.26,.68,.50])
KINDS=('single','shell','pair','triple')
def alpha(x):return x/(1.+x/3.)
def deriv(x):return (1.+x/3.)**-2
def sanitize(x):return np.maximum(0.,np.minimum(x,4.))
def linearization(B,v,x):
    C=B/deriv(x)[None,:]
    return C.T@C,C.T@v
def setup_anchor(B,v,x):
    K,b=linearization(B,v,x)
    eig,V=la.eigh(K,check_finite=False)
    eig=np.maximum(eig,0)
    terms=[]
    for clip,tau in [(90.,4.),(3000.,5.)]:
        weights=clip/(eig+clip)
        terms.append((V@((eig*weights+tau)[:,None]*V.T),V@(weights*(V.T@b))))
    return terms
def adjust(candidate,m,anchor,H,b,steps,reg,damp):
    # A local GN trust step with analytic shape Jacobians. The trust anchor
    # for the parameter increments is reset only after a true-wave evaluation.
    kind,F,y=candidate
    limits=bounds(kind)
    y=np.clip(y,*limits.T)
    base=y.copy();scale=np.tile(DAMP_STEP,len(y)//11)
    t0=alpha(anchor);metric=reg/scale**2
    def objective(t,grad=True):
        x,P=model(t,F,kind,m,grad)
        z=alpha(x)-t0
        Hz=H@z if H is not None else z
        cost=.5*z@Hz+z@b+.5*((t-base)**2)@metric
        if not grad:return cost
        U=P*deriv(x)[:,None]
        g=U.T@(Hz+b)+metric*(t-base)
        A=(U.T@(H@U)) if H is not None else U.T@U
        A.flat[::len(y)+1]+=metric
        return cost,g,A
    value,g,A=objective(y)
    rejected=0
    for k in range(steps):
        damped=A+np.diag(damp/scale**2)
        d0=-la.solve(damped,g,assume_a='pos',check_finite=False)
        # Pin outward directions at parameter limits before solving a free step.
        fixed=((y<=limits[:,0]+1.e-8)&(d0<0))|((y>=limits[:,1]-1.e-8)&(d0>0))
        if np.any(fixed):
            free=~fixed;d0[fixed]=0.
            d0[free]=-la.solve(damped[np.ix_(free,free)],g[free],assume_a='pos',check_finite=False)
        dy=d0/max(1.,max(abs(d0/scale)))
        point=np.clip(y+dy,*limits.T)
        dy=point-y
        if la.norm(dy/scale)<1.e-4:break
        old=value
        trial=objective(point,False)
        if trial<value:
            ratio=(old-trial)/max(1.e-12,-dy@(g+.5*A@dy))
            y=point
            value,g,A=objective(y)
            damp=max(1.e-6,damp*(.45 if ratio>.75 else (1.8 if ratio<.25 else 1.)))
            rejected=0
            if old-value<1.e-7*(1.+abs(old)):break
        else:
            rejected+=1;damp*=5.
            if rejected>=5:break
    return (kind,F,y),value
def candidates(B,v,x):
    terms=setup_anchor(B,v,x)
    pool={}
    for seed in init(x):
        pre,_=adjust(seed,1,x,None,np.zeros(512),11,.002,.08)
        mid,_=adjust(pre,1,x,*terms[0],14,.03,.48)
        final,score=adjust(mid,2,x,*terms[1],11,.04,.38)
        kind=seed[0]
        if kind not in pool or pool[kind][0]>score:pool[kind]=(score,final)
    return [pool[k][1] for k in KINDS]
def raw_wave(problem,x):
    start=d.clock()
    B,v,z,raw,err=problem.evaluate(x)
    s=np.array([h.block(Z,c)[0] for Z,c in zip(z,problem.cfg)])-problem.s0
    assert np.max(abs(s-problem.y-raw/np.sqrt(np.array([c[2] for c in problem.cfg]))[:,:,None]*h.SIG))<1.e-12
    return B,v,s,float(err),d.runtime(start)
def df_free(B):
    val=la.eigvalsh(B.T@B,check_finite=False);val=np.maximum(val,0.)
    return float(np.sum(val/(val+4.)))
def df_geom(B,P):
    # Unit prior in standardized shape coordinates.
    p=P*np.tile(PARAM_SCALE,P.shape[1]//11)[None,:]
    J=B@p
    val=la.eigvalsh(J.T@J,check_finite=False)
    val=np.maximum(val,0.)
    return float(np.sum(val/(val+1.)))
def point(candidate):
    kind,frames,t=candidate
    x,P=model(t,frames,kind,2)
    x16=to16(model(t,frames,kind,2,False,True))
    assert np.max(abs(coarse(x16)-x))<1.e-12
    return sanitize(x),P,sanitize(x16)
def repeated(x):
    m=x.reshape((8,)*3)
    for j in range(3):m=np.repeat(m,2,axis=j)
    return m
def estimate(problem,x0,verbose=False):
    history=[];images=[];waves=[]
    def evaluate(candidate=None,stage='base'):
        if candidate is None:
            x=x0.copy();x16=repeated(x);kind='free';p=None
        else:
            x,p,x16=point(candidate)
            kind=candidate[0]
        B,v,s,res,cost=raw_wave(problem,x)
        dof=df_free(B) if p is None else df_geom(B,p)
        chi=float(v@v)
        score=.5*chi+dof
        record=dict(i=len(history),kind=kind,step=stage,chi=chi,dof=dof,score=score,
                         residual=res,nactive=int(np.count_nonzero(x>0)),**cost)
        if verbose:print(record,flush=True)
        history.append(record);images.append((x,x16,candidate));waves.append(s)
        return len(history)-1,B,v
    b0,B,v=evaluate()
    start=d.clock()
    seeds=candidates(B,v,x0)
    tpre=d.runtime(start)
    del B,v
    def polish(index,B,v,reg):
        x,_,candidate=images[index]
        H,b=linearization(B,v,x)
        return adjust(candidate,2,x,H,b,10,reg,.38)[0]
    def attempt(index,B,v,reg,label):
        refined=polish(index,B,v,reg)
        j,J,r=evaluate(refined,label)
        if history[j]['score']<history[index]['score']:return (j,J,r)
        return (index,B,v)
    first=[]
    for candidate in seeds:
        index,J,r=evaluate(candidate,'seed')
        best=attempt(index,J,r,.18,'polish1')
        first.append(best)
    first.sort(key=lambda z:history[z[0]]['score'])
    for index,J,r in first[:2]:
        j,B,v=attempt(index,J,r,.06,'polish2')
        attempt(j,B,v,1.1 if j==index else .025,'polish3')
    win=min(range(len(history)),key=lambda j:history[j]['score'])
    x,x16,candidate=images[win]
    P=np.zeros((len(history),33))
    R=np.zeros((len(history),3,3,3))
    for k,(_,_,model0) in enumerate(images):
        if model0 is not None:
            _,F,t=model0;P[k,:len(t)]=t;R[k,:len(F)]=np.array(F)
    return dict(x=x.reshape((8,)*3),x16=x16,s=waves[win],winner=win,theta=P,frame=R,
                 all_x=np.array([t[0] for t in images]),all_s=np.array(waves),
                 kinds=np.array([row['kind'] for row in history]),
                 score=np.array([row['score'] for row in history]),chi=np.array([row['chi'] for row in history]),
                 complexity=np.array([row['dof'] for row in history])),history,tpre
def pilot():
    t=d.clock()
    arm='S2'
    a,c=inv.build(arm)
    rng=np.random.default_rng(446)
    # Independent geometric unit test, unrelated to either eight-object batch.
    frame=Rotation.from_rotvec([.16,-.33,.44]).as_matrix()
    geom=('shell',[frame,frame],np.r_[pack([.4,-.65,.15],[2.8,2.3,2.1],1.55,2.6),
                                       pack([.5,-.62,.32],[1.68,1.18,1.10],0.,2.)])
    x,_,_=point(geom)
    job=inv.Raw(a,c,{'y':np.zeros((1,4,20,10),complex)},0,'empty',arm)
    B,v,s,err,cost=raw_wave(job,x)
    del B,v
    w=np.sqrt([u[2] for u in c])[:,:,None]
    job.y=s+(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))*h.SIG/w
    x0=inv.solve(job,limit=16)['x']
    print('pilot base',cost,d.runtime(t),d.rel(x0,x),flush=True)
    start=d.clock()
    result,hist,pre=estimate(job,x0,True)
    print('pilot speed',pre,d.runtime(start),d.rel(result['x'].ravel(),x),
            'winner',result['winner'],'all synthetic',np.round([d.rel(xi,x) for xi in result['all_x']],3),flush=True)
if __name__=='__main__':pilot()

