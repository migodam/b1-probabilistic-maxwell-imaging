"""Port LM, actual-wave acceptance. All linearizations are on a single reciprocal state."""
from ports import *
from dataclasses import dataclass
from lift import conservative
from sensitivity import open_columns
from scipy.linalg.lapack import dposv
def edge_indices(n):
    grid=np.arange(n**3).reshape(n,n,n)
    lr=[np.moveaxis(grid,a,0) for a in range(3)]
    return np.hstack([m[:-1].ravel() for m in lr]),np.hstack([m[1:].ravel() for m in lr])
L,R=edge_indices(N)
def boxqp(H,b,x,hi=5.5,maxiter=16):
    """min 0.5 u'Hu - b'u on [0,hi], block principal pivot with feasible-line safeguard."""
    tick=clock()
    g=H@x-b
    d=H.diagonal()
    scale=1./np.maximum(d,1e-10)
    proj=x-g*scale
    free=(x>0)|(proj>0) if x.any() else np.ones(len(x),bool)
    upp=np.zeros(len(x),bool)
    best=x.copy()
    obj0=.5*x@(g-b)
    obj=obj0
    norm0=max(1.,np.linalg.norm(g,np.inf))
    hist=[]
    for k in range(maxiter):
        a=np.flatnonzero(free)
        z=hi*upp.astype(float)
        if len(a):
            rhs=b[a]-H[a]@z if upp.any() else b[a].copy()
            A=H[np.ix_(a,a)]
            _,sol,info=dposv(A.T,rhs,overwrite_a=1,overwrite_b=1)
            if info:raise ArithmeticError(f'non-positive LM system {info}')
            z[a]=sol
        grad=H@z-b
        v=np.clip(z,0,hi)
        gv=grad if np.array_equal(z,v) else H@v-b
        fv=.5*v@(gv-b)
        if fv<obj:
            best=v.copy()
            obj=fv
        active=z-scale*grad
        kkt=np.max(abs(v-np.clip(v-gv,0,hi)))
        hist.append((len(a),float(kkt)))
        if kkt<1e-7:break
        free=(active>0)&(active<hi)
        upp=active>=hi
        if k>=4 and hist[-1][0]==hist[-3][0] and abs(hist[-1][1]-hist[-3][1])<1e-12: break
    g=H@best-b
    if obj>=obj0-1e-11:
        p=np.clip(x-scale*g,0,hi)-x
        alpha=np.clip(-(g@p)/max(1e-25,p@(H@p)),0,1)
        best=x+alpha*p
        g=H@best-b
    kkt=float(np.max(abs(best-np.clip(best-g,0,hi))))
    return best,dict(pivots=k+1,kkt=kkt,free=int(((best>0)&(best<hi)).sum()),
                     pivot_s=clock()-tick,inner_stop='kkt' if kkt<1e-7 else 'cap_or_cycle')
@dataclass
class State:
    x:np.ndarray
    r:np.ndarray
    jac:np.ndarray
    pde:float
    evaluations:int
    records:tuple
    material:np.ndarray
class Engine:
    """The four public fit frequencies only. Never sees any held measurement."""
    def __init__(self,y,sigma,backend='cpu',slope=None):
        self.y=y
        self.sigma=float(sigma)
        self.slope=slope
        self.model=models(12 if slope is None else 24,False,backend)
        self.cache=[None]*4
        self.nfwd=0
        self.ngreen=0
        self.direct=0
        self.cpu_fallback=0
        self.audit=[]
        self.physics=0.
        self.tangent=0.
    def state(self,x,nb=4):
        x=np.ascontiguousarray(x,dtype=float).ravel()
        assert 0.<=x.min() and x.max()<=5.5
        r=[];jac=[];err=[];records=[]
        lift=None if self.slope is None else conservative(x,self.slope)
        mat=x.reshape(12,12,12) if lift is None else lift.material
        t=clock()
        for i,m in enumerate(self.model[:nb]):
            t0=clock()
            prev=m.ledger['green_apply_rhs']
            prev_d=m.ledger['lu_solves']
            prev_r=m.ledger['cpu_fallback_rhs']
            if not x.any() and lift is None:
                records.append(None)
                z=design()[1][i]
                j=empty()[i]
                e=0.
            else:
                s,ds,buf,e=m.evaluate(mat.ravel(),jac=False,cache=self.cache[i])
                if not np.isfinite(e) or e>1e-5:raise ArithmeticError('uncertified field')
                self.cache[i]=buf
                records.append(buf)
                self.nfwd+=1
                self.ngreen+=m.ledger['green_apply_rhs']-prev
                self.direct+=m.ledger['lu_solves']-prev_d
                self.cpu_fallback+=m.ledger['cpu_fallback_rhs']-prev_r
                self.physics+=clock()-t0
                t0=clock()
                z,net=coded(s,design()[0][i],derivative=True)
                cols=open_columns(m,buf,lift)
                jj=net@cols
                j=np.vstack((jj.real,jj.imag))/S70
                self.tangent+=clock()-t0
            r.append(take_upper(z-self.y[i]))
            jac.append(j);err.append(float(e))
        rv=realblock(np.array(r))/S70
        self.audit.append(dict(nb=nb,loss=float(rv@rv),res=float(np.linalg.norm(rv)/np.sqrt(len(rv))*S70/self.sigma),
                      peak=float(x.max()),pde=max(err),elapsed_s=clock()-t))
        return State(x,rv,np.vstack(jac),max(err),self.nfwd,tuple(records),mat)
def direction(st,bands,damp,smooth,mass,noise,prior=None,weight=0.,tv=0.,eq=0.,radius=0.):
    start=clock()
    x=st.x
    Jc=st.jac[:bands*480]
    r=st.r[:len(Jc)]
    if eq:
        # Contract only the largest measured combinations of a repeated code block.
        Jc=Jc.copy()
        r=r.copy()
        for j in range(2*bands):
            rows=slice(j*240,(j+1)*240)
            W=Jc[rows].reshape(24,10,-1)
            W-=eq*W.mean(0,keepdims=True)
            v=r[rows].reshape(24,10)
            v-=eq*v.mean(0,keepdims=True)
    G=Jc.T@Jc
    b=Jc.T@(Jc@x-r)
    w=smooth*(1+(tv*(x[L]-x[R]))**2)**(-.5)
    G[L,R]-=w
    G[R,L]-=w
    diag=np.bincount(L,w,minlength=NV)+np.bincount(R,w,minlength=NV)
    G.flat[::NV+1]+=diag+damp+mass+weight
    b+=damp*x
    if prior is not None:b+=weight*prior.ravel()
    if radius>0.:
        lo=np.maximum(0.,x-radius)
        hi=np.minimum(5.5,x+radius)
        shift,entry=boxqp(G,b-G@lo,x-lo,hi=hi-lo)
        u=lo+shift
    else:
        u,entry=boxqp(G,b,x)
    entry.update(max_step=float(np.max(abs(u-x))),radius=radius)
    step=u-x
    predicted=st.jac@step
    alpha=float(np.clip(-st.r@predicted/max(1e-26,predicted@predicted),0.,1.))
    entry.update(qp_s=clock()-start,damp=damp,bands=bands,direction_norm=float(np.linalg.norm(step)),
                 alpha=alpha,smooth=smooth,mass=mass,weight=float(np.mean(weight)))
    return step,entry
def readout(x,backend='cpu'):
    start=clock()
    g=design()[0]
    h1=[];fit=[];err=[]
    n=x.shape[0]
    for i,m in enumerate(models(n,True,backend)):
        s,_,_,e=m.evaluate(x.ravel())
        if not np.isfinite(e) or e>1.e-5:raise ArithmeticError('uncertified readout')
        if i<4:
            h1.append(held_probe_response(s,g[i]))
            fit.append(coded(s[:16,:16],g[i]))
        else:h2=coded(s[:16,:16],g[i])
        err.append(float(e))
    return dict(h1=np.array(h1),h2=h2,fit=np.asarray(fit)),dict(readout_s=clock()-start,readout_err=max(err))
