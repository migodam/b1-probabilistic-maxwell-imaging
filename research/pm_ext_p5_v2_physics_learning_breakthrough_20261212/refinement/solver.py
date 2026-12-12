"""Fine-grid accepted-state iteration. The measurement module has no references to any truth file."""
from prefix import *
from lm import boxqp,edge_indices
from lift import Lift
import platform
FIELD=24
def create_op(fraction,*,linear=False):
    assert 0<=fraction<=1
    if linear:assert fraction==1
    if fraction==0:return lambda x:conservative(x,.219)
    from cell.neural import load
    network=load(J/'cell/model.npz',linear=linear)
    if fraction==1:return network
    def op(x):
        a,b=conservative(x,.219),network(x)
        z=(1-fraction)*a.material+fraction*b.material
        return Lift(z,(1-fraction)*a.jac+fraction*b.jac,
                float(abs(mean12(z).ravel()-x.ravel()).max()))
    return op

class Fine:
    def __init__(self,feed,sigma,backend,lifting):
        self.y=feed;self.sigma=sigma
        self.model=models(24,False,backend)
        self.op=lifting
        self.cache=[None]*4
        self.audit=[]
        self.physics=0.
        self.linear=0.
        self.lifting=0.
        self.rhs=0
    def state(self,x):
        x=np.ascontiguousarray(x,dtype=float).ravel()
        assert 0.<=x.min() and x.max()<=5.5
        tic=clock()
        u=self.op(x)
        xf=u.material
        assert u.mean_err<1.e-11 and xf.min()>=-1.e-12 and xf.max()<=5.5+1.e-12
        xf=np.clip(xf,0.,5.5)
        self.lifting+=clock()-tic
        gamma=design()[0]
        out=[];pde=[];trace=[]
        tic=clock()
        for i,m in enumerate(self.model):
            prev=m.ledger['green_apply_rhs']
            s,_,buf,e=m.evaluate(xf.ravel(),jac=False,cache=self.cache[i])
            self.rhs+=m.ledger['green_apply_rhs']-prev
            if not np.isfinite(e) or e>1.e-5:raise ArithmeticError('field solve')
            sig=float(np.linalg.svd(s,compute_uv=False).max())
            assert sig<=1+1.e-6
            pde.append(float(e))
            self.cache[i]=buf
            out.append(s)
            trace.append([float(e),sig])
        self.physics+=clock()-tic
        rv=realblock(np.array([take_upper(coded(s,gamma[i])-self.y[i]) for i,s in enumerate(out)]))/S70
        self.audit.append(dict(error=max(pde),mass=float(u.mean_err),singular=max(y[1] for y in trace),
                               rhs=self.rhs,loss=float(rv@rv),freq=trace))
        state=State(x,rv,None,max(pde),len(self.audit),tuple(self.cache),xf)
        state.scattering=out
        state.lift=u
        return state
    def linearize(self,s):
        if s.jac is not None:return
        tic=clock();rows=[]
        for i,m in enumerate(self.model):
            _,net=coded(s.scattering[i],design()[0][i],derivative=True)
            cols=open_columns(m,s.records[i],s.lift)
            j=net@cols
            rows.append(np.concatenate((j.real,j.imag),axis=0)/S70)
        s.jac=np.vstack(rows)
        self.linear+=clock()-tic
def fit(s,sigma):
    return float(np.linalg.norm(s.r)/np.sqrt(NC)*S70/sigma)
def factored_step(s,k,sigma,backtrack,mode):
    """Linearized raw waves, Huber-like gradient IRLS and an independent displacement box."""
    eta=(sigma/S70)**2
    factor=1. if mode=='fixed' else (1.,.5+.5*eta,eta)[min(k,2)]
    damp=(1.8,.85,.85,.45,.3,.24,.18)[min(k,6)]*backtrack
    radius=min(1.6,1.6/np.sqrt(backtrack))
    smooth=2.4*factor
    return direction(s,4,damp,smooth,.13*factor,sigma,tv=2.,radius=radius)
def advance(engine,x,backend,trials,mode,points=(),verbose=False):
    """No recombination across states. Intermediate predictions are diagnostics, timed separately."""
    begin=clock()
    state=engine.state(x)
    cost0=clock()-begin
    records=[];predictions={};output={};all_x=[state.x.copy()]
    step=0;reject=0;extra=0.;qp=0.
    for t in range(1,trials+1):
        engine.linearize(state)
        v,stats=factored_step(state,step,engine.sigma,4.**min(reject,5),mode)
        qp+=stats['qp_s']
        scale=min(1.,stats['alpha']*.70) if reject else 1.
        cand=engine.state(np.clip(state.x+scale*v,0.,5.5))
        r0=float(state.r@state.r);r1=float(cand.r@cand.r)
        good=r1<(1.-1.e-11)*r0
        old=state
        if good:state=cand;step+=1;reject=0
        else:reject+=1
        records.append(dict(trial=t,step=step,scale=float(scale),loss=r1,before=r0,fit=fit(cand,engine.sigma),
          accept=bool(good),pde=cand.pde,baseline=fit(old,engine.sigma),elapsed=clock()-begin-extra,**stats))
        all_x.append(state.x.copy())
        if verbose:print('trial',t,good,'fit',round(fit(state,engine.sigma),4),'total',round(clock()-begin,3),flush=True)
        if t in points or t==trials:
            prefix=f'n{t}'
            tick=clock()
            arr,r=predict(state,engine,backend)
            output.update({prefix+'_'+key:val.copy() for key,val in arr.items()})
            predictions[prefix]=dict(**r,fit=fit(state,engine.sigma),raw_s=tick-begin-extra,accepted=step,
                pde=state.pde,peak=float(state.x.max()),physics_s=engine.physics,linear_s=engine.linear,
                mapping_s=engine.lifting,qp_s=qp,solver_rhs=engine.rhs)
            extra+=clock()-tick
        del old,cand
    output['fine_history']=np.array(all_x)
    return output,dict(steps=records,endpoints=predictions,map_initial_s=cost0,states=engine.audit,
                       seconds=clock()-begin,candidate_predictions_s=extra)
def setup(device):
    if device=='cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    if device=='mps':assert torch.backends.mps.is_available()
def system(device):
    return dict(platform=platform.platform(),torch=str(torch.__version__),numpy=np.__version__,backend=device,
        hardware=torch.cuda.get_device_name() if device=='cuda' else platform.processor(),os_load=float(os.getloadavg()[0]))
