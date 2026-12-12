"""Projected Levenberg–Marquardt with optional exact soft-wave elimination.

No held wave is required even for the checks of reciprocal derivatives.
"""
from __future__ import annotations
from scipy.ndimage import zoom
from physical import *
from cie3d import solve_cie3d, PAPER_STAGES
import time, gc

ARMS=('Native','LM','Cayley','Port-Cayley','Soft-CIE','Port-CIE','FFT-CIE-I','FFT-air')
COARSE=FIT_MHZ[:5]
@dataclass(frozen=True)
class Settings:
    budget:float=210.
    coarse:int=14
    fine:int=28
    ridge:float=5e-5
    smooth:float=1e-3
    lzero:float=8.e-7
    sigma:float=.04
    initial_prox:float=.055
    gamma:float=1.
    beta:float=.6
    eta:float=.55
    soft:float=1.
    cg:int=10
    tries:int=3
    variant:str='full'
    trial_prox:float=.016
    dev_hold:int=0

class Limit(Exception):pass
def norm(x):return float(cp.linalg.norm(x))
def angle(a,b):
    arg=float(cp.vdot(a,b).real)/(norm(a)*norm(b)+1e-30)
    return float(np.degrees(np.arccos(np.clip(arg,-1,1))))
def metric(b,s,x,arm,opt,need_open=False):
    """Exact normal operator on measured complex channels; no rectangular fill-in."""
    if arm in ('Native','LM'):return None,{},None
    n=b.n**3
    R=s.R
    m=b.mask.T.astype('f')
    I=cp.eye(len(R),dtype='F')
    valid=m[:,:,None]*m[:,None,:]
    X=x.repeat(3)
    winv=1+(opt.gamma*X)**2 if 'Cayley' in arm else (1+opt.beta*X)**2
    cov=(R*winv)@R.conj().T/(n*opt.soft)
    rhs=cov[None,:,:]*valid
    def normalized(precision):
        raw=cp.linalg.inv(precision)
        raw=(raw+raw.swapaxes(1,2).conj())*.5*valid
        return raw*(cp.sum(m)/cp.trace(raw,axis1=1,axis2=2).real.sum())
    if arm.startswith('Port-'):
        coupling=(R*X)@b.H.astype('F').T
        strength=float(np.linalg.norm(host(coupling),ord=2))
        d=opt.eta/max(strength,.005*n)
        B=I[None,:,:]+(1j*d)*coupling[None,:,:]*valid
        physical=B@B.swapaxes(1,2).conj()
        P=normalized(physical+rhs)
        op=normalized(I[None,:,:]+rhs) if need_open else None
        return P,dict(d=d,port_bound=d*strength),op
    return normalized(I[None,:,:]+rhs),{},None

class Direction:
    def __init__(self,b,s,x,arm,opt,energy):
        self.b,self.s=b,s
        self.n=b.n
        self.w=np.float32(b.weight/energy)
        self.res=cp.where(b.mask,s.pred-b.data,0).astype('F')
        self.M,self.info,self.M_open=metric(b,s,x,arm,opt,True)
        self.vol=3*b.n**3
        self.E=s.E
        if arm.startswith('Port-') and opt.variant=='full':
            # Exact derivative of (J-XEv)/q(X); J=XE on the original manifold.
            c=-1j*opt.gamma if 'Cayley' in arm else opt.beta
            q=1+c*x.repeat(3)
            self.E=s.E-(1j*self.info['d'])*(self.res.T@b.H.astype('F'))/q
            self.info['dE']=norm(self.E-s.E)/max(norm(s.E),1e-20)
    def jv(self,u):
        return (self.s.R@(self.E*u.repeat(3)).T)*self.b.mask
    def jh(self,r,raw=False):
        a=r.conj()@(self.s.E if raw else self.E)
        return ((a*self.s.R).real.reshape(len(a),-1,3)).sum(axis=(0,2))*self.w
    def apply(self,r,mode='default'):
        M=self.M if mode=='default' else self.M_open
        return r if M is None else (M@r.T[:,:,None])[:,:,0].T
    def normal(self,p):
        return self.jh(self.apply(self.jv(p)))
def prior(x,n,opt,penalty):
    """Smooth bounded approximation to support size. All voxels can enter or leave."""
    z=x.reshape((n,)*3)
    g=z*(opt.ridge/n**3)
    for ax in range(3):
        lo=[slice(None)]*3;hi=lo.copy()
        lo[ax]=slice(0,-1);hi[ax]=slice(1,None)
        v=(z[tuple(hi)]-z[tuple(lo)])*(opt.smooth/n**3)
        g[tuple(lo)]-=v
        g[tuple(hi)]+=v
    if not penalty:return g.ravel()
    if penalty=='none':return 0.,cp.zeros_like(x)
    cost=.5*cp.vdot(g,z).real
    if penalty=='sparse':
        cost+=opt.lzero*cp.sum(z/(opt.sigma+z))
        g+=(opt.lzero*opt.sigma)/(opt.sigma+z)**2
    return float(cost),g.ravel()
def prox(x,t):
    if not t:return x
    return cp.maximum(0,x-t*t/cp.maximum(x,t))
def cg(op,rhs,steps):
    v=cp.zeros_like(rhs)
    r=rhs.copy();p=r.copy()
    rr=initial=float(power(r))
    if initial<1e-26:return v,0,0.
    for k in range(steps):
        q=op(p)
        den=float(cp.vdot(p,q).real)
        if not den>0:raise ArithmeticError('indefinite damped normal')
        v+=p*(rr/den)
        r-=q*(rr/den)
        rr2=float(power(r))
        if rr2<=.01*initial:break
        p=r+(rr2/rr)*p
        rr=rr2
    return v,k+1,float((rr2/initial)**.5)
def states_audit(blocks,x,penalty,opt,check,linear=True):
    idx=active(x); energy=sum(b.size for b in blocks)
    states=[];c=0.;rs=[];waves=[]
    start=clock()
    for b in blocks:
        check()
        s=b.audit(x,idx,linear)
        r=(s.pred-b.data)[b.ix]
        c+=float(power(r))*b.weight
        states.append(s)
        rs.append(s.res.tolist())
        waves.append(host(s.pred[b.ix])*b.scale)
    data=float(np.sqrt(c/energy))
    if not np.isfinite(data):raise ArithmeticError('nonfinite training field')
    reg,reggrad=prior(x,blocks[0].n,opt,penalty)
    sync()
    meta=dict(fit=data,objective=.5*data**2+reg,prior=reg,nonzero=len(idx),
              kind=states[0].kind,resmax=max(max(r) for r in rs),
              reciprocal_max=max(s.reciprocal for s in states) if linear else None,
              audit_seconds=clock()-start)
    return Obj(states=states,reggrad=reggrad,energy=energy,residuals=rs,
               waves=np.concatenate(waves),info=meta)
def linearize(blocks,st,x,arm,opt):
    n=blocks[0].n
    t=clock()
    rows=[Direction(b,s,x,arm,opt,st.energy) for b,s in zip(blocks,st.states)]
    direct=sum(l.jh(l.res,True) for l in rows)
    soft=sum(l.jh(l.apply(l.res)) for l in rows)
    info={'angle_native':angle(soft,direct)}
    if arm.startswith('Port-'):
        zero=sum(l.jh(l.apply(l.res,'open'),True) for l in rows)
        info.update(angle_open=angle(soft,zero),relative_change_open=norm(soft-zero)/max(norm(zero),1e-20),
                    port_bounds=[l.info['port_bound'] for l in rows],d=[l.info['d'] for l in rows],
                    dE=[l.info.get('dE',0.) for l in rows])
    grad=soft+st.reggrad
    free=((x>0)|(grad<0))&((x<7)|(grad>0))
    rhs=-grad*free
    def normal(p):
        return (prior(p,n,opt,None)+sum(l.normal(p) for l in rows))*free
    info.update(free=int(cp.count_nonzero(free)),grad_norm=norm(rhs),lin_seconds=clock()-t)
    return rhs,normal,info

class Run:
    def __init__(self,target,arm,opt):
        assert target in TARGETS and arm in ARMS
        sync();self.t0=clock();self.cpu=time.process_time()
        self.target=target;self.arm=arm;self.opt=opt
        self.start_air=np.zeros((24,)*3,'f')
        self.history=[];self.proposals=[];self.coarse=[];self.residuals=[]
        self.best=dict(objective=.5,fit=1.,wall=0.,id=-1)
        self.material=self.start_air.copy()
        self.fit_wave=np.zeros(len(fit_packet(target)[0]),complex)
        self.stats={}
        self.cv=[]
    def wall(self):return clock()-self.t0
    def check(self,deadline=None):
        if self.wall()>=(self.opt.budget if deadline is None else deadline):raise Limit
    def event(self,n,tag,**data):
        sync()
        record=dict(n=n,event=tag,wall=self.wall(),**data)
        self.history.append(record)
        compact={k:round(v,6) if isinstance(v,float) else v for k,v in record.items()
                 if k in ('n','event','wall','fit','objective','nonzero','kind','accepted','step','reason',
                          'audit_seconds','angle_open','free','aux','coefficient_rms')}
        print(json.dumps(compact,default=lambda obj:obj.item()),flush=True)
        return record
    def prep(self,n,tones):
        start=clock()
        b=train(self.target,n,tones)
        sync();self.event(n,'prepare',seconds=clock()-start,tones=list(tones))
        return b
    def audit(self,blocks,x,prev,tag,penalty,deadline,linear,**data):
        n=blocks[0].n
        proposals=self.coarse if n==12 else self.proposals
        i=len(proposals);proposals.append(host(x).reshape((n,)*3))
        try:
            st=states_audit(blocks,x,penalty,self.opt,lambda:self.check(deadline),linear)
        except (ArithmeticError,Limit) as exc:
            self.event(n,tag,id=i,accepted=False,reason='audit_limit' if isinstance(exc,Limit) else str(exc),**data)
            if isinstance(exc,Limit):raise
            return None
        eligible=self.wall()<deadline
        accepted=eligible and (prev is None or st.info['objective']<prev.info['objective'])
        entry=self.event(n,tag,id=i,accepted=accepted,eligible=eligible,**st.info,**data)
        self.residuals.append(dict(n=n,id=i,original=st.residuals))
        if entry['wall']>=deadline:
            entry.update(eligible=False,accepted=False)
            raise Limit
        if n==24 and len(blocks)==len(FIT_MHZ)-self.opt.dev_hold and entry['objective']<self.best['objective']:
            self.best=entry.copy();self.material=proposals[-1];self.fit_wave=st.waves
        return st if accepted else None
    def save_counts(self,b):
        self.stats[str(b[0].n)]={str(l.f):{**l.green.calls,**l.green.fft.calls} for l in b}
    def lm(self,b,x,arm,steps,deadline):
        opt=self.opt
        penalty='native' if arm=='Native' else 'sparse'
        n=b[0].n
        try:
            state=self.audit(b,x,None,'start',penalty,deadline,True)
            if state is None:return x,'initial_failure'
            damping=None
            for step in range(1,steps+1):
                self.check(deadline)
                rhs,normal,info=linearize(b,state,x,arm,opt)
                rr=float(power(rhs))
                if rr<1e-24:return x,'stationary'
                if damping is None:
                    damping=.05*max(float(cp.vdot(rhs,normal(rhs)))/rr,1.192e-7)
                self.event(n,'direction',step=step,**info)
                accepted=False
                for trial in range(opt.tries):
                    self.check(deadline)
                    t=clock()
                    delta,it,re=cg(lambda p:normal(p)+damping*p,rhs,opt.cg)
                    candidate=cp.clip(x+delta,0,7)
                    if penalty=='sparse':candidate=prox(candidate,opt.trial_prox/(1+trial))
                    sync();cg_seconds=clock()-t
                    new=self.audit(b,candidate,state,'trial',penalty,deadline,True,
                                   step=step,attempt=trial,damping=damping,cg=it,cg_rel=re,cg_seconds=cg_seconds)
                    if new is not None:
                        x=candidate; state=new; damping*=.5;accepted=True;break
                    damping*=4
                del normal
                if not accepted:return x,'no_decrease'
            return x,'steps'
        except Limit:return x,'limit'
        finally:self.save_counts(b)
    def optimize(self):
        opt=self.opt
        if self.arm=='FFT-air':
            b=self.prep(24,FIT_MHZ)
            stop=self.classic(b,cp.zeros(24**3,'f'))
            self.event(24,'stop',reason=stop)
            return stop
        b=self.prep(12,COARSE)
        x,stop=self.lm(b,cp.zeros(12**3,'f'),'Native',opt.coarse,min(45.,opt.budget*.5))
        self.event(12,'stop',reason=stop)
        del b
        x=cp.asarray(zoom(host(x).reshape((12,)*3),2,order=1)).ravel()
        if self.arm!='Native':x=prox(x,opt.initial_prox)
        b=self.prep(24,FIT_MHZ)
        if self.arm=='FFT-CIE-I':stop=self.classic(b,x)
        else:_,stop=self.lm(b[:len(FIT_MHZ)-opt.dev_hold],x,self.arm,opt.fine,opt.budget)
        if opt.dev_hold:
            for e in self.history:
                if e['n']==24 and e.get('accepted'):
                    z=cp.asarray(self.proposals[e['id']].ravel())
                    check=states_audit(b[-opt.dev_hold:],z,'sparse',opt,lambda:None,False)
                    self.cv.append(dict(id=e['id'],fit=e['fit'],validation=check.info['fit'],size=e['nonzero'],
                                        residual=check.info['resmax']))
                    print('dev_hold',self.cv[-1])
        self.event(24,'stop',reason=stop)
        return stop
    def finish(self,path,stop):
        sync()
        wall,cpu=self.wall(),time.process_time()-self.cpu
        np.savez_compressed(path/'sealed.npz',chi=self.material,fit_wave=self.fit_wave,
                  proposals=np.asarray(self.proposals),coarse=np.asarray(self.coarse))
        if hasattr(self,'aux'):np.savez_compressed(path/'aux.npz',chi=self.aux)
        save_json(path/'residuals.json',self.residuals)
        obj=dict(target=self.target,arm=self.arm,options=vars(self.opt),wall=wall,cpu=cpu,stop=stop,best=self.best,
                 stats=self.stats,history=self.history,dev=self.cv)
        save_json(path/'receipt.json',obj)
        print('sealed',self.target,self.arm,wall,self.best['fit'],flush=True)


    def classic(self,b,x):
        """Same warm start. The Zhong–Xu alternating equations are run unmodified."""
        raw=(self.arm=='FFT-air')
        prior_mode='none' if raw else 'sparse'
        opt=self.opt
        last=self.audit(b,x,None,'start',prior_mode,opt.budget,not raw)
        init_currents={} if raw else {l.f:(s.E*x.repeat(3)).T for l,s in zip(b,last.states)}
        blocks=[v.block() for v in b]
        raw_aux=[]
        def candidate(chi,info):
            nonlocal last
            step=info['step'];stage=info['stage']
            raw_aux.append(host(chi.real).reshape((24,)*3))
            self.event(24,'auxiliary',step=step,stage=stage,coefficient_rms=info['coefficient_rms'],
                       aux=info['auxiliary_training_term']+info['auxiliary_state_term'])
            if raw:
                if step not in (1,5) and step%10 and info['stage_step']!=1:return
            elif step not in (1,2,5) and step%5 and info['stage_step']!=1:return
            if self.wall()>=opt.budget:return
            x=chi.real if raw else prox(chi.real,opt.trial_prox)
            # No alternative material fitted outside the physical acceptance rule.
            try:st=self.audit(b,x,last,'trial',prior_mode,opt.budget,False,step=step,stage=stage)
            except Limit:return
            if st is not None:last=st
        remaining=opt.budget-self.wall()
        if remaining<=0:return 'limit'
        # The original API exposes initial material only. For the continuation control
        # set initial Fourier coefficients once. The alternating iterations remain intact.
        import cie3d
        expand=cie3d._Frequency.expand
        def warm(freq,fourier,previous):
            expand(freq,fourier,previous)
            if previous is None and not raw:
                freq.coeff=fourier.adjoint(init_currents[freq.block.label])
        try:
            if not raw:cie3d._Frequency.expand=warm
            ans=solve_cie3d(blocks,(24,)*3,xp=cp,initial=x,bounds=((0.,7.),(0.,0.)),
                           stages=PAPER_STAGES,wall_seconds=remaining,host_coefficients=False,
                           on_iterate=candidate,return_currents=False,dtype=np.complex64)
        finally:cie3d._Frequency.expand=expand
        self.aux=np.asarray(raw_aux)
        self.stats['classic']={k:v for k,v in ans.items() if k not in ('contrast','auxiliary_currents')}
        self.save_counts(b)
        return ans['stop']

