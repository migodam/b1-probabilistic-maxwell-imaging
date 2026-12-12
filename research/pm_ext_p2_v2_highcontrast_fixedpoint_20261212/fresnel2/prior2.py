"""A PP-calibrated material envelope and a source-dispersion trust metric.

Use unmodified integrated VIE and unmodified soft-wave Schur derivatives.
All original physical checks run on the same reciprocal 36 modes plus 81
transmit fields for linearization. Development holds out full transmitters.
"""
from probe import *
import dataclasses

@dataclass(frozen=True)
class Opt(Settings):
    amplitude: float = 1.
    tv: float = .05
    angular: float = 3.
    tv_width: float = .07
    seed_steps: int = 3
    pilot: bool = False

def grouping(k):
    az=k[:,1]//40
    po=(k[:,2]-30)//15
    return (az+po)%9

def partition(b,dev):
    mask=host(b.mask).copy()
    tx=np.unique(b.k[:,1:3],axis=0)
    group=grouping(np.column_stack((np.zeros(len(tx),int),tx)))
    assert np.array_equal(np.bincount(group),np.full(9,9))
    b.gp=cp.asarray(np.eye(9,dtype='f')[group].T)
    # Two disjoint Latin diagonals. Every azimuth and polar angle occurs twice.
    sel=np.isin(group,(1,5)) if dev else np.zeros(len(group),bool)
    held=mask & sel[None,:]
    mask=mask & ~sel[None,:]
    b.monitor=cp.asarray(held)
    b.mask=cp.asarray(mask)
    ids=grouping(b.k)
    keep=~np.isin(ids,(1,5)) if dev else np.ones(len(ids),bool)
    valid=cp.asarray(keep)
    b.ix=tuple(v[valid] for v in b.ix)
    assert int(b.mask.sum())==int(keep.sum())
    b.size=float(np.linalg.norm(b.observed[keep])**2*b.cal.fit_weight**2)
    b.msize=float(np.linalg.norm(b.observed[~keep])**2*b.cal.fit_weight**2)
    return b

def tv_terms(x,width,xp):
    n=round(len(x)**(1/3))
    z=x.reshape((n,)*3)
    terms=[];value=0.
    for i in range(3):
        a=[slice(None)]*3;b=a.copy()
        a[i]=slice(0,-1);b[i]=slice(1,None)
        a,b=tuple(a),tuple(b)
        d=z[a]-z[b]
        r=xp.sqrt(d*d+width**2)
        value+=xp.sum(r-width)
        terms.append((a,b,1./r))
    def apply(y):
        u=y.reshape((n,)*3)
        g=xp.zeros_like(u)
        for a,b,weight in terms:
            force=(u[a]-u[b])*weight
            g[a]+=force;g[b]-=force
        return g.ravel()
    return float(value),apply

def source_diagonal(rows,cap,buckets):
    g=cp.zeros((9,rows[0].n**3),'f')
    for k in rows:
        p=k.res.conj().T@k.s.R
        individual=(p*k.s.E).real.reshape(len(p),-1,3).sum(axis=2)*k.w
        g+=k.b.gp@individual
    # For the probe itself, the omitted groups have no weight.
    if buckets==7:g=g[[0,2,3,4,6,7,8]]
    spread=cp.std(g,axis=0)*np.sqrt(float(buckets))
    return spread/cap,cp.sum(g,axis=0)

def basis(x0,x):
    p=profile(x)
    scale=p['weighted_quantile'][3]*min(1.,float(x0.sum())/p['mass'])
    return scale,p

class Adaptive(Run):
    def prep(self,n,tones):
        b=super().prep(n,tones)
        for l in b:partition(l,self.opt.pilot)
        return b
    def validation(self,st,blocks):
        err=sum(float(power((s.pred-b.data)[b.monitor]))*b.weight for s,b in zip(st.states,blocks))
        return float(np.sqrt(err/sum(b.msize for b in blocks)))
    def audit(self,blocks,x,prev,tag,penalty,deadline,linear,**data):
        if not getattr(self,'inversion',False):
            st=super().audit(blocks,x,prev,tag,penalty,deadline,linear,**data)
            if blocks[0].n==24:
                e=self.history[-1];e['phase']='seed'
                if self.opt.pilot and st is not None:e['validation']=self.validation(st,blocks)
            return st
        index=len(self.proposals)
        self.proposals.append(host(x).reshape((24,)*3))
        try:
            st=states_audit(blocks,x,'sparse',self.opt,lambda:self.check(deadline),True)
        except (ArithmeticError,Limit) as ex:
            self.event(24,tag,phase='bounded',id=index,accepted=False,eligible=False,
                       reason='audit_limit' if isinstance(ex,Limit) else str(ex),**data)
            if isinstance(ex,Limit):raise
            return None
        val,operator=tv_terms(x,self.width,cp)
        st.tv_op=operator
        st.reggrad+=self.coefficient*operator(x)
        a=st.info
        a.update(tv_energy=val,prior=a['prior']+self.coefficient*val,cap=self.cap,
                 peak=float(x.max()),mass=float(x.sum()),at_cap=int((x>=.999*self.cap).sum()))
        a.update(objective=.5*a['fit']**2+a['prior'])
        if self.opt.pilot:a['validation']=self.validation(st,blocks)
        accepted=prev is None or a['objective']<prev.info['objective']
        e=self.event(24,tag,phase='bounded',id=index,accepted=accepted,eligible=True,**a,**data)
        self.residuals.append(dict(n=24,id=index,original=st.residuals))
        if e['wall']>=deadline:
            e.update(accepted=False,eligible=False)
            raise Limit
        if e['objective']<self.best['objective']:
            self.best=e.copy()
            self.material=self.proposals[-1]
            self.fit_wave=st.waves
        return st if accepted else None

    def direction(self,blocks,st,x):
        tic=clock()
        opt=self.opt
        rows=[Direction(b,s,x,self.arm,opt,st.energy) for b,s in zip(blocks,st.states)]
        direct=sum(k.jh(k.res,True) for k in rows)
        soft=sum(k.jh(k.apply(k.res)) for k in rows)
        info=dict(angle_native=angle(soft,direct))
        if self.arm.startswith('Port-'):
            op=sum(k.jh(k.apply(k.res,'open'),True) for k in rows)
            info.update(angle_open=angle(soft,op),relative_change_open=norm(soft-op)/max(norm(op),1e-20),
                        port_bound=max(k.info['port_bound'] for k in rows),
                        E_change=max(k.info['dE'] for k in rows))
        # Use the same physical derivative for the source metric in every method.
        spread,back=source_diagonal(rows,self.base,7 if opt.pilot else 9)
        check=norm(back-direct)/max(norm(direct),1e-20)
        if check>1e-4:raise ArithmeticError('source sum inconsistent: '+str(check))
        grad=soft+st.reggrad
        free=((x>0)|(grad<0))&((x<self.cap)|(grad>0))
        rhs=-grad*free
        spread*=opt.angular
        def apply(p):
            reg=prior(p,24,opt,None)+self.coefficient*st.tv_op(p)+spread*p
            return (reg+sum(k.normal(p) for k in rows))*free
        info.update(free=int(cp.count_nonzero(free)),grad_norm=norm(rhs),source_gradient_rel=check,
                    source_metric_max=float(spread.max()),source_metric_rms=norm(spread)/np.sqrt(len(x)),
                    lin_seconds=clock()-tic)
        return rhs,apply,info

    def lm(self,b,x,arm,steps,deadline):
        if b[0].n==12:return super().lm(b,x,arm,steps,deadline)
        opt=self.opt
        x0=x.copy()
        seed,reason=super().lm(b,x,'LM',opt.seed_steps,deadline)
        self.inversion=True
        # The unconstrained calibration pass does not enter the final candidate set.
        self.best=dict(objective=.5,fit=1.,wall=0.,id=-1)
        self.material=self.start_air.copy()
        self.fit_wave=np.zeros_like(self.fit_wave)
        try:
            self.check(deadline)
            self.base,props=basis(x0,seed)
            if self.base<1e-4:raise ArithmeticError('degenerate PP calibration')
            self.cap=min(7.,self.base*opt.amplitude) if opt.amplitude>0 else 7.
            self.width=opt.tv_width*self.base
            val,_=tv_terms(seed,self.width,cp)
            fc=[e['fit'] for e in self.history if e['n']==12 and e.get('accepted')][-1]
            self.coefficient=.5*opt.tv*fc**2/max(val,1e-10)
            self.event(24,'envelope',phase='bounded',coarse_error=fc,warm_mass=float(x0.sum()),
                       seed_properties=props,base=self.base,cap=self.cap,tv_seed=val,
                       tv_width=self.width,tv_scale=self.coefficient,seed_stop=reason)
            x=cp.minimum(seed,self.cap)
            state=self.audit(b,x,None,'start','sparse',deadline,True,step=0)
            if state is None:return x,'initial_failure'
            damping=None
            for step in range(1,steps+1):
                self.check(deadline)
                rhs,normal,info=self.direction(b,state,x)
                rr=float(power(rhs))
                if rr<1e-24:return x,'stationary'
                if damping is None:
                    damping=.05*max(float(cp.vdot(rhs,normal(rhs)))/rr,1.192e-7)
                self.event(24,'direction',phase='bounded',step=step,**info)
                accepted=False
                for trial in range(opt.tries):
                    self.check(deadline)
                    t=clock()
                    delta,it,re=cg(lambda p:normal(p)+damping*p,rhs,opt.cg)
                    candidate=cp.minimum(self.cap,prox(cp.maximum(0,x+delta),opt.trial_prox/(1+trial)))
                    sync();cg_seconds=clock()-t
                    new=self.audit(b,candidate,state,'trial','sparse',deadline,True,
                                   step=step,attempt=trial,damping=damping,cg=it,cg_rel=re,cg_seconds=cg_seconds)
                    if new is not None:
                        x=candidate;state=new;damping*=.5;accepted=True;break
                    damping*=4
                del normal
                if not accepted:return x,'no_decrease'
            return x,'steps'
        except Limit:return x,'limit'
        finally:self.save_counts(b)
