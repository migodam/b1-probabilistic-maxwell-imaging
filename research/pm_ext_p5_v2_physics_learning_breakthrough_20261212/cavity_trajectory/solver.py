"""Real, thermally normalized coded residuals. Use completed same-grid accepted transitions only."""
from runtime import *

def coordinate_guide(m,c,source):
    t=clock()
    info={}
    weights=np.empty(0)
    if source=='D':
        sampled=map_coordinates(m.reshape(6,6,6),COORD,order=1,mode='nearest',prefilter=False)
        scale=1.
        neural_s=0.
    else:
        tfit=clock()
        net=ImplicitPrior(6,4.,'cpu')
        assert net.nparams==3745 and net.steps==64 and net.width==48 and net.seed==5121264
        net.prox(m,c)
        sampled=net.sample(XYZ).cpu().numpy().astype(float)
        neural_s=clock()-tfit
        info.update(**net.last)
        weights=np.concatenate([a.numpy().reshape(-1) for a in net.fitted])
        scale=float(net.scale)
    raw=np.clip(sampled.ravel(),0.,4.)
    h=project(raw[GROUP],m).ravel()[REV]
    cache=dict(field_weights=weights,field_scale=scale,fit_diag=c)
    info.update(neural_s=neural_s,guide_rms=rms(h-full(m)),raw_bias_rms=rms(avg(raw)-m),
                projection_rms=rms(h-raw),guide_s=clock()-t)
    return raw,h,cache,info

def weight_rows(J,r,errors,active):
    """Left multiply by the exact inverse square root on a rank <= 8 subspace."""
    tic=clock()
    k=len(errors)
    U=np.empty((len(r),0));scale=s=np.empty(0)
    if active and k:
        E=np.column_stack(errors)/np.sqrt(k)
        U,s,_=np.linalg.svd(E,full_matrices=False)
        scale=1./np.sqrt(1.+s*s)-1.
    def transform(y):
        if not scale.size:return y
        return y+U@((scale if y.ndim==1 else scale[:,None])*(U.T@y))
    Jw=transform(J)
    rw=transform(r)
    leverage=1.-1./(1.+s*s)
    info=dict(history=k,rank_used=int((leverage>1.e-10).sum()),weight_used=bool(len(s)),
           df_reduction=float(leverage.sum()),max_remainder_scale=float(s.max(initial=0.)),
           raw_sse_at_step=float(r@r),weighted_sse_at_step=float(rw@rw),metric_s=clock()-tic)
    return Jw,rw,transform,info

def joint_box(m,u,J,r,h,penalty,damp):
    """Observation-space semismooth Newton for free child contrasts in the original box."""
    tic=clock()
    cells=GROUP[(m>0.)&(m<4.)].ravel()
    a=np.ascontiguousarray(J[:,cells])
    base=u[cells]
    tau=penalty+damp
    target=(penalty*h[cells]+damp*base)/tau
    c=r-a@base
    def evaluate(p):
        z=target-a.T@p/tau
        q=np.clip(z,0.,4.)
        g=p-c-a@q
        return q,g,float(.5*p@p-c@p+tau*(z-.5*q)@q)
    def newton(mask,g):
        M=a[:,mask]
        K=M@M.T/tau
        K.flat[::len(r)+1]+=1.
        return cho_solve(cho_factor(K,lower=True,check_finite=False),-g,check_finite=False)
    p=newton(slice(None),-(r+a@(target-base)))
    q,g,val=evaluate(p)
    tries=0
    for it in range(60):
        if np.max(np.abs(g))<2.e-9:break
        v=newton((q>0.)&(q<4.),g)
        descent=float(g@v)
        alpha=1.
        for ls in range(26):
            test=p+alpha*v
            qt,gt,vt=evaluate(test)
            tries+=1
            if vt<=val+1.e-4*alpha*descent+1.e-12 or np.linalg.norm(gt)<1.e-9:
                p,q,g,val=test,qt,gt,vt
                break
            alpha*=.5
        else:break
    y=u.copy();y[cells]=q
    grad=a.T@(r+a@(q-base))+tau*(q-target)
    kkt=float(abs(np.clip(q-grad/tau,0.,4.)-q).max(initial=0.))
    return y,dict(newton=it+1,line_search=tries,dual=float(abs(g).max()),kkt=kkt,
            mass_error=0.,detail_qp_s=clock()-tic,detail_size=len(cells),penalty=penalty,damp=damp)

class Contrast(Solver):
    def __init__(self,y,gamma,code,setup,begin=None):
        super().__init__(y,gamma,setup,begin)
        self.code=code
        self.cache={}
        self.info=dict(guide_s=0.,neural_s=0.,filter_s=0.,whitening_s=0.)
        self.packets=[]
        self.accepted=None
        self.pending=None
        self.errors=[]
        self.predictions=[]
        self.quest=[]
    def sync_history(self):
        # The inherited anchor sets the accept bit *after* evaluate returns.
        child=self.pending
        self.pending=None
        if child is None or not child['trace']['accepted']:return
        parent=self.accepted
        if parent is not None:
            lin=parent['J']@(child['u']-parent['u'])
            e=child['r']-parent['r']-lin
            self.errors.append(e)
            self.predictions.append(lin)
            child['trace'].update(transition=len(self.errors),remainder_norm=np.linalg.norm(e),
                                 secant_norm=np.linalg.norm(lin))
        self.accepted=child
    def evaluate(self,u,n,stage):
        self.sync_history()
        t=clock()
        s,ds,rec=state(model(n),u)
        y,dy=load(s,ACTIVE[4],self.gamma,ds)
        waves=self.waves[int(n==12)]
        r=waves.residual(y)
        J=waves.jacobian(dy)
        cJ=J[:,IND].reshape(len(r),216,8).sum(2) if n==12 else J
        sse=float(r@r)
        stamp=self.charged()
        self.trace.append(dict(**rec,stage=stage,n=n,charged_s=stamp,sse=sse,
                         fit_rms=rms(upper(y-self.y)),physics_s=clock()-t,late=stamp>self.deadline,accepted=False))
        self.materials.append(u.copy())
        self.packets.append(upper(y))
        rec=dict(r=r,J=J,cJ=cJ,sse=sse,y=y,u=u,trace=self.trace[-1],S=s)
        if n==12:self.pending=rec
        return rec
    def polish(self,m,p0,source,penalty,amplitude,white):
        self.sync_history()
        assert self.accepted is p0
        self.info['anchor_steps']=len(self.errors)
        self.guide=self.raw=full(m)
        self.cache=dict(chi_diag=(p0['cJ']**2).sum(0))
        if source=='C0':
            self.stop='mean_schedule'
            return p0
        if not self.free():return p0
        assert white==(source in ('B','D')) and penalty==8. and amplitude==1.
        t=clock()
        self.raw,self.guide,extra,info=coordinate_guide(m,self.cache['chi_diag'],source)
        self.cache.update(extra)
        self.info.update(info)
        assert np.max(abs(avg(self.guide)-m))<1.e-9
        self.info['guide_s']=clock()-t
        p=p0
        for k,damp in enumerate((8.,2.,.5)):
            if not self.free():break
            assert self.accepted is p
            Jw,rw,transform,hist=weight_rows(p['J'],p['r'],self.errors,white)
            self.info['whitening_s']+=hist['metric_s']
            if not k:self.info['base_weighted_sse']=float(rw@rw)
            self.info['weighted_sse']=float(rw@rw)
            fn=quadratic if source=='N' else joint_box
            y,a=fn(m,p['u'],Jw,rw,self.guide,penalty,damp)
            self.quest.append(y.copy())
            delta=y-p['u']
            self.qp.append(dict(stage='details',iteration=k,qp_s=a['detail_qp_s'],
                    mean_direction=np.linalg.norm(avg(delta)),**hist,**a))
            if a['kkt']>1.e-5:
                self.stop='quadratic_kkt';break
            if np.linalg.norm(delta)<1.e-6:
                self.stop='small_step';break
            pred=p['J']@delta
            alpha=min(1.,.8/max(1.e-20,np.max(abs(delta))),float(-p['r']@pred/max(1.e-20,pred@pred)))
            self.qp[-1]['candidate_alpha']=float(alpha)
            if alpha<1.e-4:
                self.stop='non_descent_linearized';break
            done=False
            for trial in range(2):
                if not self.free():break
                v=np.clip(p['u']+alpha*delta,0.,4.)
                if source=='N':assert np.max(abs(avg(v)-m))<1.e-9
                q=self.evaluate(v,12,'details')
                qw=transform(q['r'])
                before=p['sse']+penalty*np.sum((p['u']-self.guide)**2)
                after=q['sse']+penalty*np.sum((v-self.guide)**2)
                stamp=self.charged()
                ok=stamp<=self.deadline and q['sse']<p['sse'] and after<before
                q['trace'].update(iteration=k,attempt=trial,alpha=alpha,before=float(before),after=float(after),
                   accepted=bool(ok),linear_sse=float(np.linalg.norm(p['r']+alpha*pred)**2),
                   weighted_sse=float(qw@qw),charged_s=stamp,late=stamp>self.deadline)
                self.sync_history()
                if ok:
                    p=q;done=True
                    self.info['weighted_sse']=float(qw@qw)
                    break
                alpha*=.25
            if not done:
                if not self.stop:self.stop='no_measured_descent'
                break
        if not self.stop:self.stop='detail_schedule'
        return p
