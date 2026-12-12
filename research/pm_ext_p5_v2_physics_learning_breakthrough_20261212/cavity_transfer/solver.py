"""Full seven-dimensional masked child update with trace-matched port guidance."""
from runtime import *
from metric import TransferPrior

def coordinate_guide(m,c,source,J):
    t=clock()
    info={}
    path={}
    weights=np.empty(0)
    if source=='D':
        sampled=map_coordinates(m.reshape(6,6,6),COORD,order=1,mode='nearest',prefilter=False)
        scale=1.
        neural_s=0.
    else:
        tfit=clock()
        net=(ImplicitPrior if source=='N' else TransferPrior)(6,4.,'cpu')
        assert net.nparams==3745 and net.steps==64 and net.width==48 and net.seed==5121264
        if source=='N':net.prox(m,c)
        else:
            net.fit(m,c,J,source)
            path=net.path
        sampled=net.sample(XYZ).cpu().numpy().astype(float)
        neural_s=clock()-tfit
        info.update(**net.last)
        weights=np.concatenate([a.numpy().reshape(-1) for a in net.fitted])
        scale=float(net.scale)
    raw=np.clip(sampled.ravel(),0.,4.)
    h=project(raw[GROUP],m).ravel()[REV]
    cache=dict(field_weights=weights,field_scale=scale,fit_diag=c,**path)
    info.update(neural_s=neural_s,guide_rms=rms(h-full(m)),raw_bias_rms=rms(avg(raw)-m),
                projection_rms=rms(h-raw),guide_s=clock()-t)
    return raw,h,cache,info

# Rows are child cells in z-fastest order. The signs have squared norm eight.
AXIS=2.*np.indices((2,2,2)).reshape(3,8).T-1.
MIXED=np.column_stack((AXIS[:,0]*AXIS[:,1],AXIS[:,0]*AXIS[:,2],
                       AXIS[:,1]*AXIS[:,2],np.prod(AXIS,axis=1)))
WALSH=np.column_stack((np.ones(8),AXIS,MIXED))
assert np.array_equal(WALSH.T@WALSH,8.*np.eye(8))

def first(u):
    return (np.asarray(u).ravel()[GROUP]@AXIS)/8.

class Contrast(Solver):
    def __init__(self,y,gamma,code,setup,begin=None):
        super().__init__(y,gamma,setup,begin)
        self.code=code
        self.cache={}
        self.info=dict(guide_s=0.,neural_s=0.)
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
    def polish(self,m,p0,source,penalty,amplitude,dipole):
        self.sync_history()
        assert self.accepted is p0
        self.info['anchor_steps']=len(self.errors)
        self.guide=self.raw=full(m)
        self.cache=dict(chi_diag=(p0['cJ']**2).sum(0))
        if source=='C0':
            self.stop='mean_schedule'
            return p0
        if not self.free():return p0
        assert not dipole and source in ('N','B','I','D') and penalty==8. and amplitude==1.
        t=clock()
        self.raw,self.guide,extra,info=coordinate_guide(m,self.cache['chi_diag'],source,p0['J'])
        self.cache.update(extra)
        self.info.update(info)
        assert np.max(abs(avg(self.guide)-m))<1.e-9
        self.info['guide_s']=clock()-t
        p=p0
        for k,damp in enumerate((8.,2.,.5)):
            if not self.free():break
            assert self.accepted is p
            fn=quadratic
            y,a=fn(m,p['u'],p['J'],p['r'],self.guide,penalty,damp)
            self.quest.append(y.copy())
            delta=y-p['u']
            self.qp.append(dict(stage='details',iteration=k,qp_s=a['detail_qp_s'],
                    history=len(self.errors),dipole=dipole,**a))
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
                assert np.max(abs(avg(v)-m))<1.e-9
                q=self.evaluate(v,12,'details')
                before=p['sse']+penalty*np.sum((p['u']-self.guide)**2)
                after=q['sse']+penalty*np.sum((v-self.guide)**2)
                stamp=self.charged()
                ok=stamp<=self.deadline and q['sse']<p['sse'] and after<before
                q['trace'].update(iteration=k,attempt=trial,alpha=alpha,before=float(before),after=float(after),
                   accepted=bool(ok),linear_sse=float(np.linalg.norm(p['r']+alpha*pred)**2),
                   charged_s=stamp,late=stamp>self.deadline)
                self.sync_history()
                if ok:
                    p=q;done=True
                    break
                alpha*=.25
            if not done:
                if not self.stop:self.stop='no_measured_descent'
                break
        if not self.stop:self.stop='detail_schedule'
        return p
