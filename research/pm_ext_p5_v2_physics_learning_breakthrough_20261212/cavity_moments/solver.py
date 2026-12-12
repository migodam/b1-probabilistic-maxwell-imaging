"""Joint 3D affine child update on the product of per-block one-norm balls."""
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

# Rows are child cells in z-fastest order. The signs have squared norm eight.
AXIS=2.*np.indices((2,2,2)).reshape(3,8).T-1.
MIXED=np.column_stack((AXIS[:,0]*AXIS[:,1],AXIS[:,0]*AXIS[:,2],
                       AXIS[:,1]*AXIS[:,2],np.prod(AXIS,axis=1)))
WALSH=np.column_stack((np.ones(8),AXIS,MIXED))
assert np.array_equal(WALSH.T@WALSH,8.*np.eye(8))

def first(u):
    return (np.asarray(u).ravel()[GROUP]@AXIS)/8.

def moment_projection(z,radius):
    """Euclidean projection of each row on its own l1 ball."""
    a=np.abs(z)
    ordered=np.sort(a,axis=1)[:,::-1]
    level=(np.cumsum(ordered,axis=1)-radius[:,None])/np.arange(1.,4.)
    tau=np.maximum(0.,level.max(axis=1))
    q=np.sign(z)*np.maximum(a-tau[:,None],0.)
    return q,tau

def dipole_box(m,u,J,r,h,penalty,damp):
    """Solve the coupled box least squares problem directly in the three Walsh coefficients."""
    tic=clock()
    inside=(m>0.)&(m<4.)
    group=GROUP[inside]
    means=m[inside]
    radius=np.minimum(means,4.-means)
    a=first(u)[inside]
    prior=first(h)[inside]
    A=np.ascontiguousarray(J[:,group]@AXIS)
    K=A.reshape(len(r),-1)
    tau=8.*(penalty+damp)
    center=(penalty*prior+damp*a)/(penalty+damp)
    c=r-K@a.ravel()
    def evaluate(p):
        z=center-(K.T@p/tau).reshape(-1,3)
        q,shift=moment_projection(z,radius)
        qv=q.ravel()
        g=p-c-K@qv
        dual=.5*(p@p)-c@p+tau*((z-.5*q).ravel()@qv)
        return q,g,shift,float(dual)
    def step(g,q=None,shift=None):
        if q is None:
            B=K
        else:
            face=shift>0.
            sign=np.sign(q)*face[:,None]
            keep=(~face[:,None])|(sign!=0.)
            count=np.maximum(1.,np.sum(sign*sign,axis=1))
            tangent=A*keep
            tangent-=((tangent*sign).sum(2)/count)[:,:,None]*sign
            B=tangent.reshape(len(r),-1)
        H=B@B.T/tau
        H.flat[::len(r)+1]+=1.
        return cho_solve(cho_factor(H,lower=True,check_finite=False),-g,check_finite=False)
    p=step(-(r+K@(center-a).ravel()))
    q,g,shift,val=evaluate(p)
    tries=0
    for it in range(60):
        if np.max(abs(g))<2.e-9:break
        v=step(g,q,shift)
        slope=g@v
        alpha=1.
        for ls in range(26):
            test=p+alpha*v
            qt,gt,tst,vt=evaluate(test)
            tries+=1
            if vt<=val+1.e-4*alpha*slope+1.e-12 or np.linalg.norm(gt)<1.e-9:
                p,q,g,shift,val=test,qt,gt,tst,vt
                break
            alpha*=.5
        else:break
    v=full(m)
    v[group]=np.clip(means[:,None]+q@AXIS.T,0.,4.)
    grad=(K.T@(r+K@(q-a).ravel())).reshape(-1,3)+tau*(q-center)
    z=moment_projection(q-grad/tau,radius)[0]
    kkt=float(np.max(abs((z-q)@AXIS.T),initial=0.))
    mass=float(np.max(abs(avg(v)-m)))
    assert mass<1.e-9 and abs(v[GROUP]@MIXED/8.).max()<1.e-10
    return v,dict(newton=it+1,line_search=tries,dual=float(np.max(abs(g))),kkt=kkt,mass_error=mass,
             detail_qp_s=clock()-tic,detail_size=q.size,penalty=penalty,damp=damp,
             boundary=int(np.sum(shift>0.)),l1_over=float(np.max(np.abs(q).sum(1)-radius,initial=0.)))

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
        assert dipole==(source in ('B','D')) and penalty==8. and amplitude==1.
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
            fn=dipole_box if dipole else quadratic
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
