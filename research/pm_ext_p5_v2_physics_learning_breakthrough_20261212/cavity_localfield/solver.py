"""Four cold-start arms. Polarizability appears only in the prior, never in the Maxwell solve."""
from runtime import *

def polar(x):
    return x/(1.+x/3.)

def inverse_polar(v):
    return v/(1.-v/3.)

def coordinate_guide(m,c,source):
    """Return the unprojected sample, the projected contrast target, and reproducibility data."""
    assert source in ('B','N','L')
    t=clock()
    use_p=source in ('B','L')
    z=polar(m) if use_p else m.copy()
    bound=polar(4.) if use_p else 4.
    curvature=c*(1.+m/3.)**4 if use_p else c.copy()
    info={}
    weights=np.empty(0)
    if source=='L':
        sampled=map_coordinates(z.reshape(6,6,6),COORD,order=1,mode='nearest',prefilter=False)
        network_s=0.
        scale=1.
    else:
        tfit=clock()
        net=ImplicitPrior(6,bound,'cpu')
        assert net.nparams==3745 and net.steps==64 and net.width==48 and net.seed==5121264
        net.prox(z,curvature)
        sampled=net.sample(XYZ).cpu().numpy().astype(float)
        network_s=clock()-tfit
        info.update(**net.last)
        weights=np.concatenate([a.numpy().reshape(-1) for a in net.fitted])
        scale=float(net.scale)
    # Float32 network outputs are physically inverse-mapped only after double clipping.
    sampled=np.clip(sampled.ravel(),0.,bound)
    raw=inverse_polar(sampled) if use_p else sampled.copy()
    out=project(raw[GROUP],m).ravel()[REV]
    cache=dict(mean_coordinate=z,sample_coordinate=sampled,fit_diag=curvature,
               field_weights=weights,field_scale=scale)
    info.update(neural_s=network_s,coordinate='polar' if use_p else 'contrast',
             raw_bias_rms=rms(avg(raw)-m),projected_rms=rms(out-full(m)),
             guide_rms=rms(out-full(m)),projection_rms=rms(out-raw),guide_s=clock()-t)
    return raw,out,cache,info

class Contrast(Solver):
    def __init__(self,y,gamma,code,setup,begin=None):
        super().__init__(y,gamma,setup,begin)
        self.code=code
        self.cache={}
        self.info=dict(guide_s=0.,neural_s=0.,filter_s=0.,whitening_s=0.)
        self.packets=[]
    def evaluate(self,u,n,stage):
        # The parent evaluation plus storage of the already computed open-port S.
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
        return dict(r=r,J=J,cJ=cJ,sse=sse,y=y,u=u,trace=self.trace[-1],S=s)
    def polish(self,m,p0,source,penalty,amplitude,white):
        assert not white
        J=p0['cJ']
        self.guide=self.raw=full(m)
        self.cache=dict(chi_diag=(J*J).sum(0))
        if source=='C0':
            self.stop='mean_schedule'
            return p0
        if not self.free():return p0
        assert source in ('B','N','L') and penalty==8. and amplitude==1.
        t=clock()
        self.raw,self.guide,extra,info=coordinate_guide(m,self.cache['chi_diag'],source)
        self.cache.update(extra)
        self.info.update(info)
        assert np.max(abs(avg(self.guide)-m))<1.e-9
        self.info['guide_s']=clock()-t
        p=p0
        rw=p['r']
        self.info['base_weighted_sse']=float(rw@rw)
        for k,damp in enumerate((8.,2.,.5)):
            if not self.free():break
            Jw=p['J']
            y,a=quadratic(m,p['u'],Jw,rw,self.guide,penalty,damp)
            self.qp.append(dict(stage='details',iteration=k,qp_s=a['detail_qp_s'],**a))
            if a['kkt']>1.e-5:
                self.stop='quadratic_kkt';break
            delta=y-p['u']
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
                qw=q['r']
                before=float(rw@rw)+penalty*np.sum((p['u']-self.guide)**2)
                after=float(qw@qw)+penalty*np.sum((v-self.guide)**2)
                stamp=self.charged()
                ok=stamp<=self.deadline and q['sse']<p['sse'] and after<before
                q['trace'].update(iteration=k,attempt=trial,alpha=alpha,before=float(before),after=float(after),
                   accepted=bool(ok),linear_sse=float(np.linalg.norm(p['r']+alpha*pred)**2),
                   weighted_sse=float(qw@qw),charged_s=stamp,late=stamp>self.deadline)
                if ok:
                    p=q;rw=qw;done=True;break
                alpha*=.25
            if not done:
                if not self.stop:self.stop='no_measured_descent'
                break
        self.info['weighted_sse']=float(rw@rw)
        if not self.stop:self.stop='detail_schedule'
        return p
