"""Common precision and raw-wave tests, including the ablation without hardware covariance."""
from tolerance import *
from metric import filter_guide

class Contrast(Solver):
    def __init__(self,y,gamma,code,setup,begin=None):
        super().__init__(y,gamma,setup,begin)
        self.code=code
        self.white=None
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
    def scaled(self,v):
        return v if self.white is None else self.white.apply(v)
    def polish(self,m,p0,source,penalty,amplitude,white):
        self.guide=self.raw=full(m)
        if source=='C0':
            self.stop='mean_schedule'
            return p0
        if not self.free():return p0
        if white:
            self.white=Whitening(p0['S'],self.code,self.gamma)
            self.info.update(**self.white.stats)
        tic=clock()
        J=p0['cJ']
        if source!='Z':
            raw,info=guidance('D' if source=='D' else 'B',m,(J*J).sum(0))
            self.raw=raw
            self.info.update(**info)
            if source!='D':self.info.update(neural_s=info['guide_s'])
        if source=='P':
            assert not white and penalty==8. and amplitude==.25
            self.guide,info=filter_guide(m,p0['J'],self.raw,amplitude)
            self.info.update(**info)
        elif amplitude==1. or source=='Z':
            self.guide=self.raw.copy()
        else:
            self.guide=full(m)+amplitude*(self.raw-full(m))
        assert np.max(abs(avg(self.guide)-m))<1.e-9
        self.info['guide_s']=clock()-tic
        p=p0
        rw=self.scaled(p['r'])
        self.info['base_weighted_sse']=float(rw@rw)
        for k,damp in enumerate((8.,2.,.5)):
            if not self.free():break
            Jw=self.scaled(p['J'])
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
                qw=self.scaled(q['r'])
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
