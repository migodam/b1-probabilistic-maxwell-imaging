"""Fixed-physics proposal and acceptance. Class methods never see reference materials or unseen waves."""
from metric import *

class Response(Solver):
    def polish(self,m,p0,source,tau,theta):
        self.mean=m.copy()
        self.raw=full(m)
        self.guide=self.raw.copy()
        self.info=dict(guide_s=0.,filter_s=0.,neural_s=0.)
        if source=='C0':
            self.stop='mean_schedule'
            return p0
        if source=='F':
            # Original direct-network solver, with its own unchanged acceptance and arithmetic.
            p=self.solve_detail(m,p0,'B',PENALTY,3)
            self.raw=self.guide.copy()
            self.info.update(neural_s=self.info.get('guide_s',0.),filter_s=0.)
            return p
        if not self.free():return p0
        start=clock()
        curvature=(p0['cJ']*p0['cJ']).sum(0)
        if source=='Z':
            self.raw=full(m)
        elif source in ('D','B'):
            self.raw,self.info=guidance(source,m,curvature)
            self.info.update(neural_s=self.info['guide_s'] if source=='B' else 0.)
        else:raise ValueError(source)
        if theta==1. or source=='Z':
            self.guide=self.raw.copy()
            self.info['filter_s']=0.
        else:
            self.guide,stats=filter_guide(m,p0['J'],self.raw,theta)
            self.info.update(**stats)
        self.info['guide_s']=clock()-start
        rho=0. if tau is None else tau-PENALTY
        def energy(v):
            return PENALTY*float(np.sum((v-self.guide)**2))+8.*rho*float(np.sum((avg(v)-m)**2))
        p=p0
        for k,damp in enumerate((8.,2.,.5)):
            if not self.free():break
            y,a=response_qp(m,p['u'],p['J'],p['r'],self.guide,tau,damp)
            self.qp.append(dict(stage='details',iteration=k,qp_s=a['detail_qp_s'],**a))
            if a['kkt']>1e-5:
                self.stop='quadratic_kkt';break
            delta=y-p['u']
            if np.linalg.norm(delta)<1e-6:
                self.stop='small_step';break
            pred=p['J']@delta
            alpha=min(1.,.8/max(1e-20,np.max(abs(delta))),float(-p['r']@pred/max(1e-20,pred@pred)))
            if alpha<1e-4:
                self.stop='non_descent_linearized';break
            done=False
            for trial in range(2):
                if not self.free():break
                v=np.clip(p['u']+alpha*delta,0.,4.)
                assert violation(v,m)<1.e-9
                if tau is None:assert np.max(abs(avg(v)-m))<1.e-9
                q=self.evaluate(v,12,'details')
                before=p['sse']+energy(p['u'])
                after=q['sse']+energy(v)
                ok=not q['trace']['late'] and q['sse']<p['sse'] and after<before
                q['trace'].update(iteration=k,attempt=trial,alpha=alpha,before=float(before),after=float(after),
                   accepted=bool(ok),linear_sse=float(np.linalg.norm(p['r']+alpha*pred)**2),
                   norm_reaction=float(np.linalg.norm(avg(v)-m)))
                if ok:
                    p=q;done=True;break
                alpha*=.25
            if not done:
                if not self.stop:self.stop='no_measured_descent'
                break
        if not self.stop:self.stop='detail_schedule'
        if tau is not None:self.mean=avg(p['u'])
        assert np.max(abs(avg(p['u'])-self.mean))<1e-9
        assert np.array_equal(self.mean>=THRESHOLD,m>=THRESHOLD)
        return p
