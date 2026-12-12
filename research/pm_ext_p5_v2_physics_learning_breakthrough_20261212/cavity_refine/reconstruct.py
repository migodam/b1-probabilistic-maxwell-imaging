"""Legal data only. A common estimator of 216 means and conservative within-cell detail solvers."""
from detail import *
from engine import step,_Waves,_material_problem

def build():
    begin,p=clock(),cpu()
    grid=model(6);fine=model(12)
    fit_s,fit_cpu=clock()-begin,cpu()-p
    f1,f2=model(12,'h1'),model(12,'h2')
    return dict(fit_setup_s=fit_s,fit_setup_cpu=fit_cpu,readout_setup_s=clock()-begin-fit_s,
                readout_setup_cpu=cpu()-p-fit_cpu,setup_s=clock()-begin,setup_cpu=cpu()-p)

class Solver:
    def __init__(self,y,gamma,setup,begin=None):
        self.start,self.on_cpu=(clock(),cpu()) if begin is None else begin
        self.setup=setup
        c=contract()['conditions'][KEY]
        s=c['thermal_sigma']
        self.waves=[_Waves(y,np.hypot(s,c['model_sigma']),4),_Waves(y,s,4)]
        self.y,self.gamma=y,gamma
        self.trace=[];self.qp=[];self.materials=[];self.info={}
        self.deadline=BUDGET-30.
        self.stop=None
        self.p0=None
    def charged(self):return self.setup['setup_s']+clock()-self.start
    def free(self):
        if self.charged()>=self.deadline:self.stop='readout_reserve'
        return self.stop is None
    def evaluate(self,u,n,stage):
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
        return dict(r=r,J=J,cJ=cJ,sse=sse,y=y,u=u,trace=self.trace[-1])
    def anchor(self,beta=0.):
        m,_,_,_,R=_material_problem(model(6),.12,(0.,4.),.75,.55)
        for n in (6,12):
            x=m.copy()
            p=self.evaluate(x if n==6 else full(x),n,'start' if n==6 else 'transfer')
            if p['trace']['late']:raise TimeoutError('no fine anchor within budget')
            p['trace']['accepted']=True
            mu=24.
            for iteration in range(6):
                accepted=False
                for attempt in range(3):
                    if not self.free():break
                    t=clock()
                    J=p['cJ']
                    # Marginalize unknown child contrasts in their zero-sum tangent space.
                    JW=J
                    if n==12 and beta>0:
                        F=p['J'][:,IND].reshape(len(J),216,8)
                        Q=(F-J[:,:,None]/8.)*np.sqrt(beta*x*(4.-x)/8.)[None,:,None]
                        Q=Q.reshape(len(J),-1)
                        cov=Q@Q.T+np.eye(len(J))
                        JW=cho_solve(cho_factor(cov,lower=True,check_finite=False),J,check_finite=False)
                    gram=J.T@JW
                    z,stats=step(x,(gram+gram.T)/2+mu*np.eye(len(x)),JW.T@p['r'],R,np.ones(len(R)))
                    self.qp.append(dict(stage=f'mean{n}',iteration=iteration,attempt=attempt,
                             mu=mu,qp_s=clock()-t,**stats))
                    if np.linalg.norm(z-x)<1e-6:break
                    if not self.free():break
                    q=self.evaluate(z if n==6 else full(z),n,'mean')
                    before=p['sse']+np.sum((R@x)**2)
                    after=q['sse']+np.sum((R@z)**2)
                    ok=not q['trace']['late'] and q['sse']<p['sse'] and after<before
                    q['trace'].update(iteration=iteration,attempt=attempt,mu=mu,
                                before=float(before),after=float(after),accepted=bool(ok))
                    if ok:
                        p=q;x=z;mu=max(mu*.5,1e-4);accepted=True
                        break
                    mu*=4.
                if not accepted:break
            m=x.copy()
            if n==6:self.coarse=m
        self.m=m
        self.p0=p
        self.t_anchor=self.charged()
        return m,p

    def solve_detail(self,m,p0,arm,penalty,steps=3):
        p=p0
        if arm=='C':
            self.info=dict(guide_s=0.,guide_rms=0.)
            self.stop='mean_schedule'
            self.guide=full(m)
            return p
        if not self.free():
            self.guide=full(m)
            return p
        J=p['cJ']
        guide,self.info=guidance(arm,m,(J*J).sum(0))
        self.guide=guide
        for k in range(steps):
            if not self.free():break
            d=(8.,2.,.5)[min(k,2)]
            y,a=quadratic(m,p['u'],p['J'],p['r'],guide,penalty,d)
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
                v=np.clip(p['u']+alpha*delta,0,4)
                assert float(np.max(np.abs(avg(v)-m)))<1e-9
                q=self.evaluate(v,12,'details')
                before=p['sse']+penalty*np.sum((p['u']-guide)**2)
                after=q['sse']+penalty*np.sum((v-guide)**2)
                ok=not q['trace']['late'] and q['sse']<p['sse'] and after<before
                q['trace'].update(iteration=k,attempt=trial,alpha=alpha,before=float(before),after=float(after),
                                  accepted=bool(ok))
                if ok:
                    done=True;p=q
                    break
                alpha*=.25
            if not done:
                if not self.stop:self.stop='no_measured_descent'
                break
        if not self.stop:self.stop='detail_schedule'
        return p

def bare(u):
    s1,_,h1=state(model(12,'h1'),u,jac=False)
    s2,_,h2=state(model(12,'h2'),u,jac=False)
    return s1,s2,dict(h1_state=h1['pde'],h2_state=h2['pde'],h1_sv=h1['sv'],h2_sv=h2['sv'])
