"""Continuous two-component superellipsoids, common family and starts for all cases."""
from search import *

SHAPES=('Shape-LM','Shape-Soft','Shape-Port')
def basis(n):
    q=(np.arange(n)+.5)/n-.5
    grid=tensor(np.stack(np.meshgrid(q,q,q,indexing='ij'),axis=-1).reshape(-1,3),t.float32)
    # Variables are dimensionless except exponent (log parametrization) and contrast (scaled by 12).
    lower=tensor(([-.42]*3+[.045]*3+[math.log(1.6),0.])*2,t.float32)
    upper=tensor(([ .42]*3+[.43]*3+[math.log(64.),1.])*2,t.float32)
    return grid,lower,upper

def render(v,grid,n):
    """Smooth first-order anti-aliasing over a cell along the local unit normal."""
    z=v.reshape(-1,2,8)
    c=z[:,:,None,:3]
    r=z[:,:,None,3:6]
    p=z[:,:,None,6:7].exp()
    u=((grid[None,None]-c)/r).abs().clamp_min(1e-6)
    # Use the factored lp norm to avoid overflow for large exponents.
    top=u.amax(-1,keepdim=True)
    norm=top*((u/top)**p).sum(-1,keepdim=True)**(1/p)
    grad=t.linalg.vector_norm((u/norm)**(p-1)/r,dim=-1)
    d=(norm[...,0]-1)/grad.clamp_min(1e-6)
    y=(.5-.8*n*d).clamp(0.,1.)
    y=y*y*(3-2*y)
    a,b=y.unbind(1)
    return 12*(a*(1-b)*z[:,0,7:8]+b*z[:,1,7:8])

def seeds():
    ans=[]
    def atom(c,r,p,u):
        return [*c,*([r]*3),math.log(p),u/12.]
    for amp in (2.,4.,6.,8.,10.,12.):
        for power in (2.,20.):
            for r in (.18,.25,.32):
                a=atom([0.]*3,r,power,amp)
                for hollow in (False,True):
                    b=atom([0.]*3,.55*r,power,0. if hollow else min(12.,1.4*amp))
                    ans.append(('inner' if hollow else 'solid',a+b))
        for i in range(3):
            for r in (.13,.18):
                c=np.eye(3)[i]*(r+.025)
                ans.append(('pair',atom(-c,r,2.,amp)+atom(c,r,2.,amp)))
    return ans

class ShapeProblem(Problem):
    def __init__(self,g,target,method):
        super().__init__(g,target,method)
        self.soft=method in ('Shape-Soft','Shape-Port')
        self.loaded=method=='Shape-Port'
        self.grid,self.lower,self.upper=basis(g.n)
        self.dx=tensor([.045]*6+[.55,.18]+[.045]*6+[.55,.18],t.float32)
        self.diff=eye(16)*1e-4
        self.params=[]
    def record_shape(self,v,x,state,stage,accepted,**extra):
        self.params.append(arr(v).copy() if v is not None else np.full(16,np.nan))
        return self.record(x,state,stage,accepted,**extra)
    def render(self,v):
        return render(v,self.grid,self.g.n)[0]
    def deriv(self,v):
        x=render(t.cat([v+self.diff,v-self.diff]),self.grid,self.g.n)
        return (x[:16]-x[16:]).mT/2e-4
    def solve_shape(self,v,state,name,nf,cap,tau):
        start=clock()
        tau=tau if self.soft else 0.
        x=self.render(v)
        if state is None or len(state.e)!=nf:
            state=self.g.fields(x,nf,state,force='direct')
            self.record_shape(v,x,state,name,True,kind='switch')
        mu=.08
        stable=0
        accepted=0
        refresh=True
        stop='limit'
        for k in range(cap):
            if refresh:
                r,J,L=self.tangent(x,state,tau)
                Tx=self.deriv(v)
                J=J@Tx
                H=J.mT@J+(Tx.mT@self.P)@Tx
                grad=J.mT@r+Tx.mT@(self.P@x)
                cost=float(r@r+x@(self.P@x))
                curv=H.diagonal()
                damp=(curv*self.dx**2).clamp_min(.015*t.mean(curv*self.dx**2))/self.dx**2
            # Trust-region clipping limits any one change of scale or contrast.
            Hlm=H.clone()
            Hlm.diagonal().add_(mu*damp+1e-3)
            dv=t.linalg.solve(Hlm,-grad)
            dv=dv/t.maximum((dv/self.dx).abs().amax(),tensor(1.))
            vv=(v+dv).clamp(self.lower,self.upper)
            dv=vv-v
            pred=float((-2*grad-H@dv)@dv)
            if pred<=0:
                mu*=5
                if mu>1e7: stop='nonpositive_model';break
                refresh=False
                continue
            if float(t.max((dv/self.dx).abs()))<1e-4:
                stop='xtol';break
            z=self.render(vv)
            trial=self.g.fields(z,nf,state,force='direct')
            candidate=self.loss(z,trial,L,1.)
            ratio=(cost-candidate)/pred
            ok=ratio>1e-4
            row=self.record_shape(vv,z,trial,name,ok,kind='shape',step=k+1,
                  tau=tau,current_cost=cost,candidate_cost=candidate,ratio=ratio,mu=mu)
            if ok:
                stable=stable+1 if cost-candidate<1e-5*max(1.,cost) else 0
                x,state,v=z,trial,vv
                accepted+=1
                mu=max(1e-6,mu*max(.3,1-(2*min(ratio,1)-1)**3))
                if stable>=3:stop='ftol';break
            else:
                mu*=5
                if mu>1e8:stop='damping_limit';break
            refresh=ok
        self.saved['stages'].append(dict(stage=name,nf=nf,cap=cap,steps=k+1,accepted=accepted,
            tau=tau,stop=stop,seconds=clock()-start))
        return v,state
    def solve(self,out):
        state=self.g.fields(self.x0,4)
        self.record_shape(None,self.x0,state,'initial',True,kind='initial')
        screen=[]
        library=seeds()
        for j,(family,vector) in enumerate(library):
            v=tensor(vector,t.float32)
            x=self.render(v)
            state=self.g.fields(x,2,force='direct')
            row=self.record_shape(v,x,state,'screen',True,kind=family,step=j)
            screen.append((row['objective'],j,family))
        chosen=[]
        for key in ('solid','inner','pair'):
            chosen.append(min(row for row in screen if row[2]==key)[1])
        for row in sorted(screen):
            if len(chosen)>=5: break
            if row[1] not in chosen: chosen.append(row[1])
        print(self.target,self.method,'seeds',chosen,'cost %.2f'%(clock()-self.start),flush=True)
        self.saved['seeds']=chosen
        refined=[]
        for j in chosen:
            v=tensor(library[j][1],t.float32)
            v,state=self.solve_shape(v,None,'low_'+str(j),2,16,6.)
            state=self.g.fields(self.render(v),4,state,force='direct')
            row=self.record_shape(v,self.render(v),state,'compare_'+str(j),True,kind='screen4')
            refined.append((row['objective'],j,v,state))
        for _,j,v,state in sorted(refined,key=lambda r:r[0])[:2]:
            v,state=self.solve_shape(v,state,'full_'+str(j),4,26,2.)
            v,state=self.solve_shape(v,state,'closer_'+str(j),4,45,0.)
        self.network['params']=np.stack(self.params)
        self.finish(out,self.saved['stages'][-1]['stop'])
