"""Matrix-free distorted Born GN-LM and passive reciprocal network contrast."""
from inverse import *
from fit import passive
def gradients(x,n):
    X=x.reshape((n,)*3)
    D=np.zeros((3,)+X.shape)
    for k in range(3):np.moveaxis(D[k],k,0)[:-1]=np.diff(np.moveaxis(X,k,0),axis=0)
    return D
def divergence(d):
    return sum(np.roll(d[k],1,axis=k)-d[k] for k in range(3)).ravel()
class Local:
    def __init__(self,t,x,n,beta):
        self.n=n
        self.op=op=t.op
        self.phy=phy=t.phy
        self.beta=beta
        self.alpha=1+.006j/FREQ[:phy.nf]
        self.v=op.material(x,n)
        T,self.F=evaluate(FREQ[:phy.nf],op.lam,self.v,phy.h)
        self.e=T-phy.target
        D=gradients(x,n)
        normd=np.sqrt(.05**2+np.sum(D*D,axis=0))
        self.lambda_=beta/normd
        self.loss=norm(self.e)**2/phy.denom+beta*np.sum(normd-.05)
        self.g=self.adjoint(self.e)+divergence(self.lambda_*D)
    def apply(self,y):
        u=self.op.material(y,self.n)
        return self.alpha[:,None,None]*(self.F.swapaxes(1,2)@(u@self.F))
    def adjoint(self,y):
        V=(self.alpha[:,None,None]*(self.F@y.conj()@self.F.swapaxes(1,2))).sum(axis=0).real
        return (2/self.phy.denom)*self.op.transpose(V,self.n)
    def metric(self,d):
        return self.adjoint(self.apply(d))+divergence(self.lambda_*gradients(d,self.n))
def pcg(rhs,apply,free,lam,limit=15):
    b=free*rhs;r=b.copy();p=r.copy();x=np.zeros_like(b)
    start=s=r@r
    k=0
    if start<1.e-30:return x,0
    for k in range(1,limit+1):
        m=apply(p)*free+lam*p
        alpha=s/(p@m)
        x+=alpha*p;r-=alpha*m
        s1=r@r
        if s1<1e-5*start:break
        p=r+(s1/s)*p;s=s1
    return x,k
def dbim(t,method,n=20,iters=30):
    phy=t.phy
    x=np.full(n**3,.025)
    coef=.002/(n*n*8.)
    if method=='Fisher':phy.y=passive(phy.data)
    loads=[2.55,1.,.65,.27,.09,H0] if method=='PortLM' else [H0]*6
    nf=[1,2,3,5,6,6] if method in ('PortLM','BareLM') else [1,2,3,4,5,6]
    for stage,(h,count) in enumerate(zip(loads,nf),1):
        phy.start(h,0.,count)
        lam=.015
        lin=Local(t,x,n,coef)
        t.log(lin.v,lin.loss,norm(lin.g),stage,x,n,'voxel')
        stalls=0;reason='limit'
        for k in range(iters):
            g=lin.g
            free=((x>1e-12)|(g<0))&((x<12-1.e-12)|(g>0))
            proj=free*g
            if norm(proj)<1e-10:
                reason='projected_gradient';break
            scale=max((proj@lin.metric(proj))/(proj@proj),1.e-14)
            dx,calls=pcg(-g,lin.metric,free,lam*scale)
            trial=np.clip(x+dx,0,12)
            if g@(trial-x)>=0:trial=np.clip(x-g/scale,0.,12.)
            small=norm(trial-x)<1.e-7
            proposal=Local(t,trial,n,coef)
            t.log(proposal.v,proposal.loss,norm(proposal.g),stage,trial,n,'voxel')
            if proposal.loss<lin.loss:
                stalls=stalls+1 if lin.loss-proposal.loss<max(1.e-13,1.e-7*lin.loss) else 0
                x=trial;lin=proposal;lam=max(lam*.52,1.e-9)
            else:lam*=6
            if lam>1.e8 or small or stalls==3:
                reason='damping' if lam>1.e8 else 'small_step' if small else 'plateau'
                break
        t.rows[-1]['reason']=reason
        t.states.append(x.copy())
    return x
def test():
    n=6;op=Cosine()
    rng=np.random.default_rng(279)
    x=rng.uniform(.1,6,n**3)
    z=rng.normal(size=x.size);d=rng.normal(size=x.size)
    data=measure(FREQ[:-1],op.lam,op.material(x+.05*d,n))[0]
    class Job:pass
    t=Job();t.op=op;t.phy=Physics(op,data)
    results=[]
    for h in (H0,.27,2.55):
        t.phy.start(h,0.,3)
        f=lambda y:Local(t,y,n,1.e-6)
        g=f(x)
        p=g.apply(z)
        q=rng.normal(size=p.shape)+1j*rng.normal(size=p.shape)
        l=np.vdot(p,q).real*2/t.phy.denom
        r=z@g.adjoint(q)
        e=2.e-7
        directional=(f(x+e*d).loss-f(x-e*d).loss)/(2*e)
        errs=dict(h=h,adjoint=abs(l-r)/abs(l),central=abs(directional-g.g@d)/abs(directional),
                  symmetry=abs(z@g.metric(d)-d@g.metric(z))/abs(d@g.metric(z)))
        print(errs)
        assert max(errs[key] for key in ('adjoint','central','symmetry'))<1.e-6
        results.append(errs)
    save_csv(ROOT/'lm_check.csv',results)
if __name__=='__main__':test()
