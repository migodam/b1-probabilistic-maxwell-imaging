"""Order mismatch diagnostic and exact variable projection of modal wave defects."""
from formal import *
ROOT=BASE/'order'
METHODS=['Port','Mismatch','Bare','Soft','SoftPort','CIE']
def high_fit(obs):
    op=Fit(obs)
    phi,op.lam=basis(2*N,4)
    op.basis=aggregate(phi,N)
    op.v=op.basis.reshape(N**3,-1)
    op.k=len(op.lam)
    return op
def reduced(op,x,count,h,obs,tau,deriv,shift=.50j):
    """Exact reduced gradient and projected Gauss-Newton model.
    C = F^t (I-shift*alpha*V). No complex conjugate in the derivative itself.
    """
    f=FREQ[:count]
    v=(x@op.v).reshape(op.k,op.k)
    a,alpha=matrices(f,op.lam,v,h)
    R=np.linalg.inv(a)
    F=R[:,:,:M]
    T=F[:,:M]
    L=np.eye(op.k)-shift*alpha[:,None,None]*v
    C=F.swapaxes(1,2)@L
    CH=C.conj().swapaxes(1,2)
    cov=np.eye(M)+tau*C@CH
    D=np.linalg.inv(np.linalg.cholesky(cov))
    E=T-obs
    r=D@E
    loss=sq(r)
    if not deriv:return loss
    q=tau*CH@(D.conj().swapaxes(1,2)@r)
    err=E-C@q
    assert abs(sq(err)+sq(q)/tau-loss)<1e-6*max(1.,loss)
    Fstar=F-R@(L@q)+shift*q
    left=D@F.swapaxes(1,2)
    U=left[:,:,None,:,None]*Fstar.swapaxes(1,2)[:,None,:,None,:]*alpha[:,None,None,None,None]
    U=U.reshape(-1,op.k*op.k)
    # Real normal metric in real-valued material variables.
    jre=U.real@op.v.T
    jim=U.imag@op.v.T
    g=jre.T@r.real.ravel()+jim.T@r.imag.ravel()
    H=jre.T@jre+jim.T@jim
    return loss,g,H
class OrderJob(Job):
    def __init__(self,p,method):
        self.fit_type=Fit if method=='Mismatch' else high_fit
        super().__init__(p,method,90.)
        if method in ('Soft','SoftPort'):self.soft_state=self.extension
        self.scales={}
    def extension(self,x,count,h,stage,reg,deriv):
        tau=[1.,.5,.15,.04,.01][stage-1]
        if stage not in self.scales:
            obs=virtual(self.O[:count],h)
            self.scales[stage]=(obs,max(reduced(self.op,x*0,count,h,obs,tau,False),1e-14))
        obs,den=self.scales[stage]
        val=reduced(self.op,x,count,h,obs,tau,deriv)
        penalty=x@reg@x
        if deriv:
            a,g,H=val
            return a/den+penalty,g/den+reg@x,H/den+reg
        return val/den+penalty
def check():
    rng=np.random.default_rng(3837)
    x=rng.uniform(0,5,N**3)
    d=rng.normal(size=len(x));d/=norm(d)
    op=high_fit(rng.normal(size=(6,M,M)))
    for h,tau in ((H0,.01),(.27,.04),(2.55,1.)):
        obs=op.calc(x+.2*d,3,h)+.002*rng.normal(size=(3,M,M))
        loss,g,H=reduced(op,x,3,h,obs,tau,True)
        eps=1e-5
        cost=lambda z:reduced(op,z,3,h,obs,tau,False)
        numeric=(cost(x+eps*d)-cost(x-eps*d))/(2*eps)
        exact=2*d@g
        delta=abs(numeric-exact)/abs(exact)
        print('soft',h,tau,delta)
        assert delta<1e-5
def main():
    check()
    for k,name in enumerate(CASES):
        for method in np.roll(METHODS,k).tolist():
            dest=ROOT/'fits'/(name+'_'+method)
            if dest.with_suffix('.npz').exists():continue
            j=OrderJob(BASE/'32_cut/legal'/(name+'.npz'),method)
            if method=='CIE':j.solve([(H0,6,105)]*2,.01)
            else:
                h=[H0]*6 if method in ('Bare','Soft') else [2.55,1.,.65,.27,.09,H0]
                j.solve(list(zip(h,[1,2,3,5,6,6],[30]*5+[60])),.01)
            j.finish(dest)
if __name__=='__main__':main()
