"""Twelve-cubed original coded-wave audit, two-factor test. Only the legal tree is needed."""
from cover import Cover,upper
from refine import assemble,tv,FINE,minimize
from model import *
import hashlib,time
ROOT=BASE/'replication'
METHODS=['Bare','Port','Soft','SoftPort']
class TVFit:
    def __init__(self):
        start=perf_counter()
        self.c=Cover()
        self.lam,v=assemble()
        self.i,self.j=np.triu_indices(len(self.lam))
        self.v=np.ascontiguousarray(v.reshape(FINE**3,len(self.lam),-1)[:,self.i,self.j])
        self.empty=np.zeros((len(self.lam),)*2)
        s,b,_=measure(FREQ[:-1],self.lam,self.empty)
        self.blank=upper(self.c.observe(s,b)[0])
        self.assembly=perf_counter()-start
    def mat(self,x):
        a=self.empty.copy()
        a[self.i,self.j]=a[self.j,self.i]=x@self.v
        return a
    def cost(self,x,h,y,tau,den):
        f=FREQ[:len(y)]
        v=self.mat(x)
        a,c=matrices(f,self.lam,v,h)
        inv=np.linalg.inv(a)
        F=inv[:,:,:M];E=F[:,:M]-y
        if tau:
            # Envelope derivative of min_q ||E-Cq||^2 + ||q||^2/tau.
            shift=.5j
            L=np.eye(len(v))-shift*c[:,None,None]*v
            C=F.swapaxes(1,2)@L
            CH=C.conj().swapaxes(1,2)
            residual=solve(np.eye(M)+tau*C@CH,E)
            q=tau*CH@residual
            right=F-inv@(L@q)+shift*q
            loss=norm(residual)**2+norm(q)**2/tau
        else:
            right=F;residual=E;loss=norm(E)**2
        D=(c[:,None,None]*(F@residual.conj()@right.swapaxes(1,2))).sum(axis=0).real
        d=(D+D.T)[self.i,self.j];d[self.i==self.j]*=.5
        p,g=tv(x);scale=.002/(FINE**2*8.)
        return loss/den+scale*p,2*(self.v@d)/den+scale*g,v
    def verify(self):
        rng=np.random.default_rng(62346)
        x=rng.uniform(.3,4,FINE**3);dx=rng.normal(size=x.size);dx/=norm(dx)
        rows=[]
        for h,tau in [(H0,0.),(.65,0.),(H0,.15),(.27,.04),(2.55,1.)]:
            y=evaluate(FREQ[:3],self.lam,self.mat(x+dx),h)[0]
            f=lambda z:self.cost(z,h,y,tau,1.)
            eps=3.e-5
            a=f(x)[1]@dx;b=(f(x+dx*eps)[0]-f(x-dx*eps)[0])/(2*eps)
            err=abs(1-b/a)
            print('adjoint',h,tau,err,flush=True)
            assert err<2e-5
            rows.append(dict(h=h,tau=tau,adjoint=a,central=b,relative=err))
        save_csv(ROOT/'adjoint.csv',rows)
def fit(op,p,method):
    dest=ROOT/'fits'/f'{p.stem}_{method}'
    if dest.with_suffix('.npz').exists():return
    t0=perf_counter();cpu=time.process_time()
    with np.load(p) as d:
        assert d.files==['data'];data=d['data']
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    y=sym((op.c.decode(data)-S0*np.eye(M))/GAIN)
    base=norm(op.blank-data)
    loads=[2.55,1.,.65,.27,.09,H0] if method.endswith('Port') else [H0]*6
    soft=[1.,.5,.15,.04,.01,0.] if method.startswith('Soft') else [0.]*6
    x=np.full(FINE**3,.025)
    best=np.inf;idx=-1;rows=[];win=x
    class Late(Exception):pass
    for stage,(h,tau,nf) in enumerate(zip(loads,soft,[1,2,3,5,6,6]),1):
        Y=virtual(y[:nf],h)
        den=op.cost(np.zeros_like(x),h,Y,tau,1.)[0]
        def fun(z):
            nonlocal win,idx,best
            value,g,v=op.cost(z,h,Y,tau,den)
            wave,field,cert=measure(FREQ[:-1],op.lam,v)
            predicted,_,r=op.c.observe(wave,field)
            assert r<1e-8
            err=norm(upper(predicted)-data)/base
            sec=perf_counter()-t0
            if sec<=90 and err<best:win=z.copy();idx=len(rows);best=err
            rows.append(dict(stage=stage,h=h,nf=nf,tau=tau,train=err,best=best,cpu=time.process_time()-cpu,sec=sec,
                assembly=op.assembly,grad=norm(g),obj=value,peak=z.max(),reason='',coded=r,**cert))
            if sec>90:raise Late()
            return value,g
        try:
            a=minimize(fun,x,method='L-BFGS-B',jac=True,bounds=[(0.,12.)]*len(x),
                options=dict(maxiter=45,maxls=20,ftol=1e-12,gtol=1e-9,maxcor=12))
            x=a.x;rows[-1]['reason']=a.message
        except Late:
            rows[-1]['reason']='time';break
    assert idx>=0
    save_csv(dest.with_suffix('.csv'),rows)
    np.savez_compressed(dest.with_suffix('.npz'),x=win,idx=idx,last=x,sha=sha)
    print(dest.name,len(rows),idx,round(best,5),round(rows[-1]['sec'],2),flush=True)
def run():
    op=TVFit()
    op.verify()
    old=sorted((BASE/'transfer/Cover/24/legal').glob('random*.npz'))
    new=sorted((ROOT/'Cover/24/legal').glob('replica*.npz'))
    assert len(old)==len(new)==18
    for j,p in enumerate(q for pair in zip(new,old) for q in pair):
        for m in np.roll(METHODS,j//2+j%2).tolist():fit(op,p,m)
if __name__=='__main__':run()
