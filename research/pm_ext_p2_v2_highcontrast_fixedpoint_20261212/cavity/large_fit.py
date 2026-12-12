"""Higher-order modal inversion at 12^3. Only six training frequencies are used."""
from refine import tv,FINE
from model import *
from scipy.optimize import minimize
import time,hashlib
ROOT=BASE/'large'
class Assembly:
    def __init__(self,k):
        start=perf_counter()
        self.k=k
        phi,self.lam=basis(3*FINE,(k-26)//2)
        i,j=np.triu_indices(k);self.i=i;self.j=j
        self.v=np.ascontiguousarray(aggregate(phi,FINE)[:,i,j])
        self.blank=measure(FREQ[:-1],self.lam,np.zeros((k,k)))[0]
        self.assembly=perf_counter()-start
    def mat(self,x):
        t=x@self.v
        r=np.empty((self.k,self.k))
        r[self.i,self.j]=t;r[self.j,self.i]=t
        return r
    def cost(self,x,h,target,den):
        v=self.mat(x)
        U,F=evaluate(FREQ[:len(target)],self.lam,v,h)
        e=U-target
        alpha=1+.006j/FREQ[:len(target)]
        D=(alpha[:,None,None]*(F@e.conj()@F.swapaxes(1,2))).sum(axis=0).real
        d=(D+D.T)[self.i,self.j];d[self.i==self.j]*=.5
        p,g=tv(x);scale=.002/(FINE**2*8)
        return norm(e)**2/den+scale*p,2*(self.v@d)/den+scale*g,v
    def verify(self):
        rng=np.random.default_rng(44809)
        x=rng.uniform(.3,4,FINE**3);dx=rng.normal(size=x.size);dx/=norm(dx)
        for h in [H0,.65]:
            y=evaluate(FREQ[:3],self.lam,self.mat(x+dx),h)[0]
            f=lambda z:self.cost(z,h,y,1.)
            eps=2.e-6
            a=f(x)[1]@dx;b=(f(x+dx*eps)[0]-f(x-dx*eps)[0])/(2*eps)
            err=abs(1-b/a)
            print('directional test',self.k,h,err,flush=True)
            assert err<2e-5
def fit(op,p,method):
    name=p.stem;dest=ROOT/'fits'/f'{name}_{op.k}_{method}'
    if dest.with_suffix('.npz').exists():return
    t0=perf_counter();cpu=time.process_time()
    with np.load(p) as d:
        assert d.files==['data'];data=d['data']
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    y=sym((data-S0*np.eye(M))/GAIN)
    b=sym((op.blank-S0*np.eye(M))/GAIN)
    base=norm(op.blank-data)
    h=[2.55,1.,.65,.27,.09,H0] if method=='Port' else [H0]*6
    start=np.full(FINE**3,.025)
    stages=list(zip(h,[1,2,3,5,6,6],[45]*6));warm=0.
    if method=='Warm':
        path=BASE/'depth/fits'/f'{name}_Port.npz'
        with np.load(path) as d:
            assert str(d['sha'])==sha
            x=d['x'].reshape((N,)*3)
        for j in range(3):x=x.repeat(2,axis=j)
        start=x.ravel()
        warm=float(list(csv.DictReader(path.with_suffix('.csv').open()))[-1]['sec'])
        stages=[(z,6,65) for z in [.65,.09,H0]]
    x=start.copy();best=np.inf;idx=-1;rows=[];win=x
    class Late(Exception):pass
    for stage,(h,nf,limit) in enumerate(stages,1):
        Y=virtual(y[:nf],h)
        den=norm(Y-virtual(b[:nf],h))**2
        def fun(z):
            nonlocal win,idx,best
            value,g,v=op.cost(z,h,Y,den)
            wave,_,cert=measure(FREQ[:-1],op.lam,v)
            err=norm(wave-data)/base
            sec=perf_counter()-t0
            if sec<=90 and err<best:win=z.copy();idx=len(rows);best=err
            rows.append(dict(stage=stage,h=h,nf=nf,train=err,best=best,cpu=time.process_time()-cpu,sec=sec,warm=warm,
                assembly=op.assembly,grad=norm(g),obj=value,peak=z.max(),reason='',**cert))
            if sec>90:raise Late()
            return value,g
        try:
            a=minimize(fun,x,method='L-BFGS-B',jac=True,bounds=[(0.,12.)]*len(x),
                options=dict(maxiter=limit,maxls=20,ftol=1e-12,gtol=1e-9,maxcor=12))
            x=a.x;rows[-1]['reason']=a.message
        except Late:
            rows[-1]['reason']='time';break
    assert idx>=0
    save_csv(dest.with_suffix('.csv'),rows)
    np.savez_compressed(dest.with_suffix('.npz'),x=win,idx=idx,last=x,sha=sha)
    print(dest.name,len(rows),idx,round(best,5),round(rows[-1]['sec'],2),flush=True)
if __name__=='__main__':
    for k,arms in [(70,['Warm','Bare','Port']),(114,['Port','Bare'])]:
        op=Assembly(k);op.verify()
        for j,p in enumerate(sorted((BASE/'depth'/f'n32_k{k}'/'legal').glob('*.npz'))):
            for m in np.roll(arms,j).tolist():fit(op,p,m)

