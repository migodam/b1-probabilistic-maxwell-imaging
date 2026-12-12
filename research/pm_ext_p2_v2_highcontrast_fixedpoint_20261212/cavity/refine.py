"""12^3 TV extension, memory-light adjoint and unmodified physical-wave selection."""
from model import *
from scipy.optimize import minimize
import time,hashlib
from formal import CASES
FINE=12
MODES=[('Bare',False),('Port',False),('CIE',False),('Bare',True),('Port',True)]
WORK=BASE/'refined'
def tv(x):
    u=x.reshape(FINE,FINE,FINE)
    dif=np.zeros((3,)+u.shape)
    for k in range(3):
        w=np.moveaxis(dif[k],k,0)
        w[:-1]=np.diff(np.moveaxis(u,k,0),axis=0)
    scale=np.sqrt(.05**2+np.sum(dif*dif,axis=0))
    p=dif/scale
    g=sum(np.roll(p[k],1,axis=k)-p[k] for k in range(3))
    return np.sum(scale-.05),g.ravel()
def assemble():
    phi,lam=basis(36)
    v=aggregate(phi,FINE).reshape(FINE**3,-1)
    return lam,v
def evaluate_cost(lam,v,x,h,obs,den):
    nf=len(obs)
    U,F=evaluate(FREQ[:nf],lam,(x@v).reshape(len(lam),-1),h)
    err=U-obs
    scale=.002/(FINE**2*8.)
    penalty,g=tv(x)
    coef=1+.002j*3/FREQ[:nf]
    mat=(coef[:,None,None]*(F@err.conj()@F.swapaxes(1,2))).sum(axis=0)
    return norm(err)**2/den+penalty*scale,2*(v@mat.real.ravel())/den+scale*g
def verify(lam,v):
    rng=np.random.default_rng(114)
    x=rng.uniform(1,8,size=len(v))
    obs=rng.normal(size=(6,M,M))
    d=rng.normal(size=len(x));d/=norm(d)
    for h in (H0,.65):
        f=lambda y:evaluate_cost(lam,v,y,h,obs,2.)
        eps=3e-5
        num=(f(x+eps*d)[0]-f(x-eps*d)[0])/(2*eps)
        err=abs(num-f(x)[1]@d)/abs(num)
        assert err<5e-5
        print('refinement adjoint',h,err)
def refine(name,source,port,lam,v,assembly):
    key=name+'_'+source+('Wind' if port else 'Phys')
    dest=WORK/'fits'/key
    if dest.with_suffix('.npz').exists():return
    start=perf_counter();cpu=time.process_time()
    src=BASE/'formal'/(name+'_'+source+'.npz')
    packet=BASE/'24/legal'/(name+'.npz')
    with np.load(packet) as z:obs=z['data']
    with np.load(src) as z:
        assert hashlib.sha256(packet.read_bytes()).hexdigest()==str(z['sha'])
        x=z['x'].reshape((N,)*3)
        for k in range(3):x=x.repeat(2,axis=k)
        x=x.ravel()
    initial=x.copy()
    cost=float(list(csv.DictReader(src.with_suffix('.csv').open()))[-1]['sec'])
    measure=sym((obs-S0*np.eye(M))/GAIN)
    blank=evaluate(FREQ[:-1],lam,np.zeros((len(lam),)*2),H0)[0]
    base=norm(S0*np.eye(M)+GAIN*blank-obs)
    history=[];win=initial;best=np.inf;idx=-1
    class Deadline(Exception):pass
    for stage,h in enumerate([.65,.09,H0] if port else [H0]*3):
        target=virtual(measure,h)
        den=norm(target-virtual(blank,h))**2
        def fun(y):
            nonlocal win,best,idx
            obj,g=evaluate_cost(lam,v,y,h,target,den)
            phys,_,cert=evaluate(FREQ[:-1],lam,(y@v).reshape(len(lam),-1),H0,check=True)
            error=norm(S0*np.eye(M)+GAIN*phys-obs)/base
            sec=perf_counter()-start
            if sec<=90 and error<best:
                win=y.copy();best=error;idx=len(history)
            history.append(dict(case=name,method=source,virtual=int(port),step=len(history),stage=stage+1,
                  h=h,sec=sec,warm=cost,assembly=assembly,cpu=time.process_time()-cpu,
                  train=error,best=best,obj=obj,grad=norm(g),peak=y.max(),**cert,reason=''))
            if sec>90:raise Deadline()
            return obj,g
        try:
            out=minimize(fun,x,method='L-BFGS-B',jac=True,bounds=[(0.,12.)]*len(x),
                 options=dict(maxiter=65,maxls=20,ftol=1e-12,gtol=1e-9,maxcor=12))
            x=out.x
            history[-1]['reason']=out.message
        except Deadline:
            history[-1]['reason']='time'
            break
    assert idx>=0
    save_csv(dest.with_suffix('.csv'),history)
    np.savez_compressed(dest.with_suffix('.npz'),x=win,x0=initial,last=x,idx=idx,sha=hashlib.sha256(packet.read_bytes()).hexdigest())
    print(key,len(history),idx,round(best,5),round(history[-1]['sec'],2),flush=True)
def main():
    t=perf_counter();lam,v=assemble();prep=perf_counter()-t
    verify(lam,v)
    for j,name in enumerate(CASES):
        for k in np.roll(np.arange(len(MODES)),j):refine(name,*MODES[k],lam,v,prep)
if __name__=='__main__':main()
