"""Development only. Independent P4 prior, no access to any of the test pilot files."""
from optimize import *
from a_prior import draw
from a_metric import prior,setup
from contract import acquisition_times
def sample(n,i,v):
    code,g,blank=setup(n);co,fi=prior(n)
    x0=draw(i,n)[0].reshape((n,)*3)
    sig=acquisition_times(70)[v]['thermal_sigma']
    rng=np.random.default_rng(194608+i*371+n)
    y=training(fi[i],g,v)
    noise=sig*(rng.standard_normal(y.shape)+1j*rng.standard_normal(y.shape))
    return x0,y+noise,g,sig
def check():
    n=5
    x=ten(np.random.default_rng(22).normal(size=n**3));p=difference(x,n)
    a=th.randn_like(p)
    assert abs((x@adjoint(a,n)-(a*p).sum()).item())<1.e-9
    print('D, Dt checked')
def run(n,i,v,quick):
    x,y,g,sig=sample(n,i,v)
    W=Weight(v,g,sig)
    model=models(n,True)
    init=np.full_like(x,.025)
    plan=[(1,6),(2,7),(4,16)]
    count=0
    for name,prior0 in [('edge',(.16,.025,1.8,.08)),('smooth',(0.,.15,3.e4,1.e4))]:
        dest=OUT/'dev'/f'{n}_{i}_{v}_{name}.npz'
        if dest.exists():
            print('SAVED',dest.relative_to(OUT),flush=True)
            if quick:break
            continue
        clear(model)
        p=pathfit(model,init,y,W,plan,prior0,inner=144,verbose=quick,collect=True)
        e=lambda m:np.linalg.norm(m-x)/np.linalg.norm(x)
        print('development',n,i,v,name,e(p['x']),p['train_rms'],p['wall'],p['inner_s'],flush=True)
        save(dest,**p,device=th.cuda.get_device_name() if DEVICE=="cuda" else DEVICE,rel=e(p['x']),profile=[e(z) for z in p['snapshots']])
        if quick:break
if __name__=='__main__':
    hardware();check()
    if len(sys.argv)>1:
        for t in sys.argv[1:]:run(12,int(t),'coded',True)
    else:
        for i in [0,3,8]:
            for v in ('coded','ideal'):run(12,i,v,False)
    print('development done')



