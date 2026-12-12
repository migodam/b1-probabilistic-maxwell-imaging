"""Generate, solve, seal and subsequently evaluate frozen multifrequency experiments."""
from study import *
from scipy.optimize import least_squares
import argparse
W=np.triu_indices(12)
def seed_noise(seed=6121206):
    q=np.random.default_rng(seed)
    def noise():return SIG*(q.normal(size=(6,200))+1j*q.normal(size=(6,200)))
    center=noise()
    return {3.:center,2.7:noise(),3.15:noise(),3.3:noise(),3.45:noise(),3.375:noise(),3.5:noise()}
def inputs(n):
    a=np.load(ROOT/'kernel/data/parents.npz')
    return a['truth'] if n==6 else np.stack([resample(x,n) for x in a['fine']])
def exercise(cfg,runs,models):
    data=[]
    for m,f in zip(models,cfg['fs']):
        l=loads(cfg,f)
        obs=[]
        for x in runs:
            z,_=material(m,x.ravel())
            s,i=drive(z,l)
            obs.append([upper(s),unobs(matched(z,f)[0]),max(la.svdvals(v)[0] for v in s)])
        data.append(obs)
    return tuple(np.asarray([[q[k] for q in obs] for obs in data]).swapaxes(0,1) for k in range(3))
def acquire(cfg,n,folder,seed=6121206):
    ts=clock();noise=seed_noise(seed);ms=load(cfg,n,cfg['fs'],cfg.get('metal','main'))
    y,h,peak=exercise(cfg,inputs(n),ms)
    blank=np.stack([measure(m[0],loads(cfg,f)) for m,f in zip(ms,cfg['fs'])])
    blank_h=np.stack([unobs(matched(m[0],f)[0]) for m,f in zip(ms,cfg['fs'])])
    y0=y+np.stack([noise[f] for f in cfg['fs']],axis=1)*np.sqrt(len(cfg['fs']))
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'legal.npz',y=y0,blank=blank)
    np.savez_compressed(folder/'offline.npz',target=y,h=h,h0=blank_h,peak=peak)
    dump(folder/'acquire.json',dict(cfg=cfg,n=n,noise=seed,smax=peak.max(),**runtime(ts)))
    print(folder.name,'acquired',peak.max(),runtime(ts),flush=True)

def fit_one(ms,ll,y,r,limit,start=None):
    t=clock()
    n=round((len(ms[0][1])/3)**(1/3))
    b=prior(n)*r; dw=SIG*np.sqrt(len(ms))
    cache={}
    def cost(x):
        if 'x' not in cache or not np.array_equal(cache['x'],x):
            data=[];der=[];worst=0
            for m,l,row in zip(ms,ll,y):
                z,e=material(m,x)
                s,i=drive(z,l)
                data.append(upper(s)-row)
                der.append(jac(e,i,m[-1]))
                worst=max(worst,rel(z,z.T))
            cache.update(x=x.copy(),f=real(np.concatenate(data))/dw,J=real(np.vstack(der))/dw,worst=worst)
        return cache
    if start is None:start=np.full(n**3,.12)
    opt=least_squares(lambda x:np.r_[cost(x)['f'],b@x],start,jac=lambda x:np.vstack((cost(x)['J'],b)),
         bounds=(0,4),ftol=1e-7,xtol=1e-7,gtol=1e-7,max_nfev=limit)
    x=opt.x
    s,h,q=exercise(dict(fs=[f for f,l in ll.freq],circuit=ll.circuit),[x],ms)
    value=la.norm(s[0]-y)**2/dw**2+la.norm(b@x)**2
    assert abs(value-2*opt.cost)<1e-7*max(1.,value) and (x>=0).all() and (x<=4).all()
    rec=dict(status=opt.status,nfev=opt.nfev,cost=opt.cost,optimality=opt.optimality,peak=q.max(),
             tr=rms(s[0]-y)/(dw*np.sqrt(2)),zsym=cost(x)['worst'],**runtime(t))
    return x,s[0],h[0],rec
class Circuit(list):
    def __init__(self,cfg):
        super().__init__([loads(cfg,f) for f in cfg['fs']])
        self.freq=list(zip(cfg['fs'],self))
        self.circuit=cfg['circuit']
def policy(cfg,folder,n,level='main'):
    return load(cfg,n,cfg['fs'],level),Circuit(cfg),np.load(folder/'legal.npz')['y']
def solve(cfg,n,folder,tag,r,limit,level='main'):
    ms,l,y=policy(cfg,folder,n,level)
    pred=[];rec=[]
    for i,yi in enumerate(y):
        x,s,h,log=fit_one(ms,l,yi,r,limit)
        rec.append(dict(id=i+1,n=n,level=level,reg=r,limit=limit,**log))
        pred.append((x,s,h))
        print(folder.name,tag,i+1,log['nfev'],log['status'],round(log['sec'],2),flush=True)
    np.savez_compressed(folder/(tag+'.npz'),x=[p[0] for p in pred],s=[p[1] for p in pred],h=[p[2] for p in pred])
    table(folder/(tag+'.csv'),rec)
def ident(band,arm,n):
    if band=='C' and arm in ('baseline','original'):band='B'
    if band=='E' and arm=='baseline':band='D'
    if band in ('P1','P2','P3') and arm=='baseline':band='N'+band[1]
    return DATA/'runs'/f'{band}_{arm}_{n}'
def read(band):
    return json.loads((DATA/('candidates_'+band+'.json')).read_text())
def run(band,arms,ref,inv,reg,limit,level='main',seed=6121206):
    route=read(band)
    for arm in arms:
        c=route[arm];folder=ident(band,arm,ref)
        if not (folder/'acquire.json').is_file():acquire(c,ref,folder,seed)
        for r in reg:
            tag=f'n{inv}_r{r:g}_l{limit}_{level}'
            if not (folder/(tag+'.csv')).exists():solve(c,inv,folder,tag,r,limit,level)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('band');p.add_argument('arms',nargs='+')
    p.add_argument('--ref',type=int,default=6);p.add_argument('--inv',type=int,default=5)
    p.add_argument('--reg',type=float,nargs='+',default=[1.])
    p.add_argument('--limit',type=int,default=60);p.add_argument('--level',default='main')
    p.add_argument('--seed',type=int,default=6121206)
    run(**vars(p.parse_args()))
