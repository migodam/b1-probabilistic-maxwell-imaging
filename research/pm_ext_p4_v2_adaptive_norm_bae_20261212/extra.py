"""Development runs with only independent prior samples, no test endpoint data."""
from develop import *
def dev(j,v,arms):
    n=12
    x,y,g,sig=sample(n,j,v)
    den=lambda z:np.linalg.norm((z if len(z)==12 else parent(z))-x)/np.linalg.norm(x)
    for arm in arms:
        path=OUT/'dev'/f'd2_{j}_{v}_{arm}.npz'
        if path.exists():print('SAVED',path.relative_to(OUT),flush=True);continue
        full=arm in ('lift','fine')
        init=np.full_like(x,.025)
        if full:
            with np.load(OUT/'dev'/f'd2_{j}_{v}_cool.npz') as d:init=d['x']
            if arm=='fine':init=prolong(init)
        model=models(24 if full else 12,full)
        clear(model)
        prior0=(.1,.04,2.,.10)
        scale=1.
        if arm=='smooth':prior0=(0.,.15,3.e4,1.e4)
        if arm=='cool':scale=4. if v=='coded' else 10.
        if arm=='fine':prior0=(.0125,.005,.50,.075)
        W=Weight(v,g,sig*scale)
        plan=[(1,7),(2,9),(4,18)] if not full else [(4,8)]
        p=pathfit(model,init,y,W,plan,prior0,inner=192,collect=True,lift=arm=='lift')
        print('developer',j,v,arm,round(den(p['x']),5),round(p['train_rms']*scale,3),round(p['wall'],2),round(p['inner_s'],2),flush=True)
        save(path,**p,device=th.cuda.get_device_name() if DEVICE=="cuda" else DEVICE,scale=scale,rel=den(p['x']),profile=[den(z) for z in p['snapshots']])
if __name__=='__main__':
    hardware();check()
    for j in map(int,sys.argv[1:]):
        for v in ('coded','ideal'):dev(j,v,('cool','smooth','lift','fine'))
    print('develop 2 complete')

