"""Optional discrepancy-controlled resolution pass. Decision uses the current training trace only."""
from image_run import *
def decide(arm,p,y):
    d=4*2*(136 if y.shape==(4,16,16) else 24*10)
    cut=np.sqrt(chi2.isf(.001,d)/d)
    return float(p['train_rms'])>cut,dict(dof=d,cutoff=cut,source_rms=float(p['train_rms']))
def run_pass(root,p,n,v,y,g,nom,sig,mode,wt=None):
    switch,meta=decide(mode,p,y)
    if mode=='fixed23':
        assert n==12 and len(p['x'])==18
        meta['discrepancy']=switch
        switch=True
    if not switch:
        return dict(p,**meta,trigger=False,saved=True)
    m=len(p['x'])
    k=int(np.ceil(m*2**(1/3))) if mode in ('adapt','fixed23') else m
    x=move(p['x'],k) if k!=m else p['x']
    h=n/k;prior=(.1*h**3,.04*h**3,2.*h*h,.075)
    fs=models(k,True);clear(fs)
    z=pathfit(fs,x,y,Weight(v,g,sig,wt),[(4,8)],prior,inner=192)
    pred=predict(fs,z,nom,False)
    return dict(**z,**pred,**meta,trigger=True,saved=False,n=n,m=k,scale=1.,setup=sum(f.setup for f in fs),
            device=th.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,reused=False,
            n_contact=np.sum(np.any(g!=nom[:4],axis=(0,2))))
def specs(src):
    if src=='A':
        for n in [12,16]:
            for i in range(6):
                for v in ('ideal','coded'):
                    for mode in ('adapt','repeat'):yield f'n{n}_{i}_{v}',n,v,'base',mode
    else:
        for key in ([f'c{i:03d}' for i in range(36)] if src=='C' else [f'z{i}' for i in range(100,112)]):
            for tr in ('base','auto'):yield key,12,'coded',tr,'adapt'
def run(src):
    for key,n,v,tr,mode in specs(src):
        f=OUT/'refine'/f'{key}_{tr}_{mode}.npz'
        if f.exists():print('SAVED',f.relative_to(OUT),flush=True);continue
        with np.load(OUT/'legal'/f'design{n}.npz') as z:nom=z['gamma']
        with np.load(OUT/'legal'/(key+'.npz')) as z:
            y=z['y'];sig=float(z['sigma'])
            g=nom[:4] if tr=='base' else z['gamma']
            wt=None if tr=='base' else z['weights']
        with np.load(OUT/'image'/f'{key}_{tr}_mid.npz') as z:p=dict(z)
        if p['reused']:
            assert tr=='auto' and np.array_equal(g,nom[:4]) and np.all(wt==1)
            with np.load(OUT/'refine'/f'{key}_base_{mode}.npz') as z:q=dict(z,reused=True,saved=True)
        else:q=run_pass(OUT,p,n,v,y,g,nom,sig,mode,wt)
        print('pass',key,tr,mode,int(q['trigger']),int(q['m']),round(float(q['train_rms']),4),0 if q['saved'] else round(float(q['wall']),2),flush=True)
        save(f,**q)
if __name__=='__main__':
    hardware()
    for src in sys.argv[1:]:
        assert src in ('A','C','Z')
        run(src)

