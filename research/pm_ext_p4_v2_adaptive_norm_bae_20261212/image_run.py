"""Blind inversion and held-port/out-of-band predictions. No evaluation data allowed."""
from optimize import *
from a_metric import Metric
from transfer import move
def direction(n,v,S,y,g,sig):
    t=time.perf_counter()
    U=Metric(n,v,S[:4,:16],sig).U
    Z,d,_=np.linalg.svd(U.reshape(-1,U.shape[-1]),full_matrices=False)
    # Familywise screen on independent prior axes. This pilot is estimated, so not an exact p-value.
    R=ary(Weight(v,g,sig).residual(S,y,4))
    score=(Z.T@R)**2
    cutoff=chi2.isf(.001/len(d),1)
    beta=(1-np.sqrt(.25+.75/(1+d*d)))*(score>cutoff)
    return (ten(Z,th.float32),ten(beta,th.float32)),dict(singular=d,score=score,cutoff=cutoff,beta=beta,gate_wall=time.perf_counter()-t)
def fit_one(key,n,v,treatment,stages):
    with np.load(OUT/'legal'/f'design{n}.npz') as z:nom=z['gamma']
    base=OUT/'image'
    with np.load(OUT/'legal'/(key+'.npz')) as z:
        sig=float(z['sigma']);y=z['y'];g=nom[:4]
        wt=None
        if treatment=='auto':
            wt=z['weights'];g=z['gamma']
    device=th.cuda.get_device_name() if DEVICE=='cuda' else DEVICE
    same=(treatment=='auto' and np.array_equal(g,nom[:4]) and np.all(wt==1))
    def name(arm,model=treatment):return base/(key+'_'+model+'_'+arm+'.npz')
    flow=list(dict.fromkeys(['cool']+stages))
    for arm in flow:
        path=name(arm)
        if path.exists():print('SAVED',path.relative_to(OUT),flush=True);continue
        if same:
            with np.load(name(arm,'base')) as z:p=dict(z)
            p['reused']=True;save(path,**p);continue
        lift=arm=='lift'
        aux={};metric=None
        if arm=='cool':
            m=n;x=np.full((n,n,n),.025)
            scale=4. if v=='coded' else 10.
            plan=[(1,7),(2,9),(4,18)]
        else:
            m=2*n if arm in ('lift','fine') else 3*n//2
            with np.load(name('cool')) as z:
                x=z['x'] if lift else move(z['x'],m)
                if arm=='tilt':metric,aux=direction(n,v,z['S'],y,g,sig)
            plan=[(4,8)]
            scale=1.
        h=n/len(x)
        prior=(.1*h**3,.04*h**3,2.*h*h,.1 if len(x)==n else .075)
        model=models(m,arm!='cool');clear(model)
        W=Weight(v,g,sig*scale,wt,metric)
        p=pathfit(model,x,y,W,plan,prior,lift=lift,inner=192)
        preds=predict(model,p,nom,lift)
        if arm=='mid' and treatment=='base' and key.startswith('n'):
            # Same projected material, original coarse output operator.
            z=move(p['x'],n);f=models(n,False);clear(f)
            start=ledger(f)
            run=[s.solve(z) for s in f]
            c=ledger(f)-start;c[3]=max(a[2] for a in run)
            a,b=waves(np.stack([r[0] for r in run]),nom)
            aux.update(coarse_h1=a,coarse_h2=b,coarse_cost=c)
        print('fit',key,treatment,arm,'train',round(scale*p['train_rms'],4),'wall',round(p['wall'],3),
             p['stops'],p['cost'][3],gpu_mem(),flush=True)
        save(path,**p,**aux,**preds,device=device,scale=scale,setup=sum(f.setup for f in model),
             n=n,m=m,reused=False,n_contact=np.sum(np.any(g!=nom[:4],axis=(0,2))))
def run(n,start,stop,stages):
    for i in range(start,stop):
        if n==0:
            for treatment in ('base','auto'):fit_one(f'c{i:03d}',12,'coded',treatment,stages)
        else:
            v=('ideal','coded')[i%2]
            fit_one(f'n{n}_{i//2}_{v}',n,v,'base',stages)
if __name__=='__main__':
    hardware()
    for arg in sys.argv[1:]:
        n,a,b,*stages=arg.split(',')
        assert set(stages)<=set(('mid','tilt','fine','lift','cool'))
        run(int(n),int(a),int(b),stages)
    print('image run complete')
