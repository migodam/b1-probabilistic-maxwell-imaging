"""Traditional thermal objective on the same continuation and number of evaluations."""
import optimize as sol
from optimize import *
def quadratic(x,n,prior):
    mass,ridge,tv,eps=prior
    assert eps==0.
    gap=difference(x,n)
    return .5*ridge*x.square().sum()+.5*tv*gap.square().sum(),th.full_like(gap,tv)
def run(first=0,last=36):
    with np.load(OUT/'legal/design12.npz') as z:nom=z['gamma']
    fs=models(12,False)
    for i in range(first,last):
        key=f'c{i:03d}'
        path=OUT/'image'/(key+'_base_heat.npz')
        if path.exists():print('SAVED',path.relative_to(OUT),flush=True);continue
        with np.load(OUT/'legal'/(key+'.npz')) as z:
            y=z['y'];sig=float(z['sigma'])
        x=np.full((12,)*3,.025)
        clear(fs)
        old=sol.regular
        try:
            sol.regular=quadratic
            p=sol.pathfit(fs,x,y,Weight('coded',nom,sig),[(1,7),(2,9),(4,26)],(0.,.15,3.,0.),inner=192)
        finally:sol.regular=old
        pred=predict(fs,p,nom,False)
        device=th.cuda.get_device_name() if DEVICE=='cuda' else DEVICE
        print('thermal',key,p['train_rms'],round(p['wall'],3),p['stops'],p['cost'][3],flush=True)
        save(path,**p,**pred,device=device,scale=1.,setup=sum(f.setup for f in fs),n=12,m=12,reused=False,n_contact=0)
if __name__=='__main__':
    hardware();run(*map(int,sys.argv[1:]))
