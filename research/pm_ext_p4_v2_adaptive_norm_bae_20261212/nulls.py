"""Fresh Gaussian controls, generated and estimated in separate passes on matched 18-cubed fields."""
import sys
from engine import scan,public
from image_run import *
from contract import acquisition_times
from a_prior import draw
def acquire(i):
    path=OUT/'null_ref'/f'z{i}.npz';dest=OUT/'null_y'/f'z{i}.npz'
    if dest.exists() and path.exists():
        for p in (path,dest):print('SAVED',p.relative_to(OUT),flush=True)
        return
    x=draw(i,9)[1].reshape((18,)*3)
    g=public(OUT/'legal/design12.npz')['gamma']
    fs=models(18,True);clear(fs);start=ledger(fs)
    tr=[f.solve(x) for f in fs]
    c=ledger(fs)-start;c[3]=max(a[2] for a in tr)
    S=np.stack([a[0] for a in tr]);h1,h2=waves(S,g)
    clean=training(S,g,'coded')
    rng=np.random.default_rng(74120261212+i)
    sig=acquisition_times(70)['coded']['thermal_sigma']
    z=sig*(rng.standard_normal(clean.shape)+1j*rng.standard_normal(clean.shape))
    z=np.triu(z)+np.triu(z,1).swapaxes(-1,-2)
    save(path,x=x,h1=h1,h2=h2,S=S,cost=c)
    save(dest,y=clean+z,sigma=sig)
def invert(i):
    key=f'z{i}'
    d=public(OUT/'legal/design12.npz')
    p=public(OUT/'null_y'/(key+'.npz'))
    dec=OUT/'decisions'/(key+'.npz')
    if not dec.exists():save(dec,**scan(p['y'],float(p['sigma']),d))
    else:print('SAVED',dec.relative_to(OUT),flush=True)
    h=public(dec)
    write_npz(OUT/'legal'/(key+'.npz'),**p,gamma=h['gamma'],weights=np.ones((4,24)))
    for method in ('base','auto'):fit_one(key,12,'coded',method,['mid'])
if __name__=='__main__':
    hardware()
    for i in range(*map(int,sys.argv[2:])):
        {'acquire':acquire,'invert':invert}[sys.argv[1]](i)
