"""Cache deterministic public linear operators only, for single-thread replay."""
from cavity import *
from types import SimpleNamespace
def get(l):
    path=B/'cache'/f'mode_{l}.npz'
    if not path.exists():
        m=make(freq[l],6)
        save(path,**{k:getattr(m,k) for k in ('_g','_b','_feed','_c','gain','voxel','_beta','ports','shape')})
    x=load(path)
    x['ports']=int(x['ports']);x['shape']=tuple(x['shape'])
    model=object.__new__(geometry.StrongPecVolume)
    model.__dict__.update(x)
    return model
if __name__=='__main__':
    for l in range(len(freq)):
        t=times(); m=get(l); x=np.full(216,.43)
        w=field(m,x,True)
        print(l,norm(w[0]),elapsed(t))
