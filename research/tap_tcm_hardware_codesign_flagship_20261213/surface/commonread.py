"""Offline only. Score all chosen continuous geometries on both real finite arrays at S8."""
from common import *
from pmchwt import Layers
from fit import ARMS
from score import sealed

def replay(name):
    t=Cost()
    m=Metal(name)
    banks={k:sealed(k) for k in ('S1','S2')}
    tasks={}
    for n,bs in banks.items():
        for a,b in bs.items():
            for i,ix in enumerate(b['index']):
                tasks.setdefault(int(ix),[]).append((n,a,i,b['eps'][i]))
    true=[load(OFFLINE/(name+'_'+key+'.npz')) for key in IDS]
    rows=[];zvals=[];family=None;errors=[]
    for ix in sorted(tasks):
        p=library()[ix]
        if int(p[0])!=family:
            L=Layers(p,8,16)
            family=int(p[0])
        op=L.couple(p,m)
        for n,a,i,eps in tasks[ix]:
            z,xi,err=op.solve(eps,details=True)
            errors.append(err)
            zvals.append(z)
            z0=m.z0
            ref=true[i]['z']
            h=held(z)-held(z0)
            h0=held(ref)-held(z0)
            rows.append(dict(fitted=n,read=name,arm=a,id=IDS[i],index=ix,eps=eps.real,held=REL(h,h0),
                   held_abs=RMS(h-h0),all=REL(full(z)-full(z0),full(ref)-full(z0)),residual=err))
        print(name,ix,t.read(),flush=True)
        del op
    assert max(errors)<1e-8
    np.savez_compressed(DATA/(name+'_common.npz'),z=zvals,z0=m.z0)
    table(DATA/(name+'_common.csv'),rows)
    dump(DATA/(name+'_common.json'),dict(max_error=max(errors),**t.read()))
if __name__=='__main__':replay(sys.argv[1])
