"""Synthetic acquisition. Offline labels never enter the inverse program."""
from common import *
from pmchwt import Layers

def acquire(name):
    t=Cost()
    m=Metal(name)
    rows=[]
    source=load(HERE/'input'/'stars.npz')
    assert source['ids'].tolist()==IDS
    for k,key in enumerate(IDS):
        p,eps=source['p'][k],source['eps'][k]
        start=Cost()
        a=Layers(p,8,16)
        op=a.couple(p,m)
        z,state,res=op.solve(eps,details=True)
        raw=op.solve(eps,sym=False)
        zero=op.solve(1.)
        nofeedback=op.solve(eps,feedback=False)
        assert res<1e-8 and validate(z)['smax']<1.0000001
        assert np.max(abs(p[2:5]+p[1]*a.x))<.12
        M=a.system(p,eps,False)
        np.savez_compressed(OFFLINE/(name+'_'+key+'.npz'),z=z,p=p,eps=eps,state=state,raw_z=raw,no_feedback=nofeedback,
                            zero_z=zero,z0=m.z0,residual=res,raw_matrix_sym=REL(M,M.T))
        rows.append(dict(id=key,stage='acquire',**start.read()))
        print(name,key,rows[-1],flush=True)
        del op,a
    table(DATA/(name+'_acquire.csv'),rows)
    dump(DATA/(name+'_acquire.json'),dict(**t.read(),metal=m.info))

def publish(name):
    source=load(HERE/'input'/'stars.npz')
    l,ix,w=settings(name)
    assert len(w)==20 and min(w)>0
    noise=SIGMA/np.sqrt(np.repeat(w,10))
    obs=[];hidden=[]
    for k,key in enumerate(IDS):
        truth=load(OFFLINE/(name+'_'+key+'.npz'))
        z=truth['z']
        y=train(z,name)+noise*source['direction'][k]
        yb=held(z)+SIGMA*source['held'][k]
        obs.append(y)
        hidden.append(yb)
    np.savez_compressed(LEGAL/(name+'.npz'),y=obs,sigma=noise,z0=truth['z0'],l=l,ix=ix,w=w)
    np.savez_compressed(OFFLINE/(name+'_held.npz'),noisy=hidden)

if __name__=='__main__':
    if sys.argv[1]=='acquire': acquire(sys.argv[2])
    elif sys.argv[1]=='publish': publish(sys.argv[2])
    else: raise ValueError(sys.argv)
