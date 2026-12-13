"""Offline monolithic RWG-PMCHWT and direct-volume checks on the registered first object."""
from common import *
from pmchwt import Layers
from fft_vie import Volume

def check(name):
    timer=Cost()
    m=Metal(name)
    truth=load(OFFLINE/(name+'_'+IDS[0]+'.npz'))
    p,eps=truth['p'],truth['eps'].item()
    lay=Layers(p,8,16)
    op=lay.couple(p,m)
    l,ix,_=settings(name)
    Zm=m.z+(m.b*l[0][None,:])@m.b.T
    M=np.block([[Zm,op.R.T/ETA],[op.R,lay.system(p,eps)]])
    rhs=np.vstack((2*np.sqrt(50)*m.b[:,ix[0]],np.zeros((len(op.R),4))))
    state=la.solve(M,rhs,check_finite=False)
    reply=np.eye(4)-np.sqrt(50)*m.b[:,ix[0]].T@state[:m.count]
    schur=train(truth['z'],name)[:10]
    out=dict(monolithic=REL(M@state,rhs),schur=REL(reply[FIT],schur),**timer.read())
    del Zm,M,op,lay
    v=Volume(m,p,8,max_order=96,blocked=True)
    z=v.solve(eps)
    zd=v.direct(eps)
    out.update(dict(direct8=REL(z-m.z0,zd-m.z0),dof8=v.dof,**timer.read()))
    assert max(out[k] for k in ['monolithic','schur','direct8'])<1e-8
    dump(DATA/(name+'_closure.json'),out)
    print(name,out,flush=True)
if __name__=='__main__':check(sys.argv[1])
