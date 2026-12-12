"""Finite hardware envelope, outside the policy. Training frequency only, never held measurements."""
from common import *
from network import gamma_to_z
def norms(Y):
    return (abs(upper(Y))**2).sum(-1)
def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def enumerate_all(m,x,tol,S,summary,blank):
    codes,held=pattern()
    base=3**np.arange(8)
    allcodes=(np.arange(3**8)[:,None]//base)%3
    use=codes@base
    allowed=np.ones(len(allcodes),dtype=bool);allowed[held@base]=False
    gamma=hardware_loads(allcodes,ron=2,loss=1,tolerance=tol)
    z,dz=m.forward(x,jac=True)
    s,ds=z_to_s(z,dz)
    tangent=ds@x.ravel()
    L=load_transfer(S,ACTIVE4,gamma)
    amp=L.transpose(0,2,1)@tangent@L
    Y=S[ACTIVE4]@L
    Y0=load(blank,ACTIVE4,gamma)[0]
    fisher=norms(amp)
    contrast=norms(Y-Y0)
    checks=dict(amp_pool_error=relative(fisher[use],summary['direction_FI']))
    for field,r in [('amp',fisher),('wave',contrast)]:
        idx=int(np.argmax(r))
        raw,der=m.loaded_volume(x,ACTIVE4,gamma_to_z(gamma[idx]),jac=True,audit=True)
        direct,dder=z_to_s(raw,der)
        empty=z_to_s(m.loaded_volume(np.zeros_like(x),ACTIVE4,gamma_to_z(gamma[idx]))[0])[0]
        checks[field+'_loaded_relative']=relative(direct,Y[idx])
        checks[field+'_blank_relative']=relative(empty,Y0[idx])
        checks[field+'_direction_relative']=relative(dder@x.ravel(),amp[idx])
    assert max(checks.values())<1e-8
    result=dict(all_fisher=fisher,all_signature=contrast,pool_to_all=use)
    for name,ids in (('pool',use),('eligible',np.flatnonzero(allowed)),('full',np.arange(len(allcodes)))):
        for field,r in [('amp',fisher),('wave',contrast)]:
            rank=ids[np.argsort(-r[ids],kind='stable')[:24]]
            result[f'{name}_{field}_rank']=rank
            result[f'{name}_{field}_cumulative']=np.cumsum(r[rank])
    return result,checks
