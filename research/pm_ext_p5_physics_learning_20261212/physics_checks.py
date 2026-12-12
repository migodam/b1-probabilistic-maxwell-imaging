"""Test the full multi-code differential and the cubic prior on diagnostic data only."""
from common import *
from infer import load_layers
from contract import ACTIVE, load_transfer
from itertools import product, permutations

def audit():
    t0,p0=wall(),cpu()
    with np.load(ART/'training'/'032.npz') as a:
        assert str(a['split'])=='diagnosis'
        x=.12+.28*a['x']
        obj=make_problem(a['y'],float(a['sigma']))
    rng=np.random.default_rng(251212)
    u=rng.standard_normal(x.shape)
    u/=max(abs(u))
    r,J=obj.evaluate(x)
    before=ledger_sum(obj.model)
    j=J.matvec(u)
    v=rng.standard_normal(len(j))
    dual=abs(v@j-u@J.rmatvec(v))/(np.linalg.norm(v)*np.linalg.norm(j))
    extra=original_mvp(obj.model,before)
    errors=[]; gamma,_=design()
    # Direct independent port feedback solve, full (I-Gamma S), relative to the Schur code.
    for i,s in enumerate(obj.snapshot):
        first=np.eye(16)[:,ACTIVE]
        g=np.zeros((24,16),complex)
        g[:,np.setdiff1d(np.arange(16),ACTIVE)]=gamma[i]
        a=np.linalg.solve(np.eye(16)-g[...,None]*s, np.broadcast_to(first,(24,16,4)))
        w=(s@a)[:,ACTIVE]
        errors.append(float(np.linalg.norm(w-coded(s,gamma[i]))/np.linalg.norm(w)))
    diffs=[]
    for eps in (1e-2,3e-3,1e-3):
        plus=obj.fun(x+eps*u)
        minus=obj.fun(x-eps*u)
        fd=(plus-minus)/(2*eps)
        diffs.append(dict(eps=eps,relative_wave_error=float(np.linalg.norm((fd-j)[:NC])/np.linalg.norm(j[:NC]))))
    # Generic continuous input tests every permutation/reflection, no held-out waves.
    z=rng.uniform(.05,2.7,size=x.shape)
    def group(action):
        ref=action(x,z)
        errs=[]
        for perm in permutations(range(3)):
            for flip in product((-1,1),repeat=3):
                def tr(v):
                    return v.reshape((N,)*3).transpose(perm)[tuple(slice(None,None,s) for s in flip)].ravel()
                errs.append(float(np.linalg.norm(action(tr(x),tr(z))-tr(ref))/np.linalg.norm(ref)))
        return max(errs)
    ae=[group(lambda u,v:learned(u,v,p)) for p in load_layers()]
    be=group(lambda u,v:denoise(v))
    mass=abs(denoise(z).sum()-z.sum())/z.sum()
    def energy(x):
        v=x.reshape((N,)*3)
        return .35**2*sum(np.sum(1-np.exp(-.5*(np.diff(v,axis=i)/.35)**2)) for i in range(3))
    dh=1e-4
    fd=(energy(z+dh*u)-energy(z-dh*u))/(2*dh)
    dg=u@((z-denoise(z))*6/.35)
    return dict(central_differences=diffs,max_state=obj.max_state,schur_replay=errors,
                extra_volume_rhs_for_Jv_and_JT=extra,adjoint_dot_normalized=float(dual),
                cubic_group_size=48,prior_A_errors=ae,prior_B_error=be,mass_error=float(mass),
                energy_direction_relative_error=float(abs(fd-dg)/abs(dg)),wall_s=wall()-t0,cpu_s=cpu()-p0)
if __name__=='__main__':
    result=audit()
    write_json(EVIDENCE/'physics_checks.json',result)
    print(result)
