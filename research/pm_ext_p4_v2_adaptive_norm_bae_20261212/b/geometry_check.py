"""Diagnostic values only. Uses legal inputs at the fixed initial material."""
from common import *
from structured import infer,block_diag

def edf(M):
    t=np.linalg.svd(M,compute_uv=False)
    return float(np.sum(t**2/(1.+t**2)))

def retained(A,G):
    """Trace of local data information under ancillary marginalization, divided by original trace."""
    Z=G.T@A
    return float(1.-np.sum(Z*np.linalg.solve(np.eye(G.shape[1])+G.T@G,Z))/np.sum(A*A))

def geometry(p,models,cal,cache):
    F=len(p['freq'])
    J=[];B=[]
    for k in range(F):
        offset=p['z_empty_fine'][k]-p['z_empty_coarse'][k]
        key=(k,offset.tobytes())
        if key not in cache:
            m=EmptyCalibratedModel(models[k],offset)
            cache[key]=inv._scattering(m,np.full(N,.12),True)
        S,dS=cache[key]
        g=p['gamma'][k]
        q,dq=load(S,p['active'],g,dS)
        _,j=cal[k].predict(q,dq)
        sigma=float(np.hypot(p['target_sigma_real'][k],p['model_sigma_real'][k]))
        J.append(inv._Waves(p['target_raw'][k],sigma,4).jacobian(j))
        B.append(loggamma_jac(S,p['active'],g,p['codes'],cal[k],q)/sigma)
    J=np.vstack(J);B=block_diag(*B)
    T=design_phase(p['freq'])*PHI/np.sqrt(3)
    U=design_phase(np.ones(F))*PHI/np.sqrt(3)
    A=np.tile(np.vstack((np.eye(24),np.zeros((24,24)))),(F,1))*AMP/np.sqrt(3)
    G=B@T
    tab=states(p['codes'],p['gamma'])
    L=infer(tab)['L']
    free=np.tile(np.repeat([AMP,PHI],24),F)/np.sqrt(3)
    P,stat=event_model(J,G)
    bias=event_model(np.c_[J,B@U],G)[1]
    amp=event_model(np.c_[J,B@A],G)[1]
    stat.update(nfreq=F,trace_keep_free=retained(J,B*free),trace_keep_tau=retained(J,G),
       trace_keep_static=retained(J,B@L),df_free=edf(P(B*free)),df_delay=edf(P(G)),df_static=edf(P(B@L)),
       rank_with_bias=bias['tau_rank'],min_with_bias=bias['tau_min'],max_with_bias=bias['tau_max'],
       rank_with_amp=amp['tau_rank'],min_with_amp=amp['tau_min'],max_with_amp=amp['tau_max'])
    return stat
