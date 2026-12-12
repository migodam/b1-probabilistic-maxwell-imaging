"""Low dimensional physical calibration. No labels, held-out waves or session metadata."""
from common import *
from functools import lru_cache
from itertools import product
from scipy.linalg import block_diag

def stack(z):
    return np.concatenate((z.real,z.imag),axis=-1).ravel()
def complexify(v):
    z=v.reshape(-1,2,8,3)
    return z[:,0]+1j*z[:,1]

@lru_cache(maxsize=2)
def design_prior(F):
    freq=FREQ[:F]
    q=np.arange(3,dtype=int)[:,None]
    t=np.ones((1,3,3))
    evaluate=lambda z:np.stack([loads(q,f,z)[:,0] for f in freq])
    nom=evaluate(t)
    # Three-state R/L/C tangent. The RLC variables are real, independent, time invariant.
    A=np.empty((6*F,9))
    for k in range(9):
        d=np.zeros_like(t);d.ravel()[k]=1.e-5
        A[:,k]=stack(np.log(evaluate(t+d)/evaluate(t-d)))*.005/(2.e-5*np.sqrt(3))
    P=np.zeros((F,2,3))
    P[:,1,:]=freq[:,None]*PHI/np.sqrt(3)
    B=np.zeros((F,2,3,3))
    B[:,0]=np.eye(3)*AMP/np.sqrt(3)
    B=B.reshape(-1,3)
    P=P.ravel()
    estimates=[]
    for comb in product((.995,1.005),repeat=3):
        estimates.append(np.log(evaluate(np.tile(comb,(1,3,1)))/nom))
    # Empirical envelope of corner values with slack, not an interval-arithmetic certificate.
    estimates=np.array(estimates)
    amp=np.max(abs(estimates.real),axis=0)*1.02+2e-6
    phase=np.max(abs(estimates.imag),axis=0)*1.02+2e-6
    estimates={}
    for kind in ('common','free'):
        if kind=='common':
            E=np.concatenate((P[:,None],B),axis=-1)
        else:
            E=np.diag(np.tile(np.r_[np.full(3,AMP),np.full(3,PHI)],F)/np.sqrt(3))
        # 2e-5 log-unit model floor for the neglected second order contact terms.
        C=A@A.T+E@E.T+4e-10*np.eye(len(P))
        K=np.linalg.solve(C,A).T
        cov=np.eye(9)-K@A
        L=np.linalg.cholesky((cov+cov.T)*.5)
        estimates[kind]=(K,L,np.linalg.solve(C,E).T)
    return nom,A,amp,phase,estimates

def infer(tab,force=False):
    F=len(tab);freq=FREQ[:F]
    nom,A,a,p,estimates=design_prior(F)
    d=np.log(tab/nom[:,None,:])
    # Deterministic guard. An in-envelope characterized fixture stays unchanged.
    silent=bool(np.all(abs(d.real)<=a[:,None,:]) and np.all(abs(d.imag)<=p[:,None,:]))
    # Per-port delay must be consistent at every contact and frequency.
    low=((d.imag-p[:,None,:])/freq[:,None,None]).max(axis=(0,2))
    high=((d.imag+p[:,None,:])/freq[:,None,None]).min(axis=(0,2))
    common=bool(np.all(np.maximum(low,-PHI)<=np.minimum(high,PHI)))
    branch='none' if silent and not force else 'common' if common or force else 'free'
    base=np.repeat(nom[:,None,:],8,axis=1)
    incidence=np.arange(48*F).reshape(F,2,8,3)
    mu=np.zeros(48*F);L=np.zeros((48*F,72));tau=np.zeros(8)
    z0=np.zeros(72); Z=np.zeros((72,72)); basis=np.zeros((48*F,72))
    if branch!='none':
        K,U,D=estimates[branch]
        for k in range(8):
            z=stack(d[:,k,:])
            ix=incidence[:,:,k,:].ravel()
            coeff=np.clip(K@z,-np.sqrt(3.),np.sqrt(3.))
            mu[ix]=A@coeff
            L[ix,9*k:9*(k+1)]=A@U
            z0[9*k:9*(k+1)]=coeff
            Z[9*k:9*(k+1),9*k:9*(k+1)]=U
            basis[ix,9*k:9*(k+1)]=A
            if branch=='common':
                tau[k]=np.clip((D@z)[0],-np.sqrt(3),np.sqrt(3))*PHI/np.sqrt(3)
    estimate=tab.copy() if branch=='none' else base*np.exp(complexify(mu))
    return dict(branch=branch,shared=common,exact_guard=silent,nominal=base,
                estimate=estimate,L=L,mu=mu,tau=tau,Z=Z,z0=z0,basis=basis)

def linear_update(P,B,r):
    S=P(B)
    return -np.linalg.solve(S.T@S+np.eye(S.shape[1]),S.T@P(r))

def derive(tab,A,B,r):
    """All J and r are at the same legal material pilot and in the same real units."""
    F=len(tab);freq=FREQ[:F]
    law=infer(tab)
    T=design_phase(freq)*PHI/np.sqrt(3)
    P,geom=event_model(A,B@T)
    # Without RLC design knowledge. Parameter is the correction applied to the reported table.
    z=linear_update(P,B@T,r)
    shift=T@np.clip(z,-np.sqrt(3),np.sqrt(3))
    delay=tab*np.exp(complexify(shift))
    # With a calibrated nominal design. Conditional correction confined to physical tangent.
    L=law['L']
    c=stack(np.log(law['estimate']/tab).reshape(F,-1))
    dz=linear_update(P,B@L,r+B@c)
    z0=law['z0']
    correction=law['basis']@(np.clip(z0+law['Z']@dz,-np.sqrt(3.),np.sqrt(3.))-z0)
    calib=law['estimate']*np.exp(complexify(correction)) if law['branch']!='none' else tab.copy()
    geom.update(branch=law['branch'],shared=law['shared'],exact_guard=law['exact_guard'],
        projected_update_norm=float(np.linalg.norm(correction)),wave_latent_norm=float(np.linalg.norm(dz)),
        projected_innovation_rms=float(np.linalg.norm(P(r))/np.sqrt(len(r))))
    tables=dict(v8=tab,nominal=law['nominal'],delay=delay,forced=infer(tab,True)['estimate'],
                guard=law['estimate'],adaptive=calib)
    assert max(np.max(abs(u)) for u in tables.values())<1.
    return tables,geom,law['tau'],-shift.reshape(F,2,8,3)[0,1,:,0]
