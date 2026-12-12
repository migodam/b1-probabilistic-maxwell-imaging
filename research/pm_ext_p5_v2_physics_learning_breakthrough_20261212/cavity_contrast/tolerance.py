"""Code-coherent tolerance propagation at 3 GHz. The solver never reads the draw."""
from runtime import *
STD=.005/np.sqrt(3.)
def derivative_gamma():
    w=2*np.pi*HARDWARE_FREQUENCY_HZ
    L=-1j*w*.6e-9
    M=1j*50.
    P=1./(1./1.e5-1j*w*.15e-12)
    z=np.array([2.+L,2.+L+M,P+L])
    d=np.array([[2.,L,0.],[2.,L,-M],[P**2/1.e5,L,1j*w*.15e-12*P**2]])
    return (10.**(-2./20.)*100./(z+50.)**2)[:,None]*d

def response_matrix(S,code,gamma):
    assert S.shape==(12,12) and code.shape==gamma.shape==(20,8)
    expected=loads(code,ron=2.,loss=2.)
    assert np.max(abs(expected-gamma))<1e-12
    active=ACTIVE[4]; p=passive_indices(12,active)
    s=S[np.ix_(p,p)]
    t=np.linalg.solve(np.eye(8)-s*gamma[:,None,:],np.broadcast_to(S[np.ix_(p,active)],(20,8,4)))
    dg=np.eye(3)[code][...,None]*derivative_gamma()
    dw=np.einsum('kpi,kpj,kpsl->kijpsl',t,t,dg).reshape(20,4,4,72)
    return real_rows(upper_jac(dw))

class Whitening:
    def __init__(self,S,code,gamma):
        start=clock()
        self.map=response_matrix(S,code,gamma)*(STD/sigma())
        self.lower=cholesky(np.eye(400)+self.map@self.map.T,lower=True,check_finite=False)
        vals=np.maximum(0.,np.linalg.eigvalsh(self.map.T@self.map))
        self.stats=dict(tangent_rank=int(np.sum(vals>max(vals)*1.e-12)),
            effective_rank=np.sum(vals/(1.+vals)),rms_prediction=float(np.linalg.norm(self.map)/np.sqrt(400.)),
            largest_variance=float(vals[-1]),whitening_s=clock()-start)
    def apply(self,x):return solve_triangular(self.lower,x,lower=True,check_finite=False)

def real(y):
    u=upper(y).ravel()
    return np.r_[u.real,u.imag]

def validate(key,S,data,whitening,index):
    """Independent validation only. Directional derivative and finite switch perturbation."""
    c=data['code'];g=data['gamma']
    gen=np.random.default_rng(8741200+index)
    def forward(factor):
        z=loads(c,ron=2.,loss=2.,tolerance=factor)
        return real(load(S,ACTIVE[4],z)[0])
    v=gen.standard_normal((8,3,3))
    h=1.e-5
    fd=(forward(1.+h*v)-forward(1.-h*v))/(2*h)
    A=whitening.map
    direct=A@v.ravel()*sigma()/STD
    error=np.linalg.norm(fd-direct)/np.linalg.norm(direct)
    assert error<1.e-6
    z0=real(load(S,ACTIVE[4],g)[0])
    exact=(forward(data['tolerance'])-z0)/sigma()
    linear=A@((data['tolerance']-1.).ravel()/STD)
    seen=whitening.apply(exact)
    sampled=gen.uniform(.995,1.005,(512,8,3,3))
    nonlin=np.stack([(forward(s)-z0)/sigma() for s in sampled])
    lin=(sampled-1.).reshape(-1,72)@A.T/STD
    res=whitening.apply(np.eye(400)+A@A.T)
    ident=whitening.apply(res.T)
    check=float(np.max(abs(ident-np.eye(len(ident)))))
    assert check<1e-11
    return dict(case=key,derivative=error,identity=check,
      draw_rms=rms(exact),whitened_rms=rms(seen),draw_error=rms(linear-exact)/rms(exact),
      mc_samples=len(sampled),mc_rms=rms(nonlin),mc_linear_rms=rms(lin),
      mc_relative=rms(lin-nonlin)/rms(nonlin),mc_mean_rms=rms(np.mean(nonlin,axis=0)),
      mc_trace_over_theory=400*np.mean(nonlin**2)/np.sum(A**2),**whitening.stats)
