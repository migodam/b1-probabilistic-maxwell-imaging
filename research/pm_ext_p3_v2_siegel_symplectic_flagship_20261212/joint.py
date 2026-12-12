"""Exact dynamic program, low-rank factorization, dual and conditional signed-wave witnesses."""
from cavity import *
from calibration import bm
from scipy.special import ndtri
Z,i,j,prod=stages._sign_candidates(12,tuple(A0))
K=(1.-prod[1:])*.5
G=(np.eye(12)[i]-np.eye(12)[j])[:,B0].T.copy()
nodes=np.zeros((4,12),int)
nodes[:,B0]=np.arange(1,33).reshape(4,8)
def link(s,p):
    # Phase-sensitive interference of adjacent-frequency active-hidden observations.
    x=s[:,B0][:,:,A0];y=p[:,B0][:,:,A0]
    corr=lambda a:np.sum(a[:-1].conj()*a[1:],axis=-1)
    L=corr(x)*corr(y).conj()
    w=(norm(x,axis=-1)*norm(y,axis=-1))
    return L.real/np.maximum(np.sqrt(w[:-1]*w[1:]),1e-18)
def block(s,p,eta=.30,details=False):
    C=(s[:,i,j].conj()*p[:,i,j]).real
    edges=eta*link(s,p)
    h=C@prod.T;cost=h[0];paths=[]
    for l in range(3):
        Q=(Z[:,B0]*edges[l])@Z[:,B0].T
        R=cost[:,None]+Q
        paths.append(R.argmax(0))
        cost=h[l+1]+R.max(0)
    ix=[cost.argmax()]
    for path in paths[::-1]:ix.append(path[ix[-1]])
    d=Z[ix[::-1]].copy()
    if not details:return d
    M=np.zeros((33,33))
    for f in range(4):np.add.at(M,(nodes[f,i],nodes[f,j]),C[f])
    M[nodes[:-1,B0],nodes[1:,B0]]=edges
    M=M+M.T
    signs=np.r_[1.,d[:,B0].ravel()]
    assert np.isclose(signs@M@signs,2*max(cost))
    t=times()
    sol=bm.solve_bm(M,rank=4,seed=1302)
    dual=bm.grounded_certificate(M,signs)
    return d,dict(weights=C,couplings=edges,graph=M,dual=dual['ground_factor'],gap=dual['ground_margin'],
        strict=dual['strict'],bm_s=sol['s'],bm_steps=sol['steps'],bm_match=int(np.all(sol['s']*sol['s'][0]==signs)),
        bm_upper=sol['upper'],dp_value=float(max(cost))*2,bm_cpu=elapsed(t)[1])
def witness(s,y,sd,blocks=1):
    # All 4 methods x 8 materials x 2 noise levels x 4 bands, simultaneous 99%.
    # Split error across cut-and-elliptope claims. Dependence across methods and SNR is allowed.
    num=4*8*2*4*blocks
    zcut=-ndtri(.005/(num*len(Z)*(len(Z)-1)))
    zlap=-ndtri(.005/(num*len(i)*2))
    P,ct=merge(y)
    C=(s[:,i,j].conj()*P[:,i,j]).real
    ix=(C@prod.T).argmax(1)
    a=C*prod[ix]
    err=sd*abs(s[:,i,j])/np.sqrt(ct[i,j])
    stats=(a@K.T)/np.maximum(np.sqrt((err**2)@K.T),1e-25)
    lower=np.array([np.linalg.eigvalsh((G*w)@G.T)[0] for w in a-zlap*err])
    return Z[ix],dict(zcut=zcut,zlap=zlap,cut_lower=stats.min(axis=1)-zcut,lap_lower=lower)
def certificate(s,p):
    # Diagnostic transfer of a threshold trained ONLY on historical P3 materials.
    t=max(float(r['err']) for r in read(E/'cert.csv') if r['kind']=='cut')
    sh=s[:,i,j];C=(sh.conj()*p[:,i,j]).real
    ratios=(C@K.T)/np.maximum((abs(sh)**2)@K.T,1e-16)
    return ratios.min(1)-t
def verify():
    rng=np.random.default_rng(37463)
    d=Z[rng.integers(0,len(Z),4)]
    zz=sym(noise(rng,12,4));p=zz+sym(noise(rng,12,4))*.8
    a,t=block(zz,p,details=True)
    b=block(flip(zz,d),p)
    assert np.all(a==b*d)
    assert np.allclose(merge(cross(zz))[0],zz)
    c,test=witness(flip(zz,d),cross(zz),.001)
    assert np.all(d==c) and min(test['lap_lower'])>0
    print('signs, DP, merge, witness',t['bm_match'],t['strict'],test['zcut'],test['zlap'])
if __name__=='__main__':verify()
