"""Numerical, algebraic and symmetry checks independent of the RF optimizer."""
from common import *
from numpy.linalg import norm,inv
from scipy.linalg import expm
from score import write_csv
from siegel import frame,basis,retract,unpack
from stages import _sign_candidates
from run_imaging import certificate
def star(M): return M.conj().T
def sym(M):return .5*(M+M.T)
def ip(A,B):return np.vdot(A,B).real
def bracket(A,B):return A@B-B@A
def connection(X,Y):
    return .5*(bracket(X,Y)-bracket(star(X),Y)-bracket(star(Y),X))
def disk(S,H,K):
    I=np.eye(len(S))
    return np.trace(inv(I-star(S)@S)@star(H)@inv(I-S@star(S))@K).real
def realify(S):return np.block([[S.real,S.imag],[S.imag,-S.real]])
def error(a,b):return norm(a-b)/max(1,norm(a),norm(b))
def test(seed):
    rng=np.random.default_rng(seed)
    def rand(n): return (rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))/np.sqrt(2*n)
    n=4;I=np.eye(n);O=np.zeros_like(I)
    J=np.block([[O,I],[-I,O]]);L=np.block([[-I,I],[I,I]])
    def proj(X):return (X+J@X.T@J)*.5
    X,Y=proj(rand(2*n)),proj(rand(2*n))
    N=L@expm(.23*Y)
    W=rand(2*n)
    eye=np.eye(2*n)
    def cay(X):return inv(eye-X/2)@(eye+X/2)
    def geod(X):return expm(star(X))@expm(X-star(X))
    h=2e-5
    def gradient(N):return proj(star(N)@(N-W))
    def hessian(X):
        return proj(star(X)@star(N)@(N-W)+star(N)@N@X)+connection(X,gradient(N))
    def f(t):return norm(N@geod(t*X)-W)**2/2
    dh=4e-4
    h2=(f(dh)-2*f(0)+f(-dh))/dh**2
    errors=dict(sp_cay=error((N@cay(X)).T@J@(N@cay(X)),-2*J),
        sp_geo=error((N@geod(X)).T@J@(N@geod(X)),-2*J),
        sp_grad=error((f(h)-f(-h))/(2*h),ip(X,gradient(N))),
        sp_hess=error(h2,ip(X,hessian(X))),sp_sym=error(ip(X,hessian(Y)),ip(Y,hessian(X))))
    S,H,K=sym(rand(n)),sym(rand(n)),sym(rand(n))
    S*=.82/norm(S,2)
    F=frame(S); T=basis(F)
    H1=F@H@F.T;K1=F@K@F.T
    gd=disk(S,H1,K1)
    errors.update(disk_frame=error(gd,ip(H,K)),disk_retract=error(
        (retract(S,F,h*H)-retract(S,F,-h*H))/(2*h),H1))
    v=rng.normal(size=T.shape[1])+1j*rng.normal(size=T.shape[1])
    errors['orthobasis']=error(T@v,(F@unpack(v,n)@F.T)[np.triu_indices(n)])
    R=I-star(S)@S;P=I-S@star(S)
    G=rand(n)
    errors['disk_grad']=error(disk(S,P@sym(G)@R,H1),ip(G,H1))
    B=realify(S);C=inv(eye-B)
    cov=(eye+B)@C
    a=inv(cov)@C
    errors['gaussian_fisher']=error(.5*np.trace((2*a@realify(H1)@C)@(2*a@realify(K1)@C)),4*gd)
    # Exp of the lossless reciprocal wave-chain Lie algebra
    b=rand(n)
    b=(b-star(b))/2
    z=sym(rand(n))
    T=expm(.4*np.block([[b,z],[z.conj(),b.conj()]]))
    a,b,c1,d=T[:n,:n],T[:n,n:],T[n:,:n],T[n:,n:]
    Q=inv(c1@S+d)
    S1=(a@S+b)@Q
    E=a-S1@c1
    errors['isometry']=error(gd,disk(S1,E@H1@Q,E@K1@Q))
    errors['reciprocity']=error(S1,S1.T)
    loss=.7
    errors['lossy_ratio']=disk(loss*S,loss*H1,loss*H1)/disk(S,H1,H1)
    return dict(seed=seed,**errors)

def ambiguity():
    # One legal blank S. Two hidden reference choices are equally passive.
    s,g,_,_=inputs(*CASES[0]);s=s[-1];g=g[3]
    z=np.ones(16);z[1::2]=-1
    t=apply(s,z);a=c.coded(s,g);b=c.coded(t,g)
    rng=np.random.default_rng(652661)
    e=rng.standard_normal(a.shape)+1j*rng.standard_normal(a.shape)
    e=e*norm(a)/norm(e)
    rows=[]
    for db in (0,10,30,70,100):
        y=a+e*10**(-db/20)
        rows.append(dict(db=db,network_rel=norm(s-t)/norm(s),max_wave=abs(a-b).max(),
            sse1=norm(c.take_upper(a-y))**2,sse2=norm(c.take_upper(b-y))**2,
            sigma_max=norm(t,2)))
    assert max(q['max_wave'] for q in rows)<1e-13
    write_csv(E/'single_frequency.csv',rows)

def main():
    E.mkdir(exist_ok=True,parents=True)
    data=[test(j) for j in range(48)]
    write_csv(E/'geometry.csv',data)
    stats={k:float(max(q[k] for q in data)) for k in data[0] if k!='seed'}
    print(stats)
    assert all(v<(2e-5 if k=='sp_hess' else 5e-7) for k,v in stats.items() if k!='lossy_ratio')
    assert stats['lossy_ratio']<1
    ambiguity()
    rows=[]
    for e in 10.**(-np.arange(1,9)):
        for sign in (-1.,1.):
            s=sign*(1-e)
            rows.append(dict(s=s,defect=e,cayley_jac=2/(1+s)**2,
                metric=1/(1-s*s)**2,natural_grad_unit_covector=(1-s*s)**2))
    write_csv(E/'boundary.csv',rows)
if __name__=='__main__':main()
