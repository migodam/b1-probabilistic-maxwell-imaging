"""RF +jwt, dimensionless Y at 50 ohms. No scored labels enter the chart solver."""
from pathlib import Path
import numpy as np, os,csv,time,json
from numpy.linalg import solve,inv
from functools import lru_cache
V=Path(__file__).resolve().parent
D=Path(os.environ.get('PAPERC_OUT',V.parents[1]/'.artifacts'/V.name))
O=V.parents[1]/'.artifacts/tmtt_active_calibration_flagship_20261213'
E=Path(os.environ.get('PAPERC_TABLES',V/'evidence'))
for p in [D,E,D/'legal',D/'truth',D/'pred',D/'seeds']:p.mkdir(exist_ok=True,parents=True)
KEYS=['VAT6','VAT10','Murata','NIST','NPL']
def tick():return np.array([time.perf_counter(),time.process_time()])
def t(x):return x.swapaxes(-1,-2)
def sym(x):return (x+t(x))/2
def norm(x):return np.linalg.norm(x,axis=(-2,-1))
def err(x,y):return 100*norm(x-y)/np.maximum(norm(y),1e-15)
def save(path,**kw):
    with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**kw)
    path.with_suffix('.part').replace(path)
def write(name,rows):
    with (E/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def read(name):
    with (E/name).open() as f:return list(csv.DictReader(f))
def unpack(file):
    with np.load(file) as f:return dict(f)
def cy(y):
    I=np.eye(y.shape[-1])
    return 2*inv(I+y)-I
def cascade(F,S):
    A,B,C,H=blocks(F)
    return A+B@S@solve(np.eye(S.shape[-1])-H@S,C)
def blocks(m):
    n=m.shape[-1]//2
    return m[...,:n,:n],m[...,:n,n:],m[...,n:,:n],m[...,n:,n:]
def block(a,b,c,d):
    return np.concatenate([np.concatenate([i,j],-1) for i,j in [(a,b),(c,d)]],-2)
def wave(m,y):
    a,b,c,d=blocks(m)
    return (a@y+b)@inv(c@y+d)
def decode(m,w):
    a,b,c,d=blocks(m)
    return solve(a-w@c,w@d-b)
def series(u,r):return u@inv(np.eye(u.shape[-1])+r*u)
def recover(h,r):
    z=h@h/4+h/r
    # principal matrix root for diagonalizable inputs, with a Schur fallback
    d,VV=np.linalg.eig(z)
    root=(VV*np.sqrt(d+0j)[...,None,:])@inv(VV)
    if np.any(np.linalg.cond(VV)>1.e7):
        from scipy.linalg import sqrtm
        root=np.array([sqrtm(a) for a in z.reshape(-1,*z.shape[-2:])]).reshape(z.shape)
    return sym(h/2+root)
def standards(n):
    I=np.eye(n);edge=I-np.roll(I,1,axis=0)
    L=edge.T@edge/(2 if n==2 else 1)
    return np.stack([0*I,.58*I,1.16*I,np.diag(np.linspace(.21,1.37,n)),.48*I+.47*L]).astype(complex)
v=np.array([np.exp(1j*np.pi/4),-np.exp(-1j*np.pi/4)])
K=np.outer(v,v)
JLOAD=.95*np.eye(2)+.47*K
J4=np.concatenate([standards(2)[:3],JLOAD[None]])
def factor(M):
    a=np.argmax(abs(np.diagonal(M,axis1=-2,axis2=-1)),axis=-1)
    i=np.arange(len(a))
    return M[i,:,a]/np.sqrt(M[i,a,a]+0j)[:,None]
def seed(y,w):
    """[batch,state,n,n], scalar first 3. Rebuild E from symmetric rank-one factors."""
    n=y.shape[-1];I=np.eye(n);g=y[1,0,0]
    w0=w[:,0]
    i1,i2=inv(w[:,1]-w0),inv(w[:,2]-w0)
    P=2*g*(i1-i2);T=i1-P/g
    G=-2*P
    def image(i):
        b=w[:,i]-w0
        return sym(P@b@inv(I-T@b)@G)
    if len(y)==4:
        assert n==2
        x=factor((image(3)-.95*G)/.47)
        a=np.argmax(abs(x),axis=1);idx=np.arange(len(a))
        d=x[idx,a]
        z=(2*G[idx,:,a]-x*(G[idx,a,a]/d)[:,None])/d[:,None]
        E=np.stack([x,z],-1)@inv(np.stack([v,v.conj()],-1))
    else:
        L=image(3);mu=np.diag(y[3])
        if n==2:
            E=np.stack([factor((L-mu[1-j]*G)/(mu[j]-mu[1-j])) for j in range(2)],-1)
        else:
            ev,VV=np.linalg.eig(L@inv(G))
            order=abs(ev[:,:,None]-mu[None,None,:]).argmin(1)
            VV=np.take_along_axis(VV,order[:,None,:],2)
            R=inv(VV);E=VV*np.sqrt(np.diagonal(R@G@t(R),axis1=1,axis2=2))[:,None,:]
        R=inv(E); obs=R@image(4)@t(R)
        import itertools
        ss=np.array([(1,)+e for e in itertools.product([-1,1],repeat=n-1)])
        scores=np.einsum('bij,si,sj->bs',(obs*y[4].conj()).real,ss,ss)
        E=E*ss[scores.argmax(1),None,:]
    L=-2*t(inv(E))
    C=sym(T)@L
    return block(L+w0@C,w0@E,C,E)
@lru_cache(None)
def tangent(n):
    I=np.eye(n);Z=0*I;m=[]
    for a in np.eye(n*n).reshape(-1,n,n):
        m.append(block(a,Z,Z,-a.T))
    for i,j in zip(*np.triu_indices(n)):
        b=np.outer(I[i],I[j]);b=(b+b.T)/(2 if i==j else np.sqrt(2))
        m.extend([block(Z,b,Z,Z),block(Z,Z,b,Z)])
    return np.array(m)
def chart(y,w,it=3,initial=None):
    """Right Cayley GN using complete symmetric readout (independent equal noise before sym)."""
    w=sym(w);M=seed(y,w) if initial is None else initial;n=y.shape[-1];I=np.eye(2*n)
    basis=tangent(n);a,b,c,d=blocks(basis[:,None])
    z=y[:,None] if y.ndim==4 else y
    dy=a@z+b-z@(c@z+d)
    for _ in range(it):
        A,B,C,H=blocks(M[:,None]);F=inv(C@y+H);W=(A@y+B)@F
        R=(w-W).reshape(len(w),-1)
        J=((A-W@C)[:,None]@dy@F[:,None]).reshape(len(w),len(basis),-1).transpose(0,2,1)
        h=(np.linalg.pinv(J,rcond=1e-12)@R[...,None])[...,0]
        Om=np.einsum('bi,ikl->bkl',h,basis)
        # Same 3-step cap as parent. Keep last decreasing iterate if line search fails.
        active=np.arange(len(M));cost=np.sum(abs(R)**2,1)
        for j in range(10):
            o=Om[active]*(.5**(j+1))
            trial=M[active]@solve(I-o,I+o)
            ys=y[active] if y.ndim==4 else y
            test=np.sum(abs(wave(trial[:,None],ys)-w[active])**2,axis=(1,2,3))
            ok=test<=cost[active]*(1+1e-12)+1e-27
            M[active[ok]]=trial[ok];active=active[~ok]
            if not len(active):break
    return M
def stats(a):
    return dict(zip(['med','q95','max'],np.percentile(np.where(np.isfinite(a),a,np.inf),[50,95,100])))
def scores(a,b,h,q):
    return {**stats(err(a,b)),**{'wave_'+k:v for k,v in stats(err(h,q)).items()}}

