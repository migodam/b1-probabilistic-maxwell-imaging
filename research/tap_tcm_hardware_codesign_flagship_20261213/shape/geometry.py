"""Smooth rotated power ellipsoids, with exact geometric derivatives.
Coordinates are in units of one coarse voxel, centered at the ROI origin."""
from pathlib import Path
import os,sys
for key in ('MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import linalg as la
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'data'
sys.path.insert(0,str(ROOT.parent))
PT=np.indices((8,8,8)).reshape(3,-1).T-3.5
SAMPLES={}
for m in (1,2,3,4):
    q=(np.indices((m,m,m)).reshape(3,-1).T-(m-1)/2)/m
    SAMPLES[m]=(PT[:,None,:]+q[None]).reshape(-1,3)
def to16(x):
    return x.reshape(8,8,8,2,2,2).transpose(0,3,1,4,2,5).reshape(16,16,16)
def coarse(x):return x.reshape(8,2,8,2,8,2).mean((1,3,5)).ravel()
def skew(v):
    a,b,c=v
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])
def rot(v):
    # R=R0 exp([v]×), body-frame right Jacobian.
    t=la.norm(v);V=skew(v)
    a=(1.-np.cos(t))/t**2 if t>1.e-5 else .5-t*t/24.
    b=(t-np.sin(t))/t**3 if t>1.e-5 else 1/6.-t*t/120.
    return Rotation.from_rotvec(v).as_matrix(),np.eye(3)-a*V+b*(V@V)
def ellipsoid(x,U,points,soft,derivative):
    # x=[center, semiaxes, intrinsic rotation vector, power, contrast]
    R,Q=rot(x[6:9]);R=U@R
    p=x[9];r=x[3:6];v=(points-x[:3])@R
    # Only points near the transition need gradients.
    y=v/r;z=np.maximum(abs(y),1.e-14)
    h=z**p
    s=h.sum(1)
    rho=s**(1/p)
    radius=np.mean(r)
    t=(1-rho)*(radius/soft)
    tc=np.clip(t,-1.,1.)
    u=.5+tc*(.75-.25*tc**2)
    if not derivative:return u,None
    band=np.nonzero(abs(t)<1.)[0]
    h=h[band];v=v[band];y=y[band];z=z[band]
    s=s[band];rho=rho[band];ff=.75*(1-t[band]**2)/soft
    # Total derivative of the scalar level coordinate.
    dphi=-(ff*radius*rho/s)[:,None]
    dz=dphi*(h/z)*np.sign(y)/r
    dc=-dz@R.T
    dr=-dz*y+((1-rho)*ff/3.)[:,None]
    omega=np.cross(dz,v)@Q
    dp=dphi[:,0]*((h*np.log(z)).sum(1)/p-s*np.log(s)/p**2)
    return u,(band,np.column_stack([dc,dr,omega,dp]))
def model(theta,frames,kind,m=1,derivative=True,raw=False):
    """Analytic soft occupancy, replacing the interior by a second material
    for nested interfaces. Else use a smooth ordered union."""
    points=SAMPLES[m];soft={1:.585,2:.30,3:.20,4:.15}[m]
    X=theta.reshape(-1,11)
    parts=[ellipsoid(x,U,points,soft,derivative) for x,U in zip(X,frames)]
    levels=[]
    if kind=='shell':
        u0,u1=(x[0] for x in parts)
        c=X[0,-1]*(1-u1)+X[1,-1]*u1
        out=u0*c
        if derivative:levels=[(c,u0*(1-u1)),((X[1,-1]-X[0,-1])*u0,u0*u1)]
    else:
        out=np.zeros(len(points))
        for (u,_),x in zip(parts,X):
            if derivative:
                levels=[(a*(1-u),b*(1-u)) for a,b in levels]
                levels.append((x[-1]-out,u))
            out=out+u*(x[-1]-out)
    if raw:return out
    nsub=m**3
    av=out.reshape(512,nsub).mean(1)
    if not derivative:return av,None
    jac=np.zeros((512,len(theta)))
    for j,((u,(ix,J)),(a,b)) in enumerate(zip(parts,levels)):
        if m==1:jac[ix,11*j:11*j+10]=J*a[ix,None]
        else:
            for col in range(10):
                jac[:,11*j+col]=np.bincount(ix//nsub,J[:,col]*a[ix],minlength=512)/nsub
        jac[:,11*j+10]=b.reshape(512,nsub).mean(1)
    return av,jac
def weights(x):return np.maximum(x-.06*np.max(x),0.)**1.35
def axes(w):
    if w.sum()<1e-11:w=np.ones(len(w))
    w=w/w.sum();c=w@PT
    C=(PT-c).T@(w[:,None]*(PT-c))
    eig,V=la.eigh(C)
    V=V[:,::-1].copy()
    if la.det(V)<0:V[:,-1]*=-1
    r=np.sqrt(np.maximum(5*(eig[::-1]-.06),.42))
    return c,np.clip(r,.68,3.7),V
def split(x,n,direction):
    w=weights(x);c,r,V=axes(w)
    seeds=c+np.linspace(-.7,.7,n)[:,None]*(V[:,direction]*r[direction])
    for k in range(14):
        dist=((PT[:,None]-seeds)**2).sum(2)
        label=np.argmin(dist,axis=1)
        groups=[w*(label==j) for j in range(n)]
        new=np.stack([(q@PT)/max(q.sum(),1.e-9) for q in groups])
        if la.norm(new-seeds)<1e-5:break
        seeds=new
    return groups
def pack(c,r,a,p=2.):
    return np.r_[c,r,[0.]*3,p,np.clip(a,.0,4.)]
def init(x):
    w=weights(x);c,r,V=axes(w)
    a=np.clip(np.quantile(x,.99),.2,3.7)
    out=[]
    out.append(('single',[V],pack(c,r,a)))
    # Nested ellipsoid starts with either a void or a core. Coordinates are
    # free on both surfaces, permitting an off-centre or open inclusion.
    for i,(factor,b,outer) in enumerate([(.56,.0,1.15),(.49,1.3,.7)]):
        inner=c.copy()
        dist=la.norm((PT-c)@V/r,axis=1)
        shift=weights(np.where(dist<.88,np.maximum(a-x,0.) if not i else x,0.))
        if shift.sum()>1.e-7:inner=.5*(c+shift@PT/shift.sum())
        out.append(('shell',[V,V],np.r_[pack(c,r*(.955 if not i else 1.065),a*outer),pack(inner,r*factor,b*a)]))
    for n,direction in [(2,0),(2,1),(3,0)]:
        groups=split(x,n,direction)
        shapes=[];frames=[]
        for w in groups:
            center,length,U=axes(w)
            amp=np.clip(np.max(x[w>0]) if any(w>0) else a,.2,3.9)
            shapes.append(pack(center,length,amp));frames.append(U)
        out.append((['','single','pair','triple'][n],frames,np.concatenate(shapes)))
    return out
def bounds(kind):
    out=[]
    for j in range({'single':1,'shell':2,'pair':2,'triple':3}[kind]):
        out+=[(-3.65,3.65)]*3+[(.42,4.25)]*3+[(-1.4,1.4)]*3+[(1.55,5.4),(.0 if j>0 and kind=='shell' else .18,4.)]
    return np.array(out)
def test():
    x=np.clip(2.3-1.1*la.norm(PT,axis=1),0.,3.)
    rng=np.random.default_rng(613)
    for k,frames,u in init(x):
        u=u+rng.normal(size=len(u))*.11;v=rng.normal(size=len(u));v/=la.norm(v)
        for n in (1,2):
            t=1.e-6;z,J=model(u,frames,k,n)
            def f(t):return model(u+t*v,frames,k,n,False)[0]
            err=la.norm((f(t)-f(-t))/(2*t)-J@v)/la.norm(J@v)
            assert err<1.e-6,(k,n,err)
            if n==2:assert la.norm(coarse(to16(model(u,frames,k,2,False,True)))-z)<1e-10
            print(k,n,err)
if __name__=='__main__':test()

