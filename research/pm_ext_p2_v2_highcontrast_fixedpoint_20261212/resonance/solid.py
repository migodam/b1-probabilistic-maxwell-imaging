"""A single library for all targets. Translation, rotation and contrast are fitted.
Continuous moments, their material derivatives and fixed-grid sensor response.
"""
from moments import *
from scipy.special import spherical_jn,jv
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from itertools import product
def sinc(x):
    y=np.sinc(x/np.pi)
    ok=np.abs(x)>1e-4
    d=np.where(ok,(np.cos(x)-y)/np.where(ok,x,1.),-x/3+x**3/30)
    return y,d
def primitive(kind,p):
    """Unnormalized Fourier transform of the centered unit solid and gradient."""
    if kind=='ball':
        r=norm(p,axis=1)
        s=np.maximum(r,1.e-12)
        g=4*np.pi*np.where(r>.0001,spherical_jn(1,r)/s,1/3-r*r/30)
        d=-4*np.pi*np.where(r>.0001,spherical_jn(2,r)/(s*s),1/15-r*r/210)
        return g,d[:,None]*p
    if kind=='box':
        y,d=sinc(p)
        return 8*np.prod(y,axis=1),8*d*np.roll(y,1,axis=1)*np.roll(y,2,axis=1)
    if kind=='tube':
        rho=norm(p[:,:2],axis=1);t=np.maximum(rho,1e-12)
        b=np.where(rho>.0001,jv(1,rho)/t,.5-rho*rho/16)
        d=-np.where(rho>.0001,jv(2,rho)/(t*t),.125-rho*rho/96)
        s,ds=sinc(p[:,2])
        return 4*np.pi*s*b,4*np.pi*np.column_stack(((s*d)[:,None]*p[:,:2],ds*b))
    raise ValueError(kind)

def parts(family,z):
    """Output primitives c + A B with signed amplitude. Each solid is a sum of such terms."""
    def one(c,A,k):return np.r_[c,A.ravel(),k]
    if family=='pair':
        return np.array([one(z[i:i+3],np.eye(3)*z[i+3],z[8]) for i in [0,4]])
    if family=='layers':
        # A real symmetric square-root matrix represents every oriented ellipsoid.
        def mat(s):
            a,b,c,d,e,f=s
            return np.array([[a,d,e],[d,b,f],[e,f,c]])
        return np.array([one(z[:3],mat(z[3:9]),z[18]),one(z[9:12],mat(z[12:18]),z[19]-z[18])])
    if family=='bored':
        c=z[:3];ro=z[3:6];d=z[6:9];ri=z[9:12]
        U=Rotation.from_rotvec(z[12:15]).as_matrix()
        b=z[15:17];r=z[17];a=z[18]
        h=(ro[2]-d[2]-ri[2])/2
        loc=np.r_[d[:2]+b,ro[2]-h]
        return np.array([one(c,U*ro,a),one(c+U@d,U*ri,-a),one(c+U@loc,U*np.array([r,r,h]),-a)])
    raise ValueError(family)
def kinds(family):return {'pair':('ball','ball'),'layers':('ball','ball'),'bored':('box','box','tube')}[family]
def violation(family,z,extended=.0):
    a=parts(family,z)
    c=a[:,:3]
    A=a[:,3:12].reshape(-1,3,3)
    # Signed inclusions must form a physical object. Bounds on the enclosing material region
    # are enforced at evaluation, not inferred from true supports.
    def outer(i,box=False):
        rad=abs(A[i]).sum(axis=1) if box else norm(A[i],axis=1)
        return abs(c[i])+rad-(.5+extended)
    if family=='pair':return np.r_[outer(0),outer(1),z[3]+z[7]-norm(c[0]-c[1])]
    if family=='layers':
        inv=np.linalg.inv(A[0])
        return np.r_[outer(0),.04-np.linalg.eigvalsh(A[0])[0],.04-np.linalg.eigvalsh(A[1])[0],
            norm(inv@(c[1]-c[0]))+norm(inv@A[1],2)-1.]
    return np.r_[outer(0,True),abs(z[6:9])+z[9:12]-z[3:6]+.001,abs(z[15:17])+z[17]-z[9:11]]
def jac_parts(family,z,extended=0.):
    # Only this 2/3 primitive parameter map is differenced. Volume moments have closed derivatives.
    eps=1.e-6
    a=parts(family,z)
    az=np.empty((a.size,z.size))
    w=violation(family,z,extended)
    wz=np.empty((len(w),z.size))
    for i in range(len(z)):
        t=z.copy();t[i]+=eps;u=z.copy();u[i]-=eps
        az[:,i]=(parts(family,t)-parts(family,u)).ravel()/(2*eps)
        wz[:,i]=(violation(family,t,extended)-violation(family,u,extended))/(2*eps)
    return a,az,w,wz
class Fourier:
    def __init__(self,op,n=0):
        self.op=op
        # cos(x) cos(y) cos(z) is the average of four cosines.
        self.indices=op.harm[:,None,:]*np.array([[1,a,b] for a,b in product([-1,1],repeat=2)])
        self.freq=np.pi*BOX*(self.indices.reshape(-1,3)/L)
        self.phase=self.indices.reshape(-1,3).sum(axis=1)*np.pi/2
        self.factor=1. if not n else np.prod(np.sinc(op.harm*BOX/(2*L*n)),axis=1)
    def element(self,kind,params):
        center=params[:3]
        A=params[3:12].reshape(3,3);amp=params[-1]
        p=self.freq@A
        value,jac=primitive(kind,p)
        phase=self.phase+self.freq@center
        det=abs(np.linalg.det(A))
        w=det*np.cos(phase);z=w*value
        # d det(A) / dA = det(A) A^{-T}.
        g=np.empty((len(w),14));g[:,0]=amp*z
        g[:,1:4]=(amp*(-det*np.sin(phase))*value)[:,None]*self.freq
        j=np.linalg.inv(A).T
        g[:,4:13]=amp*(z[:,None]*j.ravel()+((w[:,None]*self.freq)[:,:,None]*jac[:,None,:]).reshape(-1,9))
        g[:,13]=z
        return g.reshape(-1,4,g.shape[1]).mean(axis=1)*np.asarray(self.factor).reshape(-1,1)
    def raw(self,family,z):
        a,B,w,wz=jac_parts(family,z)
        each=[self.element(k,y) for k,y in zip(kinds(family),a)]
        col=np.column_stack([sum(t[:,0] for t in each)]+[p[:,1:] for p in each])
        return col[:,0],col[:,1:]@B,w,wz
    def matrix(self,family,z):
        c,J,w,wz=self.raw(family,z)
        return self.op.full(self.op.map@c),self.op.map@J,w,wz

def init(family,x,n):
    """All three fits for every material, without an object label."""
    p=grid(n)
    a=np.clip(np.quantile(x,.988),1,11)
    w=np.maximum(x-.12*a,0)
    w=(w+1e-10)/np.sum(w+1e-10)
    c=np.clip(w@p,-.09,.09)
    Q=(p-c).T@((p-c)*w[:,None])
    lam,U=np.linalg.eigh(Q)
    if family=='pair':
        axis=U[:,-1];left=(p-c)@axis<0
        centers=[];radii=[]
        for _ in range(6):
            centers=[(w[m]@p[m])/w[m].sum() for m in (left,~left)]
            left=norm(p-centers[0],axis=1)<norm(p-centers[1],axis=1)
        for m,b in zip((left,~left),centers):
            radii.append(np.clip(np.sqrt(5/3*(w[m]@(norm(p[m]-b,axis=1)**2))/w[m].sum()),.12,.235))
        z=np.r_[centers[0],radii[0],centers[1],radii[1],a]
        lo=np.r_[[-.4]*3,.075,[-.4]*3,.075,.6]
        hi=np.r_[[.4]*3,.365,[.4]*3,.365,12.]
    elif family=='layers':
        r=np.clip(np.sqrt(5*np.diag(Q)),.28,.43)
        # The brightest high-contrast voxels give a seed for the inner displacement.
        s=np.maximum(x-.84*a,0)+1e-10
        ci=c+np.clip((s@p/s.sum()-c),-.10,.10)
        z=np.r_[c,r,0.,0.,0.,ci,.48*r,0.,0.,0.,.77*a,min(a*1.25,11.)]
        lo=np.r_[[-.2]*3,[.21]*3,[-.095]*3,[-.27]*3,[.065]*3,[-.033]*3,.4,.2]
        hi=np.r_[[.2]*3,[.495]*3,[.095]*3,[.27]*3,[.345]*3,[.033]*3,12.,12.]
    elif family=='bored':
        r=np.clip(np.sqrt(2.5*np.diag(Q)),.25,.415)
        z=np.r_[c,r,[0.]*3,.59*r,[0.]*5,.105,a]
        lo=np.r_[[-.20]*3,[.21]*3,[-.075]*3,[.08]*3,[-.46]*3,[-.14]*2,.03,.6]
        hi=np.r_[[.20]*3,[.485]*3,[.075]*3,[.35]*3,[.46]*3,[.14]*2,.26,12.]
    else:raise ValueError(family)
    return np.clip(z,lo+1e-6,hi-1e-6),lo,hi
def mask(family,z,p):
    result=np.zeros(len(p))
    for kind,pr in zip(kinds(family),parts(family,z)):
        q=(p-pr[:3])@np.linalg.inv(pr[3:12].reshape(3,3)).T
        if kind=='ball':inside=np.einsum('ij,ij->i',q,q)<1
        if kind=='box':inside=np.max(abs(q),axis=1)<1
        if kind=='tube':inside=(np.sum(q[:,:2]**2,axis=1)<1)&(abs(q[:,2])<1)
        result+=pr[-1]*inside
    return result
def render(z,n,family,sample=2):
    if family=='voxel':return z
    p=grid(n)
    x=sum(mask(family,z,p+b/n) for b in grid(sample))/sample**3
    assert np.min(x)>=-1.e-8 and np.max(x)<=12.0000001
    return np.clip(x,0.,12.)
def test():
    op=Cosine()
    ft=Fourier(op,32)
    rng=np.random.default_rng(52854)
    rows=[]
    for family in ('layers','pair','bored'):
        z,lo,hi=init(family,rng.random(6**3),6)
        d=rng.normal(size=z.size)
        A,J,_,_=ft.matrix(family,z)
        eps=2.e-6
        a=ft.matrix(family,z+eps*d)[0]
        b=ft.matrix(family,z-eps*d)[0]
        num=(a-b)/(2*eps);ana=op.full(J@d)
        err=norm(num-ana)/norm(num)
        print(family,err)
        assert err<1e-7
        rows.append(dict(family=family,derivative=err))
    save_csv(ROOT/'solid_check.csv',rows)
if __name__=='__main__':test()
