"""Spectral Galerkin PMCHWT on a smooth radial graph with true double integrals.
The four layer operators are not diagonalized. Real surface harmonics are
Piola transported from S^2. Distances in the radial series are dimensionless.
"""
import math
from common import *

def sphere(n):
    x,w=np.polynomial.legendre.leggauss(n)
    phi=np.arange(2*n)*np.pi/n
    z=np.repeat(x,len(phi))
    a=np.tile(phi,len(x))
    t=np.sqrt(1-z*z)
    u=np.column_stack((t*np.cos(a),t*np.sin(a),z))
    return u,np.repeat(w,len(phi))*np.pi/n


def harmonic(u,L):
    """Real orthonormal regular solid harmonics and their gradients on S^2."""
    x,y,z=u.T
    w=x+1j*y
    nm=L*(L+2)
    values=np.empty((len(u),nm))
    grad=np.empty((len(u),nm,3))
    key=np.empty(nm,int)
    ix=0
    for m in range(L+1):
        # Complex polynomial in w=x+i y, z; derivatives wrt w and z.
        base=(-1)**m*math.prod(range(1,2*m,2))
        b=base*w**m
        bw=m*base*w**(m-1) if m else np.zeros_like(w)
        bz=np.zeros_like(w)
        a=aw=az=0
        for ell in range(m,L+1):
            if ell>m:
                h,g=(2*ell-1)/(ell-m),(ell+m-1)/(ell-m)
                a,b,aw,bw,az,bz=b,h*z*b-g*a,bw,h*z*bw-g*aw,bz,h*(z*bz+b)-g*az
            if not ell: continue
            norm=math.sqrt((2 if m else 1)*(2*ell+1)/(4*np.pi)*math.factorial(ell-m)/math.factorial(ell+m))
            for part in ([np.real,np.imag] if m else [np.real]):
                key[ix]=ell
                values[:,ix]=norm*part(b)
                grad[:,ix,0]=norm*part(bw)
                grad[:,ix,1]=norm*part(1j*bw)
                grad[:,ix,2]=norm*part(bz)
                ix+=1
    grad/=np.sqrt(key*(key+1))[None,:,None]
    X=np.cross(u[:,None],grad)
    T=np.cross(u[:,None],X)
    return key,values,X,T


def piola(u,p,L):
    """Return x/a, pulled-back f*dS/a and div(f)*dS."""
    g,dg=shape(u,p)
    ell,Y,X,T=harmonic(u,L)
    B=np.concatenate((X,T),axis=1)
    D=np.concatenate((np.zeros_like(Y),Y*np.sqrt(ell*(ell+1))[None,:]),axis=1)
    B*=g[:,None,None]
    B+=np.einsum('tma,ta->tm',B,dg/g[:,None])[:,:,None]*u[:,None,:]
    return (g[:,None]*u),B,D


def ring(u,n):
    """Regular quadrature chart around each test node. Chord = 2 sin(alpha).
    No coincident node and no diagonal deletion.
    """
    x,w=np.polynomial.legendre.leggauss(n)
    na=2*n
    alpha=np.repeat((x+1)*np.pi/4,na)
    phi=np.tile((np.arange(na)+.5)*(2*np.pi/na),n)
    weights=np.repeat(w,na)*np.sin(2*alpha)*(np.pi/2)*(2*np.pi/na)
    ex=np.cross(u,np.eye(3)[np.argmin(abs(u),axis=1)])
    ex/=la.norm(ex,axis=1)[:,None]
    ey=np.cross(u,ex)
    sources=(np.cos(2*alpha)[None,:,None]*u[:,None]+
            np.sin(2*alpha)[None,:,None]*(np.cos(phi)[None,:,None]*ex[:,None]+np.sin(phi)[None,:,None]*ey[:,None]))
    return sources,weights


class Layers:
    """Power-series factorization of the scalar Green function, derivative
    and divergence term. Reusable across translations, scale, material."""
    def __init__(self,p,L,quad,radial=None,degree=22):
        t=Cost()
        self.p=p
        self.L=L
        self.quad=quad
        self.radial=radial if radial else quad
        self.n=2*L*(L+2)
        self.dof=self.n*2
        self.degree=degree
        self.u,self.weight=sphere(quad)
        x,B,D=piola(self.u,p,L)
        self.x=x
        self.B=B
        self.D=D
        G=np.zeros((3,degree,self.n,self.n))
        # Limit temporary tensors by holding a few test nodes per tile.
        block=max(2,min(42,2700000//(self.n*self.radial**2*2)))
        self.rmax=0.
        for i in range(0,len(x),block):
            sl=slice(i,i+block)
            v,ws=ring(self.u[sl],self.radial)
            nt,ns=v.shape[:2]
            y,C,H=piola(v.reshape(-1,3),p,L)
            d=x[sl,None]-y.reshape(nt,ns,3)
            dist=np.sqrt(np.einsum('tna,tna->tn',d,d))
            self.rmax=max(self.rmax,float(dist.max()))
            C=C.reshape(nt,ns,self.n,3)
            H=H.reshape(nt,ns,self.n)
            W=np.empty((nt,degree,ns))
            W[:,0]=(self.weight[sl,None]*ws[None,:]/(4*np.pi))/dist
            for j in range(1,degree):
                W[:,j]=W[:,j-1]*dist/j
            Hproj=W@H
            Vproj=(W@C.reshape(nt,ns,-1)).reshape(nt,degree,self.n,3)
            curl=np.cross(d[:,:,None,:],C)
            W/=dist[:,None,:]**2
            W*=(np.arange(degree)-1)[None,:,None]
            Kproj=(W@curl.reshape(nt,ns,-1)).reshape(nt,degree,self.n,3)
            # Integrate the target testing functions over the sphere.
            Bt=B[sl].transpose(1,0,2).reshape(self.n,nt*3)
            for j,Pj in [(0,Vproj),(2,Kproj)]:
                G[j]+=Bt@Pj.transpose(1,0,3,2).reshape(degree,nt*3,self.n)
            G[1]+=D[sl].T@Hproj.transpose(1,0,2)
        self.G=G
        self.cost=t.read()
    
    def medium(self,p,s):
        t=K*p[1]*s
        b=(-1j*t)**np.arange(self.degree)
        V,D,H=(b@self.G.reshape(3,self.degree,-1)).reshape(3,self.n,self.n)
        return (1j*t)*V+D/(1j*t),H

    def system(self,p,eps,sym=True):
        s=np.sqrt(eps+0j)
        T0,H0=self.medium(p,1.)
        Ts,Hs=self.medium(p,s)
        cross=H0+Hs
        Z=np.block([[T0+Ts/s,cross],[cross,-T0-s*Ts]])
        return .5*(Z+Z.T) if sym else Z

    def couple(self,p,metal):
        assert self.p[0]==p[0] and np.allclose(self.p[5:],p[5:])
        e,h=metal.fields(p[2:5]+p[1]*self.x)
        b=(self.B*(p[1]*self.weight[:,None,None])).transpose(1,0,2).reshape(self.n,-1)
        R=np.vstack((-b@e.reshape(-1,metal.count), b@h.reshape(-1,metal.count)))
        return Surface(self,p,metal,R)


class Surface:
    def __init__(self,layers,p,metal,R):
        self.layers,self.p,self.metal,self.R=layers,p,metal,R
        self.V=R@metal.J
        self.feedback=R@metal.T(R.T)/ETA
        self.calls=0
    def solve(self,eps,*,sym=True,feedback=True,details=False):
        self.calls+=1
        A=self.layers.system(self.p,eps,sym=sym)
        lhs=A-self.feedback if feedback else A
        state=-la.solve(lhs,self.V,check_finite=False)
        z=self.metal.z0+self.V.T@state/ETA
        if details:
            return z,state,REL(lhs@state,-self.V)
        return z
    def direct(self,eps,code=0):
        m=self.metal
        loads=engine.loads(CFG['off'],TUNE)[code][np.argsort(P)]
        Zm=m.z+(m.b*loads[None,:])@m.b.T
        M=np.block([[Zm,self.R.T/ETA],[self.R,self.layers.system(self.p,eps)]])
        b=np.vstack((2*np.sqrt(50)*m.b[:,A],np.zeros((len(self.R),4))))
        state=la.solve(M,b)
        return np.eye(4)-np.sqrt(50)*m.b[:,A].T@state[:m.count], REL(M@state,b)
