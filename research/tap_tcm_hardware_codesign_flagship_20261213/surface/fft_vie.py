"""Three-component FFT convolution + open-circuit RWG reaction.
The PDNI integrated dyadic stencil (P6 surface/volume.py) is re-used
and conjugated for positive time convention; the FFT is not conjugated.
"""
from scipy.fft import fftn, ifftn, next_fast_len
from common import *

SIDE3=.24

def dyadic(offset, k):
    """SRAP free-space dyadic with an explicit frequency."""
    radius = np.linalg.norm(offset, axis=-1)
    unit = offset / radius[..., None]
    outward = unit[..., :, None] * unit[..., None, :]
    return (np.exp(-1j * k * radius) / (4 * np.pi * radius))[..., None, None] * (
        k**2 * (np.eye(3) - outward)
        + (-1j * k / radius - 1 / radius**2)[..., None, None] * (np.eye(3) - 3 * outward)
    )


def cube_self(h, k):
    """Cube self term by its exact dyadic trace and scalar Duffy quadrature."""
    u, w = np.polynomial.legendre.leggauss(16)
    u, v, w_coord = np.meshgrid((1 + u) / 2, (1 + u) / 2, (1 + u) / 2, indexing="ij")
    weights = np.einsum("i,j,k->ijk", w, w, w) / 8
    radius = (h / 2) * u * np.sqrt(1 + v**2 + w_coord**2)
    integral = 24 * (h / 2)**3 * np.sum(weights * u**2 * np.exp(-1j * k * radius) / (4 * np.pi * radius))
    return (2 * k**2 * integral - 1) / 3


class Kernel3:
    def __init__(self, n, side=SIDE3, k=K, chart="integrated"):
        self.n, self.side, self.k = n, side, k
        self.h = side / n
        offsets = np.arange(1 - n, n)
        centers = (np.arange(n) + 0.5 - n / 2) * self.h
        self.points = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), -1).reshape(-1, 3)
        offsets_xyz = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), -1)
        off = np.any(offsets_xyz != 0, axis=-1)
        kernel = np.zeros(off.shape + (3, 3), dtype=complex)
        locations = self.h * offsets_xyz[off]
        kernel[off] = self.h**3 * dyadic(locations, k)
        if chart == "integrated":
            near = off & (np.max(abs(offsets_xyz), axis=-1) <= 2)
            xyz = self.h * offsets_xyz[near]
            u, w = np.polynomial.legendre.leggauss(4)
            points = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
            weights = np.einsum("i,j,k->ijk", w, w, w).ravel() / 8
            kernel[near] = self.h**3 * np.einsum(
                "q,xqij->xij", weights, dyadic(xyz[:, None] - 0.5 * self.h * points, k)
            )
            self.self_term = cube_self(self.h, k)
        else:
            self.self_term = -1 / 3 - 1j * k**3 * self.h**3 / (6 * np.pi)
        kernel[~off] = self.self_term * np.eye(3)
        self.pad = next_fast_len(2 * n - 1)
        ix = offsets % self.pad
        shape = (self.pad,) * 3 + (6,)
        stencil = np.zeros(shape, dtype=complex)
        r, c = np.triu_indices(3)
        stencil[np.ix_(ix, ix, ix)] = kernel[..., r, c]
        self.hat = fftn(stencil, axes=(0, 1, 2))
        self.hat_h = self.hat.conj()

    def apply(self, field, adjoint=False):
        n = self.n
        axes = (0, 1, 2)
        field = field.reshape(n, n, n, 3, -1)
        x = fftn(field, s=(self.pad,) * 3, axes=axes)
        c = self.hat_h if adjoint else self.hat
        c = c[..., None]
        y = np.empty_like(x)
        y[..., 0, :] = c[..., 0, :] * x[..., 0, :] + c[..., 1, :] * x[..., 1, :] + c[..., 2, :] * x[..., 2, :]
        y[..., 1, :] = c[..., 1, :] * x[..., 0, :] + c[..., 3, :] * x[..., 1, :] + c[..., 4, :] * x[..., 2, :]
        y[..., 2, :] = c[..., 2, :] * x[..., 0, :] + c[..., 4, :] * x[..., 1, :] + c[..., 5, :] * x[..., 2, :]
        return ifftn(y, axes=axes)[:n, :n, :n].reshape(n**3 * 3, -1)


def occupied(n,p,sub=1):
    x,h=engine.grid(n)
    inside=occupancy(x,p)
    if sub==1:
        return inside.reshape(n,n,n).astype(float)
    v=np.arange(sub)/sub+.5/sub-.5
    shifts=h*np.stack(np.meshgrid(v,v,v,indexing='ij'),-1).reshape(-1,3)
    near=la.norm(x-p[2:5],axis=1)<=p[1]*1.55+h
    val=np.zeros(len(x))
    val[near]=np.mean(occupancy((x[near,None]+shifts).reshape(-1,3),p).reshape(-1,len(shifts)),axis=1)
    return val.reshape(n,n,n)

class Volume:
    """Global Arnoldi reduction of the *full* shifted Maxwell family.
    All 12 port incident fields are carried as one Frobenius vector.
    """
    def __init__(self,metal,p,n=12,sub=1,max_order=68,crop=True,feedback=True,blocked=False):
        t=Cost()
        self.p,self.n,self.sub,self.metal=p,n,sub,metal
        occ=occupied(n,p,sub)
        lo,hi=[f(np.argwhere(occ>0),axis=0) for f in (np.min,np.max)]
        nc=int(max(hi-lo+1)) if crop else n
        if not crop: lo=np.zeros(3,int)
        lo=np.minimum(lo,n-nc)
        sel=tuple(slice(a,a+nc) for a in lo)
        masked=occ[sel].ravel()
        h=SIDE3/n
        self.kernel=Kernel3(nc,h*nc)
        self.mask=np.repeat(masked>0,3)
        self.fill=np.repeat(masked[masked>0],3)
        self.dof=len(self.fill)
        grid=engine.grid(n)[0].reshape(n,n,n,3)
        x=grid[sel].reshape(-1,3)[masked>0]
        self.cropped=nc
        self.evaluations=0
        self.calls=0
        # Source and observer are strictly dual.
        F=rwg.field(metal.mesh,K,x).reshape(self.dof,-1)
        F*=h**1.5
        self.F=F
        self.src=F@metal.J
        self.rhs=self.fill[:,None]*self.src
        if feedback:
            if blocked:
                self.back=np.empty((F.shape[1],self.dof),complex,order='F')
                for j in range(0,self.dof,224):
                    self.back[:,j:j+224]=Q*metal.T(F[j:j+224].T)
            else:
                self.back=Q*metal.T(F.T)
            self.react=F@self.back if self.dof<=1800 else None
        else:
            self.back=None
            self.react=None
        self.angular=Cost()
        self.build(max_order)
        self.cost=t.read()

    def matvec(self,x):
        self.evaluations+=x.shape[1]
        pad=np.zeros((len(self.mask),x.shape[1]),complex)
        pad[self.mask]=x
        y=self.kernel.apply(pad)[self.mask]
        if self.react is not None:
            y+=self.react@x
        elif self.back is not None:
            y+=self.F@(self.back@x)
        return self.fill[:,None]*y

    def build(self,max_order):
        rhs=self.rhs
        H=np.zeros((max_order+1,max_order),complex)
        V=np.empty((max_order+1,rhs.size),complex)
        B=np.empty((12,12,max_order),complex)
        beta=la.norm(rhs)
        V[0]=rhs.ravel()/beta
        for j in range(max_order):
            v=V[j].reshape(rhs.shape)
            B[...,j]=self.src.T@v
            w=self.matvec(v).ravel()
            W=V[:j+1]
            for _ in range(2):
                c=(W@w.conj()).conj()
                w-=c@W
                H[:j+1,j]+=c
            H[j+1,j]=la.norm(w)
            if H[j+1,j].real < 1e-14: break
            if (j+1)%6==0 and j>=11:
                rhs0=np.eye(j+1,1,dtype=complex)[:,0]
                x=la.solve(np.eye(j+1)/(4-.04j)-H[:j+1,:j+1],rhs0)
                if abs(H[j+1,j]*x[-1])<5e-12: break
            V[j+1]=w/H[j+1,j]
        self.beta,self.order=beta,j+1
        self.H=H[:j+1,:j+1]
        self.W=V[:j+1]
        self.B=B[...,:j+1]

    def solve(self,eps,*,details=False):
        self.calls+=1
        chi=eps-1
        vec=np.zeros(self.order,complex)
        vec[0]=chi*self.beta
        c=la.solve(np.eye(self.order)-chi*self.H,vec,check_finite=False)
        if not details:
            return self.metal.z0-Q*(self.B@c)
        j=(c@self.W).reshape(self.rhs.shape)
        residual=j-chi*self.matvec(j)-chi*self.rhs
        err=np.max(la.norm(residual,axis=0)/np.maximum(la.norm(chi*self.rhs,axis=0),1e-20))
        z=self.metal.z0-Q*self.src.T@j
        return z,j,float(err)

    def direct(self,eps):
        """For one small mesh only, build the raw dyadic matrix by impulses,
        check the shifted solution with an independent dense factorization."""
        n=self.dof
        z=np.empty((n,n),complex)
        for i in range(0,n,32):
            z[:,i:i+32]=self.matvec(np.eye(n,dtype=complex)[:,i:i+32])
        j=la.solve(np.eye(n)-(eps-1)*z,(eps-1)*self.rhs)
        return self.metal.z0-Q*self.src.T@j
