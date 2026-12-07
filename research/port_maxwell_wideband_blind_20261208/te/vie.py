"""Independent electric-state PEC spectral volume integral equation.

Only the material-to-material direct longitudinal term is ablated. The
finite-aperture incident field, PEC wall images and readout are unchanged.
"""
from time import perf_counter

import numpy as np
from scipy.fft import dct, dst, fft2, ifft2, idct, idst, next_fast_len
from scipy.sparse import csr_matrix

from rig import BACKGROUND, LENGTH, ROI, port_profiles, scattering


def mode_basis(x,y):
    shape=np.broadcast_shapes(np.shape(x),np.shape(y))
    x,y=(np.broadcast_to(a,shape).ravel() for a in (x,y))
    col=np.clip((x+ROI)/(.0625*ROI),0,32)
    row=np.clip((y+ROI)/(.0625*ROI),0,32)
    ix,iy=np.minimum(col.astype(int),31),np.minimum(row.astype(int),31)
    dx,dy=col-ix,row-iy
    weights=np.stack(((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy))
    outside=(np.maximum(abs(x),abs(y))>=ROI)
    taper=np.minimum((ROI-np.maximum(abs(x),abs(y)))/(.06*ROI),1)
    weights *= np.where(outside,0.,taper)
    indices=np.stack((iy*33+ix,iy*33+ix+1,(iy+1)*33+ix,(iy+1)*33+ix+1))
    return csr_matrix((weights.ravel(),(np.tile(np.arange(x.size),4),indices.ravel())),shape=(x.size,1089))


class DirectLongitudinal:
    """Direct -P_L/eps with matched spectral contact and smooth image correction."""
    def __init__(self,n,domain_n):
        d=np.arange(-n+1,n)
        x,y=np.meshgrid(d,d)
        periodic_n=2*domain_n
        q=np.fft.fftfreq(periodic_n)
        qx,qy=q[None,:],q[:,None]
        q2=qx*qx+qy*qy
        q2[0,0]=1.
        cross=qx*qy/q2
        cross[:,domain_n]=0.
        cross[domain_n,:]=0.
        periodic=ifft2(-np.stack((qx*qx/q2,cross,qy*qy/q2))).real
        local=periodic[:,d[:,None]%periodic_n,d[None,:]%periodic_n]
        # Remove the smooth square-periodic Green image Hessians. The
        # background term enforces Delta g_periodic=delta-1/T^2.
        correction=np.zeros_like(local)
        correction[[0,2]]=1/(2*periodic_n**2)
        for m in range(-12,13):
            for l in range(-12,13):
                if not (m or l):
                    continue
                xx=x+periodic_n*m
                yy=y+periodic_n*l
                denom=2*np.pi*(xx*xx+yy*yy)**2
                image_xx=(yy*yy-xx*xx)/denom
                correction[0]-=image_xx
                correction[1]+=2*xx*yy/denom
                correction[2]+=image_xx
        self.n=n
        self.fft_n=next_fast_len(2*n-1)
        padded=np.zeros((3,self.fft_n,self.fft_n))
        padded[:,d[:,None]%self.fft_n,d[None,:]%self.fft_n]=local-correction
        self.kernel=fft2(padded)/BACKGROUND
        self.kernel.flags.writeable=False

    def __call__(self,mat):
        x,y=fft2(mat,s=(self.fft_n,self.fft_n),axes=(-2,-1)).swapaxes(0,1)
        a,b,c=self.kernel
        out=np.stack((a*x+b*y,b*x+c*y),axis=1)
        return ifft2(out,axes=(-2,-1))[...,:self.n,:self.n]


def dot(a,b):
    return np.einsum('ij,ij->i',a.conj(),b)


def solve_batch(apply,b,rtol=2e-7,limit=190):
    """Batched independent BiCGSTAB; explicit final residual and fail on breakdown."""
    x=b.copy()
    r=b-apply(x)
    r_start=r.copy()
    p=np.zeros_like(r)
    v=np.zeros_like(r)
    rho=np.ones((len(b),1),complex)
    alpha,omega=rho.copy(),rho.copy()
    scale=np.linalg.norm(b,axis=1)
    active=np.ones(len(b),bool)
    performed=0
    for iteration in range(limit):
        active &= np.linalg.norm(r,axis=1)>rtol*scale
        if not active.any():
            break
        ids=np.flatnonzero(active)
        performed=iteration+1
        r0,rr=r_start[ids],r[ids]
        next_rho=dot(r0,rr)[:,None]
        beta=(next_rho/rho[ids])*(alpha[ids]/omega[ids])
        pp=rr+beta*(p[ids]-omega[ids]*v[ids])
        vv=apply(pp)
        aa=next_rho/dot(r0,vv)[:,None]
        s=rr-aa*vv
        t=apply(s)
        den=dot(t,t).real[:,None]
        oo=np.divide(dot(t,s)[:,None],den,out=np.ones_like(aa),where=den>1e-280)
        omega[ids],rho[ids],alpha[ids]=oo,next_rho,aa
        p[ids],v[ids]=pp,vv
        x[ids]+=aa*pp+oo*s
        r[ids]=s-oo*t
        if not np.isfinite(r[ids]).all():
            break
    err=np.linalg.norm(apply(x)-b,axis=1)/scale
    if not np.all(np.isfinite(err)) or err.max()>1.2*rtol:
        raise RuntimeError(f"BiCGSTAB did not converge in {performed} iterations: {err}")
    return x, float(err.max()), performed


class Electric:
    def __init__(self,n,f,kind,drop=False):
        self.n,self.f,self.k,self.kind,self.drop=n,f,2*np.pi*f,kind,drop
        self.h=LENGTH/n
        self.x=(np.arange(n)+.5-n/2)*self.h
        self.roi=np.flatnonzero(abs(self.x)<ROI)
        self.slice=slice(self.roi[0],self.roi[-1]+1)
        self.width=len(self.roi)
        self.modes=mode_basis(self.x[self.roi][None,:],self.x[self.roi][:,None])
        self.components=2 if kind=='te' else 1
        self.dispersion=1+.012j/f
        q=np.arange(n+1)*(np.pi/LENGTH)
        self.qx,self.qy=q[None,:],q[:,None]
        q2=self.qx**2+self.qy**2
        self.q2=np.where(q2>0,q2,1.)
        self.transverse=1/(q2-self.k**2*BACKGROUND)
        self.longitudinal=-1/(self.k**2*BACKGROUND)
        self.direct_long=DirectLongitudinal(self.width,n) if drop else None
        j=np.zeros((16,self.components,n,n))
        if kind=='te':
            for axis in range(2):
                a=port_profiles(kind,self.x[None,:],self.x[:,None],self.h**2,axis)
                j[axis::2,axis]=a.transpose(2,0,1)
        else:
            j[:,0]=port_profiles(kind,self.x[None,:],self.x[:,None],self.h**2).transpose(2,0,1)
        self.b_full=1j*self.k*self.green(j)
        self.b_native=-self.h**2 * j.reshape(16,-1) @ self.b_full.reshape(16,-1).T
        self.b=self.b_full[:,:,self.slice,self.slice].copy().reshape(16,-1)

    def green(self,field):
        opts={'norm':'ortho'}
        if self.kind=='tm':
            tm=dst(dst(field,axis=-1,**opts),axis=-2,**opts)
            return idst(idst(tm*self.transverse[1:,1:],axis=-2,**opts),axis=-1,**opts)
        mx=np.zeros((len(field),self.n+1,self.n+1),complex)
        my=np.zeros_like(mx)
        mx[:,1:,:-1]=dst(dct(field[:,0],axis=-1,**opts),axis=-2,**opts)
        my[:,:-1,1:]=dct(dst(field[:,1],axis=-1,**opts),axis=-2,**opts)
        longitudinal=(self.qx*mx+self.qy*my)/self.q2*(self.longitudinal-self.transverse)
        gx=self.transverse*mx+self.qx*longitudinal
        gy=self.transverse*my+self.qy*longitudinal
        ex=idct(idst(gx[:,1:,:-1],axis=-2,**opts),axis=-1,**opts)
        ey=idst(idct(gy[:,:-1,1:],axis=-2,**opts),axis=-1,**opts)
        return np.stack((ex,ey),axis=1)

    def internal(self,p):
        p=p.reshape(-1,self.components,self.width,self.width)
        full=np.zeros((len(p),self.components,self.n,self.n),complex)
        full[:,:,self.slice,self.slice]=p
        out=self.k**2*self.green(full)[:,:,self.slice,self.slice]
        if self.drop:
            out=out-self.direct_long(p)
        return out.reshape(len(p),-1)

    def total(self,chi,rtol=2e-7):
        if chi.ndim==4:
            tensor=chi.reshape(2,2,-1)
            def polarization(field):
                return np.einsum('ijs,bjs->bis',tensor,field.reshape(len(field),2,-1)).reshape(field.shape)
        else:
            x=np.tile(self.dispersion*chi.ravel(),self.components)
            def polarization(field):
                return field*x
        total,error,n=solve_batch(lambda e:e-self.internal(polarization(e)),self.b,rtol=rtol)
        delta=1j*self.k*self.h**2 * self.b @ polarization(total).T
        return delta,total,error,n

    def predict(self,chi,zb,part,jac=False,rtol=2e-7):
        delta,total,err,iterations=self.total(chi,rtol=rtol)
        wave,drives=scattering(zb+delta,self.f,part,True)
        if not jac:
            return wave,total,err,iterations
        ij=np.triu_indices(len(wave))
        field=(drives.T@total).reshape(len(wave),self.components,-1)
        pairs=np.einsum('ics,ics->is',field[ij[0]],field[ij[1]])
        tangent=(2j*self.k*self.h**2*self.dispersion*pairs) @ self.modes
        return wave[ij],np.asarray(tangent),err,iterations

    def sample_field(self,total,chi,physical_output=False):
        """Total electric field on the independent inverse grid, for offline traces."""
        interior=total.reshape(16,self.components,self.width,self.width)
        if not physical_output:
            return interior
        extra=np.zeros_like(self.b_full)
        extra[:,:,self.slice,self.slice]=interior*(self.dispersion*chi)
        return self.b_full+self.k**2*self.green(extra)


def integrated_material(electric,fn,samples=8):
    xs=electric.x[electric.roi]
    out=np.zeros((len(xs),len(xs)))
    for sub_x in (np.arange(samples)+.5)/samples-.5:
        for sub_y in (np.arange(samples)+.5)/samples-.5:
            out+=fn(xs[None,:]+electric.h*sub_x,xs[:,None]+electric.h*sub_y)
    return out/samples**2


def integrated_interface_material(electric,fn,contrast,samples=16):
    """Interface volume fractions with planar-cell arithmetic/harmonic mixing."""
    xs=electric.x[electric.roi]
    shape=(len(xs),len(xs))
    count=np.zeros(shape)
    moment_x=np.zeros(shape)
    moment_y=np.zeros(shape)
    for dx in (np.arange(samples)+.5)/samples-.5:
        for dy in (np.arange(samples)+.5)/samples-.5:
            hit=fn(xs[None,:]+electric.h*dx,xs[:,None]+electric.h*dy)>0
            count+=hit
            moment_x+=dx*hit
            moment_y+=dy*hit
    fraction=count/samples**2
    scale=np.hypot(moment_x,moment_y)
    nx=np.divide(moment_x,scale,out=np.zeros_like(scale),where=scale>1e-8)
    ny=np.divide(moment_y,scale,out=np.zeros_like(scale),where=scale>1e-8)
    high=BACKGROUND+electric.dispersion*contrast
    arithmetic=(high-BACKGROUND)*fraction
    harmonic=1/(fraction/high+(1-fraction)/BACKGROUND)-BACKGROUND
    adjustment=harmonic-arithmetic
    return np.stack((arithmetic+adjustment*nx**2,adjustment*nx*ny,
                     adjustment*nx*ny,arithmetic+adjustment*ny**2)).reshape(2,2,*shape)
