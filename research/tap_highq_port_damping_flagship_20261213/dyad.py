"""Rectangular PEC Maxwell resolvent. L2-normalized cubic pulses, exp(-i omega t).

Use operators(...) to share the geometry among many frequencies and losses.
The real-space part integrates the Hessian as a distribution, including all
longitudinal fields and self/face terms. No transverse mode model is fitted.
"""
import numpy as np
from scipy.special import erf, erfc, roots_legendre


def _integrals(z, h, g, u, second):
    """Box average of Gaussian derivatives 0 & 2 (or 1), with L2 scaling.

    z,h,g have shape (pairs,1); u=sqrt(t) has shape (nodes,).
    The four-corner difference is F(z+a)+F(z-a)-F(z+b)-F(z-b).
    """
    a=(h+g)*.5
    b=(h-g)*.5
    scale=1/np.sqrt(h*g)
    if second:
        # Separate the |x|/2 primitive exactly. Its mixed difference is the
        # intersection length; the remaining exponentially small terms are stable.
        m0=np.maximum(0.,a-np.maximum(abs(z),abs(b))) + np.zeros(u.size)
        m2=np.zeros_like(m0)
    else:
        m1=np.zeros((len(z),len(u)))
    for x,sig in ((z+a,1.),(z-a,1.),(z+b,-1.),(z-b,-1.)):
        r=x/(2*u)
        if second:
            e=np.exp(-r*r)/np.sqrt(np.pi)
            m0+=sig*(u*e-.5*abs(x)*erfc(abs(r)))
            m2+=sig*e/(2*u)
        else:
            m1+=.5*sig*erf(r)
    if second:return m0*scale,m2*scale
    return m1*scale,None


def _heat(x,y,L,u,a,even,m,cut):
    # 1D parity images: a direct Gaussian and a mirror at -y.
    z=x[:,0:1]; w=y[:,0:1]
    h=x[:,1:2]; g=y[:,1:2]
    d0=np.zeros((len(z),len(u)))
    d2=np.zeros_like(d0) if m==2 else None
    bound=2*a*np.sqrt(cut)
    # |x-y|<=L and |x+y|<=2L for all coordinates inside the boxes.
    radius=int(np.ceil(bound/(2*L)))+1
    for shift in range(-radius,radius+1):
        for sign in (1,-1):
            delta=z-sign*w+shift*(2*L)
            use=(abs(delta)-(h+g)*.5<bound).ravel()
            if not use.any():continue
            amp=1 if even else sign
            v,j=_integrals(delta[use],h[use],g[use],u,m!=1)
            d0[use]+=amp*v
            if m==2:d2[use]+=amp*j
    return d0,d2


def _waves(x,L,p,even):
    """Normalized integrals of 1D cosine or sine eigenfunctions."""
    a=x[:,0:1]; h=x[:,1:2]
    vals=(np.cos if even else np.sin)(a*p)
    vals*=np.sinc(h*p/(2*np.pi))*np.sqrt(2*h/L)
    if even:vals[:,0]/=np.sqrt(2.)
    return vals


def _one_axis(X,Y,L,p,u,a,cut,d,i,j,same):
    """Only tabulate distinct (center,width) axis pairs."""
    x,ix=np.unique(X[:,[d,3]],axis=0,return_inverse=True)
    y,iy=np.unique(Y[:,[d,3]],axis=0,return_inverse=True)
    ix=ix.ravel();iy=iy.ravel()
    m=int(d==i)+int(d==j)
    if same and m!=1:
        assert np.array_equal(x,y)
        r,s=np.triu_indices(len(x))
        ids=np.empty((len(x),len(x)),np.int32)
        ids[r,s]=ids[s,r]=np.arange(len(r))
        pair=ids[ix[:,None],iy]
    else:
        r,s=np.indices((len(x),len(y))).reshape(2,-1)
        pair=(ix[:,None]*len(y)+iy).astype(np.int32)
    heat,second=_heat(x[r],y[s],L,u,a,d==j,m,cut)
    normx=_waves(x,L,p,d==i)
    normy=_waves(y,L,p,d==j)
    modes=normx[r]*normy[s]
    if len(r)<65536:pair=pair.astype(np.uint16)
    return (pair,heat,second,modes,normx[ix],normy[iy])


def _tensor3(grid,matrices):
    # Contract from the least expansive to the most expansive index.
    order=sorted(range(3),key=lambda d:len(matrices[d])/grid.shape[d])
    z=grid.transpose(order)
    for d in order:
        t=z.shape
        z=(z.reshape(t[0],-1).T@matrices[d].T).reshape((*t[1:],-1))
    return z.transpose(np.argsort(order))


def _rank3(weight,matrices):
    order=sorted(range(3),key=lambda d:len(matrices[d]))
    X,Y,Z=[matrices[d] for d in order]
    xy=(X[:,None,:]*Y).reshape(-1,X.shape[1])
    rhs=np.ascontiguousarray((Z*weight).T)
    ret=(xy@rhs.view(np.float64)).view(np.complex128).reshape(len(X),len(Y),len(Z))
    return ret.transpose(np.argsort(order))


class _Block:
    """Dense tensor grid for voxel pairs, direct factors for irregular pairs."""
    def __init__(self,xyz,L,p,a,cut,A,B,level):
        ix,i=A;iy,j=B
        self.ix,self.iy,self.i,self.j=ix,iy,i,j
        self.same=np.array_equal(ix,iy)
        x=xyz[ix];y=xyz[iy]
        self.u,self.weights=_nodes(np.vstack((x,y)),L,a,level)
        u=self.u
        self.data=[_one_axis(x,y,L[d],p[d],u,a,cut,d,i,j,
                           x.shape==y.shape and np.array_equal(x,y)) for d in range(3)]
        count=np.prod([len(b[1]) for b in self.data],dtype=np.int64)
        self.dense=count<=min(18_000_000,max(8*len(ix)*len(iy),64))
        self.diag=(i==j)
        self.pair=[z[0] for z in self.data]
        self.mods=[z[3] for z in self.data]
        self.short=[z[1] for z in self.data]
        if self.diag:
            self.lap=self.short.copy()
            self.lap[i]=self.data[i][2]

    def _irregular(self,spectral,coeff,k2,inv):
        X=[z[4] for z in self.data];Y=[z[5] for z in self.data]
        def base(m):
            a,b,c=m
            return (a[:, :,None,None]*b[:,None,:,None]*c[:,None,None,:]).reshape(len(a),-1)
        if len(X[0])<len(Y[0]):z=(base(X)*spectral.ravel())@base(Y).T
        else:z=base(X)@(base(Y)*spectral.ravel()).T
        # Tile the gathered pair/node products, even for a non-Cartesian
        # cut-out of the fine mesh. Preserve the entry order and integrals.
        def gather(m,sl):
            v=m[0][self.pair[0][sl]]
            for d in (1,2):v*=m[d][self.pair[d][sl]]
            return (v.reshape(-1,len(coeff))@coeff.view(float).reshape(-1,2)).view(complex).reshape(v.shape[:2])
        chunk=max(1,2**21//(len(coeff)*len(self.iy)))
        for j in range(0,len(self.ix),chunk):
            sl=slice(j,j+chunk)
            if self.diag:
                z[sl]+=k2*gather(self.short,sl)
                z[sl]+=inv*gather(self.lap,sl)
            else:z[sl]+=inv*gather(self.short,sl)
        return z

    def eval(self,k2,inv,den,p,K):
        coeff=np.exp(K*self.u*self.u)*self.weights
        i=self.i;j=self.j
        spectral=((k2 if self.diag else 0)-p[i]*p[j]*inv)*den
        if not self.dense:return self._irregular(spectral,coeff,k2,inv)
        z=_tensor3(spectral,self.mods)
        if self.diag:
            z+=k2*_rank3(coeff,self.short)
            z+=inv*_rank3(coeff,self.lap)
        else:z+=inv*_rank3(coeff,self.short)
        return z[tuple(self.pair)]


def _params(centers,widths,axes,lengths,k,epsb,level):
    centers=np.asarray(centers,float)
    n=len(centers)
    widths=np.broadcast_to(np.asarray(widths,float),(n,))
    axes=np.broadcast_to(np.asarray(axes),(n,))
    L=np.broadcast_to(np.asarray(lengths,float),(3,))
    if n<1 or centers.shape!=(n,3) or np.any(widths<=0) or not np.isfinite(widths).all():
        raise ValueError('Positive cube widths and centers of shape (M,3) required')
    if np.any(L<=0) or not np.isfinite(L).all() or not np.isfinite(centers).all():
        raise ValueError('Invalid coordinates or side lengths')
    if (np.abs(centers-L/2)+widths[:,None]/2 > L/2 + 1.e-12*L).any():
        raise ValueError('Pulse crosses a PEC plane')
    if not np.isin(axes,[0,1,2]).all():raise ValueError('Axes must be 0, 1, or 2')
    k,epsb=np.broadcast_arrays(np.atleast_1d(np.asarray(k,float)),np.atleast_1d(np.asarray(epsb,complex)))
    if k.ndim!=1 or k.size==0 or np.any(k<=0) or not np.isfinite(k).all():
        raise ValueError('Expected one or several positive real wavenumbers')
    if np.any(epsb==0) or not np.isfinite(epsb).all():raise ValueError('Invalid background')
    if level not in (0,1,2):raise ValueError('Level must be 0, 1, or 2')
    scale=np.min(L)
    return np.column_stack((centers,widths))/scale,axes,L/scale,k*scale,epsb


def _nodes(xyz,L,a,level):
    # t=u**2 cancels the integrable face singularity of the heat Hessian.
    # Resolve the shortest distinct edge separation. Edges coincident to
    # roundoff contribute their common-face limit, not a separate fast scale.
    gap=xyz[:,3].min()
    for d,l in enumerate(L):
        faces=np.r_[0.,l,xyz[:,d]-.5*xyz[:,3],xyz[:,d]+.5*xyz[:,3]]
        dist=np.diff(np.sort(faces))
        gap=min(gap,np.min(dist[dist>5.e-14],initial=gap))
    x,w=roots_legendre((13,16,19)[level])
    ratio=(2.7,2.5,2.25)[level]
    lo=min(a,gap*(.085,.077,.069)[level])
    edges=np.r_[0.,lo*ratio**np.arange(int(np.ceil(np.log(a/lo)/np.log(ratio)))),a]
    du=np.diff(edges)[:,None]
    u=(edges[:-1,None]+.5*du*(x+1)).ravel()
    weights=(du*w).ravel()*u
    return u,weights


def operators(centers,widths,axes,lengths,k,epsb,level=0):
    """Yield one complex128 matrix per pair (k,epsb), in input order.

    lengths and widths use the reciprocal units of the vacuum wavenumber k.
    Coordinates start at (0,0,0). The manufactured ports use the same pulse
    normalization as the scatterer. All coordinate rows are returned in order.
    Accuracy levels 1,2 use different Ewald splits and denser quadrature.
    """
    xyz,axes,L,k,epsb=_params(centers,widths,axes,lengths,k,epsb,level)
    K=k*k*epsb
    a=min((.19,.152,.215)[level],(1.93,1.64,2.08)[level]/np.sqrt(max(1.,K.real.max())))
    cut=(34.,41.,48.)[level]
    p=[np.arange(int(np.ceil(np.sqrt(cut)*l/(a*np.pi)))+1)*np.pi/l for l in L]
    q=np.ix_(*p)
    qsq=sum(v*v for v in q)
    width,counts=np.unique(xyz[:,3],return_counts=True)
    common=xyz[:,3]==width[np.argmax(counts)]
    groups=[]
    for partial in (common,~common):
        for i in range(3):
            subset=np.flatnonzero(partial&(axes==i))
            if len(subset):groups.append((subset,i))
    blocks=[_Block(xyz,L,p,a,cut,A,B,level) for t,A in enumerate(groups) for B in groups[t:]]
    for kval,bg,kk in zip(k,epsb,K):
        den=qsq-kk
        # An admissible electric index has at least two nonzero integers.
        # Modes with just one nonzero index have zero basis functions.
        if kk.imag==0:
            exists=sum((v!=0).astype(np.int8) for v in q)>=2
            den[~exists]=1.
            if np.any(abs(den)<1.e-14*abs(kk)):
                raise ValueError('At or numerically too close to an exact pole')
        den=np.exp(-den*a*a)/den
        out=np.empty((len(xyz),len(xyz)),complex)
        for b in blocks:
            v=b.eval(kval*kval,1/bg,den,q,kk)
            out[np.ix_(b.ix,b.iy)]=v
            if not b.same:out[np.ix_(b.iy,b.ix)]=v.T
        yield out


def operator(centers,widths,axes,lengths,k,epsb,level=0):
    """Single-frequency counterpart of operators(...)."""
    if np.ndim(k) or np.ndim(epsb):raise ValueError('Use operators for multiple frequencies')
    return next(operators(centers,widths,axes,lengths,k,epsb,level))

