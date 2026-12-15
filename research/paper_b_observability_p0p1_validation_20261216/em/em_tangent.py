"""Material derivative and complete 12x4 strip-motion derivative at fixed port currents."""
from em_fem import *

def scatter_vertex(X,ix):
    return np.where((ix>=0)[:,:,None],X[ix],0.)

def cells(a,f,E,F=None):
    """-jk/eta integral of E_a dot E_b on each cell of the fixed 8^3 array."""
    ids=a.ix[a.first:]
    U=scatter_vertex(E,ids)
    V=U if F is None else scatter_vertex(F,ids)
    work=U.transpose(0,2,1)@(a.localM[a.first:]@V)
    y=np.zeros((512,12,12),complex)
    np.add.at(y,a.cell,work)
    y*=(-2j*np.pi*f/3000/ETA)
    if a.half:y.reshape(64,8,12,12)[:,:4]=y.reshape(64,8,12,12)[:,7:3:-1]
    return y

def strip_motion(a,r):
    m=a.m;x=a.nodal
    d=x-m['ctr'][r]
    v=m['v'][r];w=m['w'][r]
    s=d@v;t=d@w
    perp=d-np.clip(s,-.15,.15)[:,None]*v-np.clip(t,-.012,.012)[:,None]*w
    # Compact, smooth taper. Strip itself moves exactly rigidly.
    fall=np.maximum(1.-np.sum(perp**2,axis=1)/.041**2,0.)**2
    for data in [m['wall'],m['tet'][a.first:],m['foil']]:fall[data]=0.
    fall[m['foil'][r]]=1.
    move=np.empty((len(x),4,3))
    move[:,:3,:]=m['move'][r]
    move[:,3,:]=(s[:,None]*w-t[:,None]*v)*np.pi/180.
    if a.half:move[:,2:]=0.
    return move*fall[:,None,None]

def motion(a,f,E):
    """Exact infinitesimal geometry response of this mesh with its chosen smooth extension."""
    k=2*np.pi*f/3000
    out=np.zeros((48,12,12),complex)
    for r in range(12):
        vel=strip_motion(a,r)
        take=np.where(np.any(vel[a.tet,:,0]!=0,axis=(1,2))|np.any(vel[a.tet,:,1]!=0,axis=(1,2)))[0]
        assert np.all(take<a.first)
        grad=a.grad[take]
        # A_ik = partial displacement_i / partial x_k.
        c=np.einsum('tpnc,tpk->ntck',vel[a.tet[take]],grad,optimize=True)
        L=c+c.swapaxes(-1,-2)-np.trace(c,axis1=2,axis2=3)[:,:,None,None]*np.eye(3)
        X=scatter_vertex(E,a.ix[take])
        B=a.curl[take].swapaxes(1,2)@X
        F=whitney(grad).swapaxes(2,3)@X[:,None,:,:]
        if hasattr(a,'ig'):
            from em_enrich import bubbles
            U=scatter_vertex(E,a.ig[take])
            F+=bubbles(grad).swapaxes(2,3)@U[:,None,:,:]
        eps=np.concatenate([F,F.sum(axis=1,keepdims=True)],axis=1)
        vol=a.vol[take]
        for u in range(2 if a.half else 4):
            w=L[u]*vol[:,None,None]
            dK=B.reshape(-1,12).T@(w@B).reshape(-1,12)
            dM=eps.reshape(-1,12).T@(w[:,None]@eps).reshape(-1,12)/20.
            out[4*r+u]=-(dK/(1j*k*ETA)-1j*k*dM/ETA)
    return out*(2 if a.half else 1)
