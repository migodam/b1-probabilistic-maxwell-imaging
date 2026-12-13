"""Different Maxwell transmission solver, only for independent accuracy tests.
Mie T-matrix for a sphere and overdetermined interior/exterior field matching
for a general radial graph. Neither uses the PMCHWT layer matrices.
"""
from scipy.special import spherical_jn, spherical_yn
from common import *
from pmchwt import harmonic,sphere

def basis(points,center,k,L,outgoing):
    d=points-center
    r=la.norm(d,axis=1)
    u=d/r[:,None]
    ell,Y,X,T=harmonic(u,L)
    x=k*r[:,None]
    nn=np.arange(1,L+1)[None,:]
    z=spherical_jn(nn,x).astype(complex)
    dz=spherical_jn(nn,x,True).astype(complex)
    if outgoing:
        z-=1j*spherical_yn(nn,x)
        dz-=1j*spherical_yn(nn,x,True)
    E=X*z[:,ell-1,None]
    N=T*(dz+z/x)[:,ell-1,None]-np.sqrt(ell*(ell+1))[None,:,None]*Y[:,:,None]*(z/x)[:,ell-1,None]*u[:,None,:]
    return E.transpose(0,2,1),N.transpose(0,2,1)


def metal_test(m,center,L):
    """Direct Galerkin testing of the exterior multipoles on every RWG.
    Degree-5 triangle rule. No electric/magnetic current reciprocity shortcut.
    """
    b,w=[[1/3]*3],[.225]
    for a,weight in [(.470142064105115,.132394152788506),(.101286507323456,.125939180544827)]:
        for j in range(3):
            b.append(np.roll([a,a,1-2*a],j))
            w.append(weight)
    x=m.vertices[m.faces]
    loc=np.array(b)@x
    y=loc.reshape(-1,3)
    modes=L*(L+2)
    V=np.zeros((len(m.edges),2*modes),complex)
    for k in range(0,len(x),42):
        sel=slice(k,k+42)
        nodes=loc[sel]
        M,N=basis(nodes.reshape(-1,3),center,K,L,True)
        for j0,bf in enumerate((M,N)):
            a=bf.reshape(len(nodes),len(w),3,-1)
            v=V[:,j0*modes:(j0+1)*modes]
            for j in range(3):
                side=np.einsum('tvk,tvki->ti',(nodes-x[sel,j,None,:])*(np.array(w)[None,:,None]/2),a)
                i=m.dof[sel,j]
                ok=i!=0
                np.add.at(v,np.abs(i[ok])-1,np.sign(i[ok,None])*side[ok])
    return V


def mie_sphere(metal,p,eps,L=8,quad=16):
    assert p[0]==-1
    u,w=sphere(quad)
    ell,_,X,_=harmonic(u,L)
    Xw=(X*w[:,None,None]).transpose(1,0,2).reshape(len(ell),-1)
    e,h=metal.fields(p[2:5]+p[1]*u)
    E=Xw@e.reshape(-1,metal.count)
    H=Xw@h.reshape(-1,metal.count)
    m=np.sqrt(eps+0j)
    x=K*p[1]
    def ric(arg,ext=False):
        b=spherical_jn(ell,arg)
        d=spherical_jn(ell,arg,True)
        if ext:
            b=b-1j*spherical_yn(ell,arg)
            d=d-1j*spherical_yn(ell,arg,True)
        return arg*b,b+arg*d
    p0,d0=ric(x)
    h0,dh=ric(x,True)
    pm,dm=ric(m*x)
    a=(m*pm*d0-p0*dm)/(m*pm*dh-h0*dm)
    b=(pm*d0-m*p0*dm)/(pm*dh-m*h0*dm)
    C=np.vstack(((-b*x/p0)[:,None]*E,(1j*a*x/p0)[:,None]*H))
    V=metal_test(metal.mesh,p[2:5],L)
    loaded=metal.z-V@C
    J=la.solve(loaded,metal.b)
    return la.inv(metal.b.T@J)


def matched(metal,p,eps,L=10,quad=15):
    u,w=sphere(quad)
    g,dg=shape(u,p)
    n=g[:,None]*u-(dg-(u*dg).sum(1)[:,None]*u)
    wt=np.sqrt(w*g*la.norm(n,axis=1))
    n/=la.norm(n,axis=1)[:,None]
    e1=np.cross(n,np.eye(3)[np.argmin(abs(n),axis=1)])
    e1/=la.norm(e1,axis=1)[:,None]
    frame=np.stack((e1,np.cross(n,e1)),1)*wt[:,None,None]
    xyz=p[2:5]+p[1]*g[:,None]*u
    def project(f):
        return (frame@f).reshape(2*len(u),-1)
    def col(s,external):
        m,n=basis(xyz,p[2:5],K*s,L,external)
        m0,n0=project(m),project(n)
        return np.block([[m0,n0],[1j*s*n0,1j*s*m0]])
    out=col(1.,True)
    inside=col(np.sqrt(eps),False)
    F=np.empty((4*len(u),metal.count),complex)
    split=2*len(u)
    for j in range(0,len(u),96):
        part=xyz[j:j+96]
        e,h=metal.fields(part)
        F[2*j:2*(j+len(part))]=(frame[j:j+96]@e).reshape(-1,metal.count)
        F[split+2*j:split+2*(j+len(part))]=(frame[j:j+96]@h).reshape(-1,metal.count)
        del e,h
    V=metal_test(metal.mesh,p[2:5],L)
    W=np.hstack((out+F@metal.T(V),-inside))
    norm=la.norm(W,axis=0)
    rhs=-F@metal.J
    c,_,rank,_=la.lstsq(W/norm,rhs,lapack_driver='gelsy',cond=1e-12)
    c/=norm[:,None]
    z=metal.z0-(metal.J.T@V)@c[:V.shape[1]]
    return z,dict(eq=REL(W@c,rhs),rank=rank,cols=W.shape[1],**validate(z))
