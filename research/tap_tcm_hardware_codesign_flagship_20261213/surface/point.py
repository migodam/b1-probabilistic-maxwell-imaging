"""Reciprocal Hertzian source inside the SAME metal walls as the finite strips."""
from common import *

class Point:
    def __init__(self,name='S1',level='main'):
        t=Cost()
        g=geo(name)
        nw,ns,wd=design.levels[level]
        dipole,feed,_=design.structure(g,nw=nw,ns=ns,width=wd,kind='single')
        # Isolated strip self and radiation resistance. Rotating a strip only
        # rotates its Hertzian orientation, not its fitted scalar length.
        m=engine.RS*rwg.mass(dipole)
        z=rwg.impedance(dipole,K)+m
        j=la.solve(z,feed[:,0])
        zs=1/(feed[:,0]@j)
        j*=zs
        rad=np.vdot(j,(z-m)@j).real
        self.length=length=np.sqrt(6*np.pi*rad/(ETA*K**2))
        c,d,_=design.stations(g)
        self.c,self.m=c,d*length
        mesh,_,_=design.structure(g,nw=nw,ns=ns,width=wd)
        self.mesh=rwg.Mesh(mesh.vertices,mesh.faces[:nw*nw*12])
        zw=rwg.impedance(self.mesh,K)+engine.RS*rwg.mass(self.mesh)
        self.wall=len(zw)
        self.count=self.wall+12
        wz=-np.einsum('ict,ic->ti',rwg.field(self.mesh,K,c),self.m)
        dd=-np.einsum('ic,ijcd,jd->ij',self.m,engine.dyad(c[:,None]-c[None]),self.m)/Q
        np.fill_diagonal(dd,zs)
        self.factor=la.lu_factor(zw)
        self.J=np.vstack((-la.lu_solve(self.factor,wz),np.eye(12)))
        self.z0=dd+wz.T@self.J[:self.wall]
        self.info=dict(wall=self.wall,length=length,rad_ohm=rad,ohmic_ohm=zs.real-rad,**validate(self.z0),**t.read())
    def T(self,rhs):
        # Open-circuit reaction. Hertzian currents fixed at ideal port currents.
        y=np.zeros_like(rhs)
        y[:self.wall]=la.lu_solve(self.factor,rhs[:self.wall],check_finite=False)
        return y
    def fields(self,points):
        xyz=np.ascontiguousarray(points,float)
        e=np.zeros((len(xyz),3,self.wall),complex)
        h=np.zeros_like(e)
        lib().nearfields(*rwg._base(self.mesh,K,ETA),len(xyz),xyz.ctypes.data,e.ctypes.data,h.ctypes.data)
        d=xyz[:,None]-self.c[None]
        r=la.norm(d,axis=-1)
        Ed=np.einsum('ijcd,jd->icj',engine.dyad(d),self.m)/Q
        grad=np.exp(-1j*K*r)*(-1-1j*K*r)/(4*np.pi*r**3)
        Hd=ETA*(grad[...,None]*np.cross(d,self.m[None])).transpose(0,2,1)
        return np.concatenate((e,Ed),axis=2),np.concatenate((h,Hd),axis=2)

def transformer(zp,zf):
    """Real SPD A with A.T@Re(zp)@A=Re(zf); congruence preserves reciprocity & passivity."""
    def power(z,exp):
        e,u=la.eigh(.5*(z+z.T))
        assert min(e)>0
        return (u*(e**exp))@u.T
    r,s=power(zp.real,.5),power(zp.real,-.5)
    a=s@power(r@zf.real@r,.5)@s
    assert REL(a.T@zp.real@a,zf.real)<1e-9
    return a
