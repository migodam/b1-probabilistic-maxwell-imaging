"""An explicit family prior. Coordinates and radii are fractions of the field of view."""
import numpy as np,torch as t
from itertools import product
from grid import tensor

FAMILIES=('shell','box','pair')
def metadata(f):
    if f=='shell':
        # center, mean radius, shell and core levels, relative core radius, offset,
        # axis ratios, core aspect ratios.
        low=[-.23]*3+[.12,.6,.6,.18]+[-.13]*3+[.72]*4
        high=[.23]*3+[.385,12.,12.,.82]+[.13]*3+[1.3]*4
        scale=[.042]*3+[.030,1.3,1.8,.12]+[.04]*3+[.065]*4
    elif f=='box':
        # center, outer half width, material, relative inner half width,
        # yaw, aperture radius, aperture shifts.
        low=[-.23]*3+[.10,.6,.22,-.78,.018,-.11,-.11]
        high=[.23]*3+[.36,12.,.89,.78,.147,.11,.11]
        scale=[.04]*3+[.03,1.3,.10,.14,.018,.024,.024]
    elif f=='pair':
        # inner tangent midpoint, radii, material, separation, orientation.
        low=[-.25]*3+[.065,.065,.6,0.,-3.2,-1.57]
        high=[.25]*3+[.245,.245,12.,.19,3.2,1.57]
        scale=[.043]*3+[.022,.022,1.5,.034,.19,.19]
    return [tensor(x,t.float32) for x in (low,high,scale)]

def seeds():
    """One grid for all observations, never indexed by target or peak."""
    for amp in (2.,4.,6.,8.,10.,12.):
        for r in (.21,.26,.31,.36):
            for ratio in (.36,.62):
                yield 'shell',[0.,0.,0.,r,amp,min(12,amp*1.4),ratio,0.,0.,0.,1.,1.,1.,1.]
        for r in (.16,.21,.26,.31):
            for frac in (.46,.70):
                yield 'box',[0.,0.,0.,r,amp,frac,0.,.065,0.,0.]
        for r in (.11,.15,.19):
            for yaw,pitch in ((0.,0.),(np.pi/2,0.),(0.,np.pi/2-.01)):
                yield 'pair',[0.,0.,0.,r,r,amp,.045,yaw,pitch]

def lattice(n):
    a=(np.arange(n)+.5)/n-.5
    q=np.stack(np.meshgrid(a,a,a,indexing='ij'),-1).reshape(-1,3)
    # 2x2x2 subcell-centered mollification. Width measured in subcell units.
    sub=np.array(list(product([-.25,.25],repeat=3)))/n
    return tensor((q[:,None]+sub[None]).reshape(1,-1,3),t.float32)

def render(f,p,points,n):
    p=p.reshape((-1,p.shape[-1]))
    x,y,z=(points-p[:,None,:3]).unbind(-1)
    a=p[:,:,None].unbind(1)
    def occ(s):
        y=(.5-1.8*n*s).clamp(0.,1.)
        return y*y*(3-2*y)
    if f=='shell':
        def ell(x,y,z,r,b,c):
            s=(x*x+(y/b)**2+(z/c)**2).clamp_min(1e-20).sqrt()
            grad=(x*x+(y/b**2)**2+(z/c**2)**2).clamp_min(1e-20).sqrt()/s
            return occ((s-r)/grad)
        outer=ell(x,y,z,a[3],a[10],a[11])
        core=ell(x-a[7],y-a[8],z-a[9],a[3]*a[6],a[12],a[13])
        field=outer*(a[4]+core*(a[5]-a[4]))
    if f=='box':
        c,s=a[6].cos(),a[6].sin()
        u,v=c*x+s*y,-s*x+c*y
        def cube(r):
            return occ(u.abs()-r)*occ(v.abs()-r)*occ(z.abs()-r)
        hull=cube(a[3])
        cavity=cube(a[3]*a[5])
        hole=occ(((u-a[8])**2+(v-a[9])**2).sqrt()-a[7])*occ(-z)
        field=a[4]*hull*(1-cavity)*(1-hole)
    if f=='pair':
        co=a[8].cos()
        u=a[7].cos()*co
        v=a[7].sin()*co
        w=a[8].sin()
        def ball(r,d):
            return occ(((x-u*d)**2+(y-v*d)**2+(z-w*d)**2).sqrt()-r)
        b1=ball(a[3],-a[3]-.5*a[6])
        b2=ball(a[4],a[4]+.5*a[6])
        field=a[5]*(1-(1-b1)*(1-b2))
    return field.reshape(len(p),n**3,8).mean(-1)

def derivative(f,p,points,n,scale):
    # Centered finite differences are taken only in material space, never through a VIE solution.
    h=.004*scale
    hdiag=t.diag(h)
    vals=render(f,t.cat([p+hdiag,p-hdiag]),points,n)
    return (vals[:len(p)]-vals[len(p):]).mT/(2*h)

def padvec(p):
    z=np.zeros(14,dtype=np.float32)
    z[:len(p)]=p.detach().cpu().numpy()
    return z
