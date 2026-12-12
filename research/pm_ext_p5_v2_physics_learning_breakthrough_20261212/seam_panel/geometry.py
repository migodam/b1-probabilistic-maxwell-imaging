"""Independent paired continuous specimens. Only the acquisition process imports this file."""
import numpy as np
from scipy.spatial.transform import Rotation


def patch(i,u,v,w,phi,d):
    if i==0:
        D = ((u-.013)/.139)**2 + ((v+.018)/.111)**2
        return (D<1) & (np.abs(w-.017-.026*np.sin(14*u+phi)*np.cos(11*v)) < d*(1-.18*D))
    if i==1:
        r = np.hypot(u+.009,v-.011)
        th = np.arctan2(v-.011,u+.009)
        return (r>.058) & (r<.15) & (np.abs(w+.031-.022*np.sin(2*th+phi)) < d*(.90+.08*np.cos(3*th-phi)))
    if i==2:
        return ((np.abs(u)<.135) & (np.abs(v-.027*np.sin(20*u+phi))<.065)
                & (np.abs(w-.025-2.4*u*v-.013*np.sin(15*u-phi))<d*(1-.10*np.abs(u)/.135)))
    if i==3:
        return (((u-.078)/.096)**2 + ((v+.034)/.075)**2 + ((w-.035-.023*np.sin(16*u+phi))/.038)**2)<1
    if i==4:
        v0 = .073+.019*np.cos(21*u+phi)
        w0 = -.038+.025*np.sin(13*u-phi)
        l = .037+.006*np.cos(16*u-phi)
        return (np.abs(u)<.132) & (((v-v0)/l)**2+((w-w0)/.039)**2<1)
    if i==5:
        return (((u/.128)**2+((w+.035)/.082)**2<1) &
                (np.abs(v-.060-.024*np.sin(13*u+phi)-.20*w)<.034))
    raise KeyError(i)


def radial(i,x,y,z,phi):
    if i==0:
        return (x*x-y*y)*np.cos(phi)+2*x*y*np.sin(phi)
    if i==1:
        return 4*z**3-3*z
    if i==2:
        return np.sin(np.pi*z+phi)*(x*x-y*y)
    if i==3:
        return np.sin(2.5*x+phi)*np.cos(3.3*y-phi)
    if i==4:
        return (x**3-3*x*y*y)*np.cos(phi)+(3*x*x*y-y**3)*np.sin(phi)
    if i==5:
        return np.sin(4*y+phi)*np.sin(3*z-phi)*np.cos(2*x)
    raise KeyError(i)


def volume(name,seed,side):
    i = int(name[-2:])
    assert name==f'seam{i:02d}' and seed==261213581+i and side==1.25
    g = np.random.default_rng([seed,22213])
    Q = Rotation.random(random_state=g).as_matrix()
    center = g.uniform(-.083,.083,size=3)
    phi = g.uniform(0,2*np.pi)
    r0,a = g.uniform(.296,.326),g.uniform(.10,.17)
    b0,b1 = g.uniform(1.08,1.46),g.uniform(2.15,2.69)
    beta,d,peak = g.uniform(-.32,.32),g.uniform(.019,.025),g.uniform(4.55,5.34)
    samples = (np.arange(96)+.5-48)*(side/96)
    fields = np.zeros((4,24,24,24),np.float64)
    for start in range(0,96,8):
        p = np.stack(np.meshgrid(samples[start:start+8],samples,samples,indexing='ij'),axis=-1)
        uvw = (p.reshape(-1,3)-center)@Q
        u,v,w = uvw.T
        r = np.linalg.norm(uvw,axis=1)
        x,y,z = (uvw/np.where(r>0,r,1.)[:,None]).T
        R = r0*(1+a*radial(i,x,y,z,phi)+.05*np.cos(3.2*z+phi)*np.sin(4*x-phi))
        inside = r<R
        front = w < .035*np.sin(12*u+phi)+.041*np.cos(9*v-phi)-beta*u
        substrate = np.where(front,b0,b1)+.19*np.sin(9*u-10*v+phi)*np.cos(8*w-phi)
        cf = np.where(inside,substrate,0.)
        roi = patch(i,u,v,w,phi,d)
        assert not np.any(roi & ~inside)
        main = np.where(roi,0. if i<3 else peak,cf)
        assert np.array_equal(main!=cf,roi)
        for j,arr in enumerate((main,cf,roi,main>0)):
            fields[j,start//4:start//4+2] = arr.reshape(2,4,24,4,24,4).mean(axis=(1,3,5))
    t,cf,f,material = fields
    delta = t-cf
    mask = f>0
    assert mask.any() and np.array_equal(delta!=0,mask)
    assert np.isfinite(fields).all() and fields.min()>=0 and fields.max()<=5.5
    for m in (f,material):
        assert m.min()>=0 and m.max()<=1 and np.array_equal(m*64,np.rint(m*64))
    zero = np.zeros_like(f)
    void,core = (f,zero) if i<3 else (zero,f)
    assert np.all(material+void<=1) and np.all(core<=material)
    if i<3:
        assert np.all((.89*f-1.e-14<=-delta)&(-delta<=2.88*f+1.e-14))
    else:
        assert np.all((1.67*f-1.e-14<=delta)&(delta<=4.45*f+1.e-14))
    return dict(x_fine=t,cf_x_fine=cf,delta_x=delta,roi_fraction=f,roi_mask=mask,
                material_fraction=material,core_fraction=core,void_fraction=void,
                core_mask=core>=.50,void_mask=void>=.50,feature_mask=mask)
