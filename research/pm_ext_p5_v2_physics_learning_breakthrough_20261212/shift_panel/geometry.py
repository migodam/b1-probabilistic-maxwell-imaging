"""Six continuous shift-panel specimens. Acquisition only, never an online input."""
import numpy as np
from scipy.spatial.transform import Rotation


def smooth(t):
    a = np.clip(t, 0., 1.)
    return a*a*(3.-2.*a)


def local_values(name, xyz, phi):
    u, v, w = xyz.T
    core = np.zeros(len(xyz), bool)
    void = np.zeros(len(xyz), bool)
    if name == 'shift00':
        angle = np.arctan2(v, u+.135)
        p = np.hypot(u+.135, v)-.280-.022*np.sin(2*angle+phi)
        q = w-.044*np.sin(1.4*angle)
        inside = (np.abs(angle)<1.69) & ((p/.168)**2+(q/.165)**2<1.)
        k = np.where(angle>=.46,1.,-1.)
        core = (inside & (angle>-.31) & (angle<1.18) &
                (((p-.042*k)/.084)**2+((q+.029*k)/.100)**2<1.))
        x = inside*np.where(core,5.15,1.46+.39*np.cos(3*angle+phi)+.23*np.sin(11*q))
    elif name == 'shift01':
        p = u-.033*np.sin(8*w+phi)
        q = v+.026*np.cos(6*w-phi)
        h = np.hypot(p,q)/.310
        for j in range(3):
            alpha = 3.91*w+phi+2*np.pi*j/3
            h = np.maximum(h, (p*np.cos(alpha)+q*np.sin(alpha))/.210)
        t = h**2+(w/.328)**4
        void = t<.56
        x = ((t<1.) & ~void)*(2.93+.41*np.sin(9*w+phi))
    elif name == 'shift02':
        p, q = u-.019*np.sin(9*w+phi), v-.020*np.cos(7*w-phi)
        a = .445*np.maximum(w+.182,0.)
        b = .706*np.maximum(w-.070,0.)
        r = .105-.045*smooth((w+.20)/.50)
        x = np.zeros_like(w)
        for k in (-1,1):
            for l in (-1,1):
                branch = ((w>-.365) & (w<.358) &
                          (((p-k*a)/r)**2+((q-l*b)/(.88*r))**2<1.))
                level = np.where(w>-.182,2.89+.39*k,2.36)+.31*l*(w>.070)
                x = np.maximum(x,branch*level)
        void = (w>.18) & (w<.32) & (np.abs(p)<.090) & (np.abs(q)<.10) & (x==0)
    elif name == 'shift03':
        R, theta = np.hypot(u,v), np.arctan2(v,u)
        inside = (R/(.298*(1.-.6*w)))**2+np.abs(w/.338)**3<1.
        d = R-.155-.085*w+.32*w**2-.016*np.cos(2*theta+phi)
        gap = .046+.005*np.sin(3*theta-phi)
        angle = (theta-.35*phi+np.pi)%(2*np.pi)-np.pi
        void = inside & (np.abs(d)<gap) & (np.abs(w)<.165) & (np.abs(angle)<1.84)
        x = (inside & ~void)*np.where(d<0,3.45,1.65)
    elif name == 'shift04':
        b = (v+1.40*u**2-.073)/.264
        c = (w+.7*u*v)/.220
        t = (u/.358)**2+b*b+c*c+.77*b*c
        width = .38+.16*np.cos(8*u+phi)
        index = 1.+1.18*smooth((1.-t)/width)*(.82+.18*np.cos(7*v-3*w+phi))
        x = index**2-1.
    elif name == 'shift05':
        inside = ((u/.312)**4+(v/.294)**4+.72*(w/.266)**2<1.) & (np.abs(w)<.256)
        h = u-.40*v+.33*w
        k = np.where(h>=0,1.,-1.)
        b = w+.31*v-.19*u-.081*k
        void = (inside & (np.abs(h)<.068+.13*v) &
                (np.abs(v)<.17) & (np.abs(w+.27*v)<.119))
        x = (inside & ~void)*np.where(b<-.080,1.30,np.where(b<.035,3.65,2.20))
    else:
        raise KeyError(name)
    assert not np.any((x>0)&void)
    return x,x>0,core,void


def volume(name, seed, side, phase_bins):
    """Average 64 physical subcells per fine cell and retain discrete mask occupancies."""
    g = np.random.default_rng([seed,1117])
    Q = Rotation.random(random_state=g).as_matrix()
    phi = g.uniform(0.,2*np.pi)
    c = (side/12)*((np.asarray(phase_bins,dtype=float)+.5)/6-.5)
    samples = (np.arange(96)+.5-48)*(side/96)
    arrays = np.zeros((4,24,24,24),np.float64)
    for start in range(0,96,8):
        xyz = np.meshgrid(samples[start:start+8],samples,samples,indexing='ij')
        p = np.stack(xyz,axis=-1).reshape(-1,3)
        for j,values in enumerate(local_values(name,(p-c)@Q,phi)):
            block = values.reshape(2,4,24,4,24,4).mean(axis=(1,3,5))
            arrays[j,start//4:start//4+2] = block
    x,material,core,void = arrays
    core_mask = x>3.90 if name=='shift00' else np.zeros_like(x,dtype=bool)
    void_mask = ((void>=.50)&(material==0)) if name=='shift03' else (void==1)
    feature = material>=.50
    if name=='shift00':
        feature = core_mask
    if name=='shift04':
        feature = (x>=.30)&(x<=1.80)
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=5.5
    assert core_mask.any()==(name=='shift00')
    assert void_mask.any()==(name in ('shift01','shift02','shift03','shift05'))
    assert feature.any() and not np.any((x>0)&void_mask)
    return dict(x_fine=x,material_fraction=material,core_fraction=core,void_fraction=void,
                core_mask=core_mask,void_mask=void_mask,feature_mask=feature)
