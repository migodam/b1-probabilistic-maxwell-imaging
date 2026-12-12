"""Continuous, independently specified offset-panel specimens. Acquisition only."""
import numpy as np
from scipy.spatial.transform import Rotation


def smooth(t):
    a = np.clip(t, 0., 1.)
    return a*a*(3.-2.*a)


def local_values(name, q, phi):
    u, v, w = q.T
    core = np.zeros(len(q), bool)
    void = np.zeros(len(q), bool)
    if name == 'offset00':
        b = (1.08*v)**2 + (1.16*w)**2
        host = ((u-.185)**2+b)*((u+.185)**2+b) < .327**4
        background = 1.28+.37*np.cos(4*u-5*v+phi)+.43*smooth((w+.10)/.20)
        d = np.maximum(np.linalg.norm(q-[.080,-.038,.030],axis=1)-.172,
                       np.linalg.norm(q-[.190, .022,.060],axis=1)-.164)
        core = host & (d<=0)
        x = host*(background+(5.10-background)*(1.-smooth(d/.025)))
    elif name == 'offset01':
        r = np.sqrt((u/.40)**2 + (v/(.318*(1+.22*np.tanh(5*u))))**2
                    + ((w-.043*np.sin(8*v+phi))/.265)**2)
        septum = (r<.73) & (np.abs(w+.12*u+.045*np.sin(9*v+phi))<.033)
        x = 2.85*((r>=.89)&(r<1)) + 1.65*((r>=.73)&(r<.89)) + 3.35*septum
        void = (r<.73) & ~septum
    elif name == 'offset02':
        rho = np.hypot(u,v)
        x = 1.60*((w>-.375)&(w<-.302)&(rho>.092)&(rho<.292))
        for k in range(3):
            alpha = 2*np.pi*k/3
            radial = .210+.034*np.sin(7*w+phi+alpha)
            angle = alpha+.28*np.sin(8*w+phi)+.13*np.cos(11*w+alpha)
            radius = .067+.014*np.cos(13*w+2*alpha)
            dist2 = (u-radial*np.cos(angle))**2 + (v-radial*np.sin(angle))**2
            branch = (w>-.33) & (w<.35) & (dist2<radius**2)
            x = np.maximum(x, (2.2+.8*k)*branch)
        void = (rho<.085) & (np.abs(w)<.28)
    elif name == 'offset03':
        d = w-.073*np.sin(8*u-phi)-.088*np.cos(7*v+phi)-.12*u
        envelope = ((u/.355)**2+(v/.278)**2<1) & (np.abs(d)<.142)
        h = d-.015*np.sin(11*u-phi)
        gap = .039+.008*np.cos(8*v)
        x = envelope*(2.10*(h>=gap)+3.80*(h<=-gap))
        void = envelope & (np.abs(h)<gap)
    elif name == 'offset04':
        F = np.zeros(len(q))
        for amp,center,width in (
            (2.10,(-.170,.047,-.042),(.275,.265,.244)),
            (1.65,(.140,.090,.066),(.267,.265,.285)),
            (2.60,(.025,-.148,.010),(.320,.245,.273)),
            (1.30,(-.047,.008,.160),(.279,.283,.227))):
            t = np.linalg.norm((q-center)/width,axis=1)
            F += amp*np.maximum(0.,1.-t)**4*(1.+4.*t)
        dip = (w+.18*u-.070*np.sin(11*v+phi))/.060
        x = 4.70*(1.-np.exp(-F))*(1.-.70*np.exp(-dip**2))
    elif name == 'offset05':
        r2 = (u/.330)**2+(v/.307)**2
        host = (r2<1)&(w>-.23)&(w<.27-.13*r2)
        background = (1.05+.48*np.sin(7*u+9*v+2*w+phi)+.26*np.cos(12*w)
                      + (np.cos(13*w+4*v)>.27))
        bore1 = (u+.080-.050*np.sin(9*w+phi))**2+(v-.050+.20*w)**2 < .100**2
        bore2 = (w+.065-.039*np.cos(10*v+phi))**2+(u-.110-.16*v)**2 < .080**2
        void = host & (bore1 | bore2)
        x = background*(host & ~void)
    else:
        raise KeyError(name)
    assert not np.any((x>0)&void)
    return x,x>0,core,void


def volume(name, seed, side, phase_bins):
    """Average 64 physical subcells per fine cell and retain discrete mask occupancies."""
    g = np.random.default_rng([seed,907])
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
    core_mask = x>3.90 if name=='offset00' else np.zeros_like(x,dtype=bool)
    void_mask = ((void>=.50)&(material==0)) if name=='offset03' else (void==1)
    feature = material>=.50
    if name=='offset00':
        feature = core_mask
    if name=='offset04':
        feature = (x>=.30)&(x<=1.80)
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=5.5
    assert core_mask.any()==(name=='offset00')
    assert void_mask.any()==(name in ('offset01','offset02','offset03','offset05'))
    assert feature.any() and not np.any((x>0)&void_mask)
    return dict(x_fine=x,material_fraction=material,core_fraction=core,void_fraction=void,
                core_mask=core_mask,void_mask=void_mask,feature_mask=feature)
