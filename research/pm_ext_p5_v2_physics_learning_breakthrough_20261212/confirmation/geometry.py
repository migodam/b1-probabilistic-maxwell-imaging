"""Six confirmation-only continuous 3-D materials. Never imported by a solver."""
import numpy as np
from scipy.spatial.transform import Rotation


def radial(u, v, w, axes, phase, power):
    q = np.stack((u, v, w), axis=-1) / np.asarray(axes)
    r = np.linalg.norm(q, axis=1)
    nx, ny, nz = (q / np.maximum(r[:, None], 1.e-15)).T
    lobe = np.real((nx + 1j*ny)**power * np.exp(1j*phase))
    return r, nx, ny, nz, 1 + .125*lobe


def local_values(name, q, phi):
    u, v, w = q.T
    core = np.zeros(len(q), bool)
    void = np.zeros(len(q), bool)
    if name == 'conf00':
        r, nx, ny, nz, R = radial(u, v, w, (.37, .33, .30), phi, 3)
        inside = r < R + .07*nx*nz + .05*ny
        a = (u-.087 + .025*np.sin(13*(v+.036)+phi)) / .134
        b = (v+.036) / .125
        d = (w-.042 - .018*np.sin(15*(u-.087)-phi)) / .111
        k = np.sqrt(a*a + b*b + d*d)
        core = inside & (k < 1)
        x = inside * np.where(core, 4.90, np.where(k < 1.27, 2.15, 1.35))
    elif name == 'conf01':
        r, nx, ny, nz, R = radial(u, v, w, (.385, .322, .290), phi, 4)
        R = R + .11*nz*(nx-ny) + .038*nz
        t = .19 + .035*nx + .05*ny*nz
        void = r < R-t
        x = 3.60*((r < R) & ~void)
    elif name == 'conf02':
        rho, theta = np.hypot(u,v), np.arctan2(v,u)
        solid = np.zeros(len(q), bool)
        for h in (-1, 0, 1):
            t = theta + 2*np.pi*h
            center = .252 + .033*np.sin(2*t+phi)
            z = .054*t + .026*np.cos(3*t-phi)
            radius = .066 + .017*np.sin(3*t-phi)
            solid |= (np.abs(t) <= 1.66*np.pi) & ((rho-center)**2+(w-z)**2 < radius**2)
        x = 3.70*solid
        void = (rho < .126) & (np.abs(w) < .23)
    elif name == 'conf03':
        rho, theta = np.hypot(u,v), np.arctan2(v,u)
        a = rho-.288-.035*np.cos(3*theta+phi)
        b = w-.085*np.sin(2*theta-phi)
        c, s = np.cos(theta/2), np.sin(theta/2)
        ring = ((a*c+b*s)/.116)**2 + ((b*c-a*s)/.065)**2 < 1
        void = ring & (np.abs(theta-.37) < .29)
        x = (ring & ~void)*np.where(np.cos(theta) < -.25, 4.05, 2.80)
    elif name == 'conf04':
        r2 = ((u/.350)**2 + ((v-.100*np.sin(7*u+phi))/.254)**2
              + ((w-.082*np.sin(6*u+5*v-phi))/.252)**2)
        x = (3.25+.95*np.sin(4*u-5*v+6*w+phi))*np.maximum(0., 1-r2)**1.5
    elif name == 'conf05':
        a, b, d = 14*u+phi, 14*v, 14*w-phi
        G = np.sin(a)*np.cos(b) + np.sin(b)*np.cos(d) + np.sin(d)*np.cos(a)
        envelope = (u/.364)**2 + (v/.340)**2 + (w/.316)**2 < 1
        sheet = envelope & (np.abs(G) <= .55)
        void = envelope & ~sheet
        x = sheet*np.where(u+v+w > 0, 3.75, 2.65)
    else:
        raise KeyError(name)
    assert not np.any((x > 0) & void)
    return (x, x > 0, core, void)


def volume(name, seed, side):
    """4^3 midpoint average per fine cell for contrast, material, core and gap indicators."""
    g = np.random.default_rng([seed, 361])
    Q = Rotation.random(random_state=g).as_matrix()
    c = g.uniform(-.050, .050, 3)
    phi = g.uniform(0, 2*np.pi)
    samples = (np.arange(96)+.5-48)*(side/96)
    arrays = np.zeros((4,24,24,24), np.float64)
    for start in range(0, 96, 8):
        xyz = np.meshgrid(samples[start:start+8], samples, samples, indexing='ij')
        p = np.stack(xyz, axis=-1).reshape(-1,3)
        vals = local_values(name, (p-c)@Q, phi)
        for j, values in enumerate(vals):
            row = values.reshape(2,4,24,4,24,4).mean(axis=(1,3,5))
            arrays[j, start//4:start//4+2] = row
    x, material, core, void = arrays
    core_mask = (x > 3.90) if name=='conf00' else np.zeros_like(x, dtype=bool)
    void_mask = ((void >= .50) & (material == 0)) if name=='conf03' else (void == 1)
    feature = material >= .50
    if name=='conf00':
        feature = core_mask
    if name=='conf04':
        feature = (x >= .30) & (x <= 1.80)
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=5.5
    assert core_mask.any() == (name=='conf00')
    assert void_mask.any() == (name in ('conf01','conf02','conf03','conf05'))
    assert feature.any() and not np.any((x>0) & void_mask)
    return dict(x_fine=x, material_fraction=material, core_fraction=core, void_fraction=void,
                core_mask=core_mask, void_mask=void_mask, feature_mask=feature)
