"""Offline-only continuous specimen factory; do not import in inversion."""
import numpy as np

FAMILIES = ('ellipse','angular','slit')
CASES = tuple(f'TEWB{i:02}' for i in range(1,10))


def specimens():
    rng = np.random.default_rng(280365)
    result = {}
    for case, family in zip(CASES, np.repeat(FAMILIES,3), strict=True):
        cx,cy = rng.uniform(-.034,.034,2)
        a = rng.uniform(.118,.159)
        b = a*rng.uniform(.39,.68)
        theta = rng.uniform(.26,2.79)
        contrast = rng.uniform(1.65,5.25)
        if family == 'angular':
            vertices = rng.uniform(.72,1.2,5)
        else:
            vertices = None
        gap = rng.uniform(.27,.51)
        result[case] = (family,cx,cy,a,b,theta,contrast,vertices,gap)
    return result


def material(spec, x, y):
    family,cx,cy,a,b,angle,contrast,vertices,gap = spec
    c,s = np.cos(angle),np.sin(angle)
    u,v = c*(x-cx)+s*(y-cy), -s*(x-cx)+c*(y-cy)
    if family == 'ellipse':
        hit = (u/a)**2 + (v/b)**2 <= 1
    elif family == 'angular':
        phi = np.arange(5)*2*np.pi/5
        points = np.column_stack((a*vertices*np.cos(phi), 1.16*b*vertices*np.sin(phi)))
        hit = np.ones(np.broadcast_shapes(np.shape(u),np.shape(v)), dtype=bool)
        for p,q in zip(points,np.roll(points,-1,axis=0),strict=True):
            hit &= (q[0]-p[0])*(v-p[1])-(q[1]-p[1])*(u-p[0]) >= 0
    else:
        outer = (u/a)**2 + (v/(.86*a))**2 <= 1
        inner = ((u-.12*a)/(.61*a))**2 + ((v+.06*a)/(.54*a))**2 < 1
        hit = outer & ~inner & ~((u > .25*a) & (abs(v-.055*a) < .5*gap*a))
    return contrast * hit
