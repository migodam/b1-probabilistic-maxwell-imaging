"""Compute cell first/second moments independently by integrating exact vertical sections."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.integrate import quad_vec
from materials import (CAVITY, DISKS, GRIDS, OUTER_SHELL, POLYGON, SHAPES, SIDE,
                       STRIPS, errors, moments)


def polygon_section(x, vertices):
    y = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        if min(a[0], b[0]) < x < max(a[0], b[0]):
            y.append(a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))
    y.sort()
    return list(zip(y[::2], y[1::2]))


def ellipse_section(x, params):
    cx, cy, a, b, theta = params
    c, s = np.cos(theta), np.sin(theta)
    radius_x = np.hypot(a * c, b * s)
    if abs(x-cx) >= radius_x:
        return []
    corr = c * s * (a*a-b*b) / radius_x**2
    half_y = a * b / radius_x * np.sqrt(max(0., 1.-((x-cx) / radius_x)**2))
    middle = cy + corr * (x-cx)
    return [(middle-half_y, middle+half_y)]


def pieces(name):
    """Return signed moments for a disjoint piece model, allowing subtracted cavities."""
    if name == 'ellipse':
        return [('ellipse', (.12, -.10, .55, .33, .41), 3., 1)]
    if name == 'shell':
        return [('ellipse', OUTER_SHELL, 5.4, 1), ('poly', CAVITY, 5.4, -1)]
    if name == 'corner_gap':
        return [('poly', POLYGON, 4.8, 1)] + [('poly', v, 5.8, 1) for v in STRIPS]
    return [('ellipse', (cx, cy, r, r, 0), eps-1., 1) for cx, cy, r, eps in DISKS]


def sharp_moments(name, n):
    edges = np.linspace(-SIDE/2, SIDE/2, n+1)
    first = np.zeros((n,n))
    second = np.zeros_like(first)
    for kind, g, chi, sign in pieces(name):
        # Identify all changes of vertical-section formula and clipping cell.
        xp = []
        if kind == 'ellipse':
            cx, cy, a, b, theta = g
            rx = np.hypot(a*np.cos(theta), b*np.sin(theta))
            xp += [cx-rx, cx+rx]
            for y in edges:
                for x1, x2 in ellipse_section(y, (cy, cx, a, b, np.pi/2-theta)):
                    xp += [x1,x2]
        else:
            xp += list(g[:,0])
            for a,b in zip(g,np.roll(g,-1,axis=0)):
                for y in edges[(edges>min(a[1],b[1])) & (edges<max(a[1],b[1]))]:
                    xp.append(a[0] + (b[0]-a[0]) * (y-a[1])/(b[1]-a[1]))
        x_min,x_max=min(xp),max(xp)
        for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
            if lo >= x_max or hi <= x_min:
                continue

            def vertical(x):
                spans = ellipse_section(x,g) if kind=='ellipse' else polygon_section(x,g)
                length = np.zeros(n)
                for low,high in spans:
                    length += np.maximum(0.,np.minimum(edges[1:],high)-np.maximum(edges[:-1],low))
                return length

            area, _ = quad_vec(vertical, lo, hi, epsabs=2e-13, epsrel=2e-10,
                               points=[z for z in xp if lo<z<hi])
            first[:,i] += sign*chi*area
            second[:,i] += sign*chi**2*area
    return first.ravel()/(SIDE/n)**2,second.ravel()/(SIDE/n)**2


def gaussian_moments(n):
    # Tensor Gauss sample and independently rotate/reconstruct the tapered Gaussian.
    z, w = np.polynomial.legendre.leggauss(24)
    h=SIDE/n
    p=-SIDE/2+(np.arange(n)[:,None]+(1+z)/2)*h
    x=p.ravel()[None,:]+.13
    y=p.ravel()[:,None]-.12
    c,s=np.cos(-.52),np.sin(-.52)
    r2=((c*x+s*y)/.217)**2+((c*y-s*x)/.148)**2
    taper=.5+.5*np.cos(np.pi*np.clip((np.sqrt(r2)-3)/.8,0.,1.))
    f=2.25*np.exp(-r2/2)*taper
    return tuple(np.einsum('a,iajb,b->ij',w,q.reshape(n,len(w),n,len(w)),w).ravel()/4
                 for q in (f,f*f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reproduced_review') / (Path(__file__).stem + '.json'))
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    wall,cpu=perf_counter(),process_time()
    rows=[]
    for name in SHAPES:
        for n in GRIDS:
            mean,second=gaussian_moments(n) if name=='gaussian' else sharp_moments(name,n)
            ref=np.sqrt(np.sum(second-mean**2)/np.sum(second))
            shared=moments(name,n)
            recorded=errors(shared['mean'],shared)['material_rel']
            rows.append(dict(shape=name,n=n,
                             independent_pulse_material_l2=ref, shared_midpoint_l2=recorded,
                             signed_difference=float(recorded-ref),
                             relative_mean_array_difference=float(np.linalg.norm(mean-shared['mean'])/np.linalg.norm(mean))))
    path=output
    path.write_text(json.dumps(dict(rows=rows,wall_seconds=perf_counter()-wall,
                                    cpu_seconds=process_time()-cpu),indent=2)+'\n')
    print(path.read_text())


if __name__=='__main__':
    main()
