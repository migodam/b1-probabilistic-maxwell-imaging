"""Independent 3-D references for the new loaded-port blind packets.

Non-spheres are solved by Cartesian electric and dual dipoles. The graded
reference uses scalar spherical radial propagation, not a fitted trace solve.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import lstsq

from trace_maxwell import (Surface, far_matrix, incident_trace, radial, star_modes,
                           trace_grid)


def directions(n, phase=0.):
    q = np.arange(n) + .5
    z = 1 - 2*q/n
    az = (np.pi * (3. - np.sqrt(5.))) * q + phase
    scale = np.sqrt(1-z*z)
    return np.stack((scale*np.cos(az), scale*np.sin(az), z), axis=1)


def frame(u):
    axis = np.eye(3)[np.argmin(abs(u), axis=-1)]
    a = np.cross(axis, u)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    return np.stack((a, np.cross(u, a)), axis=-2)


def geometry(g, u):
    x, y, z = u.T
    form = g["form"]
    if form == "star":
        # The angular shape is independent of the point source locations.
        amplitudes = np.asarray(g.get("modes", []))
        zero = np.zeros_like(x)
        vals = np.stack((x*x-y*y, 3*z*z-1, 2*x*y, 2*x*z, 2*y*z,
                         x**4+y**4+z**4-.6, x*(5*z*z-1), 4*x*y*z), axis=1)
        grad = np.asarray(((2*x,-2*y,zero),(zero,zero,6*z),(2*y,2*x,zero),
                           (2*z,zero,2*x),(zero,2*z,2*y),(4*x**3,4*y**3,4*z**3),
                           (5*z*z-1,zero,10*x*z),(4*y*z,4*x*z,4*x*y))).transpose(2,1,0)
        exponent = vals[:, :len(amplitudes)] @ amplitudes
        derivative = grad[:, :, :len(amplitudes)] @ amplitudes
        radius = g["r"] * np.exp(exponent)
    else:
        # Rotated rounded box, with an exponent outside the trial shape chart.
        c, s = np.cos(g['angle']), np.sin(g['angle'])
        rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        a = np.asarray(g['aspect'])
        v = u @ rotation
        m = g['power']
        S = np.sum((v/a)**m, axis=1)
        radius = g['r'] * S**(-1./m)
        derivative = -((v**(m-1)/a**m)/S[:, None]) @ rotation.T
    t = frame(u)
    t += np.einsum('qtd,qd->qt',t,derivative)[:, :, None] * u[:, None]
    return radius, t


def dipoles(point, strips, epsilon, k):
    """Exact electric/dual dipole field, with eta_0-scaled H."""
    origin, pol = strips
    index = np.sqrt(epsilon)
    wave = index*k
    difference = point[:, None] - origin[None]
    r = np.linalg.norm(difference, axis=-1)
    u = difference / r[:, :, None]
    pp = pol[None]
    lateral = np.einsum('qjd,jtd->qjt', u, pol)
    projected = u[:, :, None] * lateral[..., None]
    green = np.exp(1j*wave*r)/(4*np.pi*r)
    a = (1j*wave/r-1/r**2)[..., None, None]
    electric = green[..., None, None] * (wave**2 * (pp - projected) + a*(pp-3*projected))
    magnetic = (-1j*wave**2/k * (1j*wave-1/r)*green)[..., None, None] * np.cross(u[:, :, None], pp)
    electric = np.concatenate((electric, magnetic/index), axis=2)
    magnetic = np.concatenate((magnetic, -index*electric[:, :, :2]), axis=2)
    return electric, magnetic


def mfs_response(surfaces, epsilon, centre, k, tx, pol, rx, receive, poles=64, pattern=0):
    n = len(surfaces)
    assert n == len(epsilon) and n in (1, 2)
    bound = directions(320, .33)
    sizes = [geometry(s, bound)[0] for s in surfaces]
    vi = directions(3*poles, .086 + .41*pattern)
    vp = directions(poles, .61 + .79*pattern)
    normal = frame(vp)
    width = 4*poles
    cols = [(0, min(sizes[0])*(.63-.04*pattern))]
    if n == 2:
        cols += [(1,max(sizes[0])*(1.55+.07*pattern)),(1,min(sizes[1])*(.64-.04*pattern))]
    cols += [(n,max(sizes[-1])*(1.51+.10*pattern))]
    ep = [1.+0j, *epsilon]
    system = np.zeros((4*len(vi)*n, width*len(cols)), dtype=complex)
    rhs = np.zeros((len(system), len(tx)), dtype=complex)
    for boundary, specification in enumerate(surfaces):
        rad, tangents = geometry(specification, vi)
        point = centre[None] + rad[:, None]*vi
        rows = slice(4*len(vi)*boundary, 4*len(vi)*(boundary+1))
        for col, (region, pole_radius) in enumerate(cols):
            if region not in (boundary, boundary+1):
                continue
            fields = dipoles(point, (centre[None] + pole_radius*vp, normal), ep[region], k)
            tr = [np.einsum('qtd,qjbd->qtjb', tangents, a).reshape(2*len(vi),width) for a in fields]
            system[rows, col*width:(col+1)*width] = (1 if region == boundary else -1)*np.vstack(tr)
        if boundary == 0:
            phase = np.exp(1j*k*(point @ tx.T))
            rhs[rows] = -np.vstack([(tangents @ source.T * phase[:, None]).reshape(-1,len(tx))
                                    for source in (pol, np.cross(tx,pol))])
    scale = np.linalg.norm(system,axis=0)
    a, _, rank, singular = lstsq(system/scale[None],rhs,cond=3e-13,
                                  lapack_driver='gelsd',check_finite=False)
    residual = float(np.linalg.norm((system/scale[None]) @ a-rhs)/np.linalg.norm(rhs))
    a = a[:width] / scale[:width,None]
    origin = centre[None] + cols[0][1]*vp
    f = k*k/(4*np.pi)*np.exp(-1j*k*(rx @ origin.T))
    electric = np.einsum('rd,jtd->rjt',receive,normal)
    magnetic = np.einsum('rd,rjtd->rjt',receive,np.cross(rx[:,None,None],normal[None]))
    readout = (f[:,:,None]*np.concatenate((electric,magnetic),axis=2)).reshape(len(rx),width)
    return readout @ a, dict(least_squares_residual=residual, states=len(scale), rank=int(rank),
                             smallest_relative=float(singular[-1]/singular[0]))


def graded_response(core_radius, outer_radius, eps_core, eps_pedestal, centre, k, tx, pol, rx, receive,
                    degree=12, tol=1e-10):
    """Exact radial Maxwell equations for a smooth weak mantle and strong core."""
    grid = trace_grid(degree)
    ell = grid.basis.ell
    orders = np.arange(1, degree+1)
    n = len(ell)
    x0 = k * np.sqrt(eps_core) * core_radius
    inner, d_inner = radial(orders,np.array([x0]),False)
    j0, dj0 = inner[0], inner[0]+x0*d_inner[0]
    eps_amp = eps_pedestal-1

    def rhs(r,z):
        value = 1+eps_amp*np.cos(.5*np.pi*(r-core_radius)/(outer_radius-core_radius))**2
        l = orders*(orders+1)/(r*r)
        u,v,p,q = z.reshape(4,-1)
        return np.r_[v,(l-k*k*value)*u,value*q,(l/value-k*k)*p]

    y0 = np.r_[core_radius*j0,dj0,core_radius*j0,dj0/eps_core]
    # Normalize each radial solution to make relative error comparable by degree.
    norm = np.maximum(abs(core_radius*j0)+abs(dj0), 1.e-120)
    y = solve_ivp(rhs,(core_radius,outer_radius),y0/np.tile(norm,4),method='DOP853',
                  rtol=tol,atol=tol*.03)
    if not y.success:
        raise ArithmeticError(y.message)
    ui,vi,pi,qi = y.y[:,-1].reshape(4,-1)
    x = k*outer_radius
    j,dj = radial(orders,np.array([x]),False)
    h,dh = radial(orders,np.array([x]),True)
    uj, vj = outer_radius*j[0], j[0]+x*dj[0]
    uh, vh = outer_radius*h[0], h[0]+x*dh[0]
    te = (vi*uj-ui*vj)/(ui*vh-vi*uh)
    tm = (qi*uj-pi*vj)/(pi*vh-qi*uh)

    surf = Surface(np.full(len(grid.weight),outer_radius),np.zeros((len(grid.weight),2)))
    ea,eb,ha,hb = (-incident_trace(grid,surf,centre,tx,pol,k)).reshape(4,n,-1)
    B, C = j[0,ell-1][:,None], vj[ell-1][:,None]/x
    scale = abs(B)**2+abs(C)**2
    inc_m = (-B.conj()*eb+(1j*C.conj())*ha)/scale
    inc_n = (C.conj()*ea-(1j*B.conj())*hb)/scale
    scattering = np.vstack((te[ell-1,None]*inc_m,tm[ell-1,None]*inc_n))
    return far_matrix(degree,rx,receive,k,centre,np.ones(n)) @ scattering
