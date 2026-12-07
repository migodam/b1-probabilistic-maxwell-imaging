"""Cartesian mother-cell Q2 geometry for the shared Maxwell trace.

The Maxwell state lives on the trace. The grid defines the geometry and its
gradient via genuine cell polynomials, including at nonspherical interfaces.
"""

import numpy as np

from trace_maxwell import Surface, star_modes


NODES = np.asarray(np.meshgrid(*([np.array([0.,.5,1.])]*3), indexing='ij')).reshape(3,-1).T


def angular_modes(u, count):
    x,y,z = u.T
    zero = np.zeros_like(x)
    basis = np.stack((x*x-y*y,3*z*z-1,2*x*y,2*x*z,2*y*z,
                      x**4+y**4+z**4-.6,x*(5*z*z-1),4*x*y*z),axis=1)
    grad = np.asarray(((2*x,-2*y,zero),(zero,zero,6*z),(2*y,2*x,zero),
                       (2*z,zero,2*x),(zero,2*z,2*y),(4*x**3,4*y**3,4*z**3),
                       (5*z*z-1,zero,10*x*z),(4*y*z,4*x*z,4*x*y))).transpose(2,1,0)
    return basis[:,:count],grad[:,:,:count]


def weights(p):
    return (np.stack((2*p*p-3*p+1,4*p-4*p*p,2*p*p-p),axis=-1),
            np.stack((4*p-3,4-8*p,4*p-1),axis=-1),
            np.broadcast_to([4.,-8.,4.],p.shape+(3,)))


def geometric_values(p, centre, radius, shape):
    x = p.reshape(-1,3)-centre
    r = np.linalg.norm(x,axis=1)
    u = x/np.maximum(r[:,None],1e-12)
    modes, gradient = angular_modes(u,len(shape))
    a = modes @ shape
    r2 = (radius*np.exp(a))**2
    value = r*r-r2
    slope = gradient @ shape
    dx = 2*x-2*r2[:,None]*(slope-u*np.sum(slope*u,axis=1)[:,None])/np.maximum(r[:,None],1e-12)
    dphi = np.column_stack((-dx,-2*r2/radius,-2*r2[:,None]*modes))
    return value.reshape(-1,3,3,3),dphi.reshape(-1,3,3,3,4+len(shape))


def interpolants(p, centre, radius, shape, grid_size, side):
    h = side/grid_size
    ijk = np.floor((p+side/2)/h).astype(int)
    if np.any((ijk<0)|(ijk>=grid_size)):
        raise ValueError('Star trace left its Cartesian mother grid')
    low = ijk*h-side/2
    value, tangent = geometric_values(low[:,None]+h*NODES[None],centre,radius,shape)
    w,dw,ddw = weights((p-low)/h)
    coord = w.transpose(1,0,2)
    first = dw.transpose(1,0,2)/h
    second = ddw.transpose(1,0,2)/h**2

    def collapse(coefficient, axes):
        return np.einsum('qi,qj,qk,qijk...->q...',*axes,coefficient,optimize=False)

    base = list(coord)
    f = collapse(value,base)
    df = collapse(tangent,base)
    g = np.empty((len(p),3))
    dg = np.empty((len(p),3,df.shape[1]))
    hess = np.empty((len(p),3,3))
    for a in range(3):
        axes = base.copy()
        axes[a] = first[a]
        g[:,a] = collapse(value,axes)
        dg[:,a] = collapse(tangent,axes)
        for b in range(a+1):
            axes2 = axes.copy()
            axes2[b] = second[a] if a == b else first[b]
            hess[:,a,b] = hess[:,b,a] = collapse(value,axes2)
    return f,g,hess,df,dg,ijk


def cut_surface(grid, centre, radius, shape, grid_size=24, side=.8):
    """Return cut state, radius/slope Jacobians and actual intersected cell IDs.

    Parameters are Cartesian centre, nominal radius, and log-radius modes.
    The returned derivative is that of the fixed chart between cell crossings.
    """
    dirs, tangent = grid.basis.direction,grid.basis.frame
    modes,_ = star_modes(grid.basis)
    r = radius*np.exp(modes[:,:len(shape)] @ shape)
    for _ in range(5):
        f,g,hess,df,dg,cell = interpolants(centre+r[:,None]*dirs,centre,radius,shape,grid_size,side)
        gr = np.sum(g*dirs,axis=1)
        if gr.min() <= 0:
            raise ArithmeticError('Trace is not a regular radial root')
        step = f/gr
        if max(abs(step)) < 2e-13:
            break
        r -= step
    else:
        raise ArithmeticError('Q2 cut-cell radius did not converge')
    df[:,:3] += g
    dr = -df/gr[:,None]
    dp = dirs[:,:,None]*dr[:,None,:]
    dp[:,:,:3] += np.eye(3)
    dg += hess @ dp
    s = -np.einsum('qtd,qd->qt',tangent,g)/gr[:,None]
    ds = -(tangent @ dg + s[:,:,None]*np.einsum('qd,qdp->qp',dirs,dg)[:,None,:])/gr[:,None,None]
    return Surface(r,s),dr,ds,cell
