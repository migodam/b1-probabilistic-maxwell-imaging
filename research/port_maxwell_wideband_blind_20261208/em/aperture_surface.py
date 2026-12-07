"""Independent finite-cube field integral using only face and edge quadrature."""

from itertools import product

import numpy as np


def surface_average(delta, width, green, order):
    """Source average of the electric dyadic at points outside the source cube.

    Integrate the Helmholtz Hessian over the cube. Diagonal entries are face
    integrals of a derivative; cross entries are edge integrals of the scalar.
    The averaged scalar Green function follows from the Helmholtz trace.
    """
    delta = np.asarray(delta)
    flat = delta.reshape(-1, 3)
    g = np.empty((len(flat),3,3), complex)
    nodes, weights = green.gauss01(order)
    t = width * (nodes - .5)
    w2 = width**2 * np.outer(weights, weights)
    ty, tz = np.meshgrid(t,t,indexing="ij")
    signs = list(product((-1.,1.),repeat=2))
    corner = width/2
    for start in range(0, len(flat), 40_000//order**2):
        sl = slice(start,start + 40_000//order**2)
        x = flat[sl]
        integrated = np.zeros((len(x),3,3), complex)
        for i in range(3):
            j, k = [axis for axis in range(3) if axis != i]
            square_rest = (x[:,j,None,None]+ty)**2 + (x[:,k,None,None]+tz)**2
            for s in (-1.,1.):
                normal = x[:,i,None,None]+s*corner
                radius = np.sqrt(normal**2 + square_rest)
                exponential = np.exp(1j*green.KB*radius)/(4*np.pi*radius)
                derivative = exponential * (1j*green.KB - 1/radius) * (normal/radius)
                integrated[:,i,i] += s*np.sum(derivative*w2, axis=(1,2))
        for i,j in ((0,1),(0,2),(1,2)):
            k = 3-i-j
            edge = (x[:,k,None]+t)**2
            for p,q in signs:
                radius = np.sqrt(edge+(x[:,i,None]+p*corner)**2+(x[:,j,None]+q*corner)**2)
                integrated[:,i,j] += p*q*np.sum(np.exp(1j*green.KB*radius)/(4*np.pi*radius)*weights,axis=1)*width
            integrated[:,j,i] = integrated[:,i,j]
        trace = np.trace(integrated,axis1=1,axis2=2)
        g[sl] = (1j*green.OMEGA/(green.K2*width**3))*(integrated-trace[:,None,None]*np.eye(3))
    return g.reshape(delta.shape[:-1]+(3,3))
