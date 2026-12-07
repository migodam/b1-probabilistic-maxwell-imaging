"""Cached radial factors for the shared-trace assembly and analytic Jacobian."""

from functools import lru_cache

import numpy as np
from scipy.linalg import lu_solve

from trace_maxwell import Transmission, incident_trace, radial


@lru_cache(maxsize=72)
def _scales(degree, k, reference, outgoing):
    degrees = np.arange(1, degree+1)
    value, prime = radial(degrees,np.asarray([k*reference]),outgoing)
    return 1/np.maximum(abs(value[0])+abs(prime[0]),1e-200)


class BatchedTransmission(Transmission):
    """Share per-degree radial functions between modes, state, and tangent."""

    def assemble(self, change=None):
        if change is not None:
            return super().assemble(change)
        self._cache = {}
        grid = self.grid
        basis = grid.basis
        ell = basis.ell
        degree = int(ell[-1])
        unique = np.arange(1,degree+1)
        n = len(self.surfaces)
        width = 2*self.m
        system = np.zeros((2*width*n,2*width*n),dtype=complex)
        rhs = np.zeros((2*width*n,len(self.tx)),dtype=complex)
        scale = None

        for i,surface in enumerate(self.surfaces):
            rows = slice(2*i*width,2*(i+1)*width)
            for j,(region,outgoing,reference) in enumerate(self.field_blocks):
                if region not in (i,i+1):
                    continue
                index = self.index[region]
                q = self.k*index*surface.r
                value,prime = radial(unique,q,outgoing)
                scale_l = _scales(degree,self.k,reference,outgoing)
                value = (value*scale_l)[:,ell-1]
                prime = (prime*scale_l)[:,ell-1]
                zq = value/q[:,None]
                nr = np.sqrt(ell*(ell+1))*basis.y*zq
                m = -value[:,None,:]*basis.b
                m2 = (prime+zq)[:,None,:]*basis.a + surface.slope[:,:,None]*nr[:,None,:]
                projected = grid.test @ np.concatenate((m,m2),axis=2).reshape(2*len(q),width)
                pm,pn = np.split(projected,2,axis=1)
                values = np.vstack((projected,-1j*index*np.concatenate((pn,pm),axis=1)))
                cols = slice(j*width,(j+1)*width)
                system[rows,cols] = values if region==i else -values
                if j==0:
                    scale = scale_l[ell-1]
                self._cache[i,j] = q,value,prime,nr,m,m2
            if i==0:
                rhs[rows] = incident_trace(grid,surface,self.centre,self.tx,self.tx_pol,self.k)
        return system,rhs,scale

    def jacobian(self, geometry, epsilon, centre):
        grid = self.grid
        basis = grid.basis
        n_angles = len(grid.weight)
        sources = len(self.tx)
        params = centre.shape[1]
        width = 2*self.m
        ell2 = basis.ell*(basis.ell+1)
        all_rhs = np.zeros((len(self.system),sources,params),dtype=complex)
        shape = n_angles,2,sources

        def project(values):
            return (grid.test @ values.reshape(2*n_angles,sources*params)).reshape(width,sources,params)

        def field(components,coefficients):
            return (components.reshape(-1,self.m)@coefficients).reshape(shape)

        for i,surface in enumerate(self.surfaces):
            dr,ds = geometry[i]
            de = np.zeros(shape+(params,),dtype=complex)
            dh = np.zeros_like(de)
            for j,(region,_,_) in enumerate(self.field_blocks):
                if (i,j) not in self._cache:
                    continue
                q,value,prime,nr,em,en = self._cache[i,j]
                index = self.index[region]
                coeff_m,coeff_n = np.split(self.coefficients[j*width:(j+1)*width],2)
                di = epsilon[region-1]/(2*index) if region else np.zeros(params)
                qr = q[:,None]
                second = -2*prime/qr-(1-ell2/qr**2)*value
                slope_derivative = prime/qr-value/qr**2
                dnr = np.sqrt(ell2)*basis.y*slope_derivative
                dm = -prime[:,None,:]*basis.b
                dn = ((second+slope_derivative)[:,None,:]*basis.a+
                      surface.slope[:,:,None]*dnr[:,None,:])
                dq = self.k*(index*dr+surface.r[:,None]*di)
                e = (field(dm,coeff_m)+field(dn,coeff_n))[...,None]*dq[:,None,None,:]
                h = (field(dm,coeff_n)+field(dn,coeff_m))[...,None]*dq[:,None,None,:]
                e += ds[:,:,None,:]*(nr@coeff_n)[:,None,:,None]
                h += ds[:,:,None,:]*(nr@coeff_m)[:,None,:,None]
                h = -1j*(index*h+(field(em,coeff_n)+field(en,coeff_m))[...,None]*di)
                orientation = -1 if region==i else 1
                de += orientation*e
                dh += orientation*h
            if i==0:
                dp = centre[None]+basis.direction[:,:,None]*dr[:,None,:]
                dphase = 1j*self.k*np.einsum("qdp,sd->qsp",dp,self.tx)
                phase = np.exp(1j*self.k*(self.centre[None]+surface.r[:,None]*basis.direction)@self.tx.T)
                tangent = basis.frame+surface.slope[:,:,None]*basis.direction[:,None,:]
                for block,source in ((de,self.tx_pol),(dh,np.cross(self.tx,self.tx_pol))):
                    radial_source = basis.direction@source.T
                    block -= phase[:,None,:,None]*((tangent@source.T)[...,None]*dphase[:,None,:,:]
                                                    +ds[:,:,None,:]*radial_source[:,None,:,None])
            rows = slice(2*i*width,2*(i+1)*width)
            all_rhs[rows] = np.vstack((project(de),project(dh)))
        dx = lu_solve(self.factor,all_rhs.reshape(len(self.system),sources*params),check_finite=False)
        far = (self.receiver @ dx[:width]).reshape(len(self.rx),sources,params)
        return far-1j*self.k*(self.rx@centre)[:,None,:]*self.response[:,:,None]
