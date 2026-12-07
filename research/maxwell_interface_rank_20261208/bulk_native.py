"""Ewald-symbol Taylor correction of the archived mixed point/cell Green lattice."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import root
from scipy.special import erfc

from bulk_audit import (CENTER, HERE, IDENTITY, K, LFT, PORT_SCALE, POSITIONS, RADIUS, SIDE3, SIGMA, ZB,
                        alias_axis_indices, build_green, cells, dyadic, embed_bulk, local_tensor,
                        make_measurement, mie_far, polar_modes, set_moment, state_and_tangent)


POLYNOMIAL_POINTS = ((0,0,0), (.5,0,0), (1.1,0,0), (2.1,0,0), (.25,.63,.48), (1.3,.55,.91),
                     (1,1,0), (1,1,1), (.52,1.77,.91), (.39,.77,1.19))
DIRECTIONS = (("axis", [1,0,0], [0,1,0]), ("face-in",[1,1,0],[1,-1,0]),
              ("face-out",[1,1,0],[0,0,1]), ("body",[1,1,1],[1,-1,0]))


def outer(left, right):
    return np.einsum("...i,...j->...ij", left, right)


class NativeSymbol:
    """Cubic lattice, with a short-distance replacement equal to the original stencil."""

    def __init__(self, alpha=1., real_extent=7, fourier_extent=3):
        self.alpha = alpha
        lattice = alias_axis_indices(real_extent)
        use = np.any(lattice, axis=1)
        self.real = lattice[use]
        self.rr = np.linalg.norm(self.real, axis=1)
        self.rr_projector = outer(self.real, self.real) / self.rr[:,None,None]**2
        f = alias_axis_indices(fourier_extent)
        self.freq = 2*np.pi*f[np.any(f,axis=1)]
        self.near = self.real[np.max(abs(self.real),axis=1) <= 2]
        t,w = leggauss(4)
        self.quad = np.stack(np.meshgrid(t,t,t,indexing="ij"),axis=-1).reshape(-1,3) / 2
        self.weights = np.einsum("i,j,k->ijk",w,w,w).ravel() / 8
        v,w = leggauss(16)
        v,w = (v+1)/2, w/2
        x,y,z = np.meshgrid(v,v,v,indexing="ij")
        self.self_radius = (x*np.sqrt(1+y*y+z*z)/2).ravel()
        weights = np.einsum("i,j,k->ijk",w,w,w)
        self.self_weights = 3*(weights*x*x).ravel() / (4*np.pi*self.self_radius)

    @lru_cache(maxsize=70)
    def spatial(self, t):
        """Real-space short range plus removal of the Ewald self field."""
        a = self.alpha
        r = self.rr
        c = 2*a*np.exp(t*t/(4*a*a)-a*a*r*r)/np.sqrt(np.pi)
        f_plus = np.exp(1j*t*r)*erfc(a*r+1j*t/(2*a))
        f_minus = np.exp(-1j*t*r)*erfc(a*r-1j*t/(2*a))
        f = f_plus + f_minus
        d = 1j*t*(f_plus-f_minus)-2*c
        dd = -t*t*f+4*a*a*r*c
        scalar = f/(8*np.pi*r)
        dg_r = (d/r-f/(r*r))/(8*np.pi*r)
        ddg = (dd/r-2*d/(r*r)+2*f/(r**3))/(8*np.pi)
        green = (t*t*scalar+dg_r)[:,None,None]*IDENTITY+(ddg-dg_r)[:,None,None]*self.rr_projector
        z = 1j*t/(2*a)
        c0 = 2*a*np.exp(t*t/(4*a*a))/np.sqrt(np.pi)
        fp0 = 1j*t*(erfc(z)-erfc(-z))-2*c0
        fppp0 = -t*t*fp0 + 4*a*a*c0
        f0 = (2j*t-fp0)/(8*np.pi)
        f2 = (2*(1j*t)**3-fppp0)/(48*np.pi)
        long_self = t*t*f0+2*f2
        cell_self = (2*t*t*(self.self_weights @ np.exp(1j*t*self.self_radius))-1)/3
        replace = (np.einsum("q,nqij->nij", self.weights,
                             dyadic(self.near[:,None]-self.quad[None],t))
                   - dyadic(self.near,t))
        return green, cell_self-long_self, replace

    def defect(self, t, q):
        """The zero-mode pole is subtracted analytically before analytic continuation."""
        a = self.alpha
        shift = self.freq+q
        beta = np.sum(shift*shift, axis=-1)-t*t
        term = np.exp(-beta/(4*a*a))/beta
        reciprocal = np.einsum("n,nij->ij",term,t*t*IDENTITY-outer(shift,shift))
        beta0 = q@q-t*t
        d0 = np.expm1(-beta0/(4*a*a))/beta0 if abs(beta0) > 1e-15 else -1/(4*a*a)
        short, self_add, replace = self.spatial(t)
        short_sum = np.einsum("n,nij->ij", np.cos(self.real @ q), short)
        near_change = np.einsum("n,nij->ij", np.cos(self.near @ q), replace)
        return reciprocal + d0*(t*t*IDENTITY-outer(q,q)) + short_sum + near_change + self_add*IDENTITY


def cubic_basis(q, t, order, lattice=False, corrected=False):
    if lattice:
        s = 2-2*np.cos(q)
        products = outer(np.sin(q), np.sin(q))
        if corrected:
            s = s + s*s/12
            si = np.sin(q)*(1+(2-2*np.cos(q))/6)
            products = outer(si,si)
    else:
        s = q*q
        products = outer(q,q)
    V = np.zeros(q.shape[:-1]+(3,3))+IDENTITY
    ii = np.arange(3)
    products[...,ii,ii] = 0
    P = np.einsum("...i,ij->...ij",s,IDENTITY)
    length = s.sum(axis=-1)[...,None,None]
    normfour = (s*s).sum(axis=-1)[...,None,None]
    if order == 2:
        return np.stack((t*t*V, length*V, P, products), axis=-1)
    P4 = np.einsum("...i,ij->...ij",s*s,IDENTITY)
    mult = s[...,None]+s[...,None,:]
    return np.stack((t**4*V,t*t*length*V,t*t*P,length**2*V,normfour*V,length*P,
                     P4,t*t*products,length*products,mult*products),axis=-1)


def compensation(num, samples=32):
    native = NativeSymbol()
    alternate = NativeSymbol(alpha=.81,real_extent=8)
    angles = np.arange(samples) * 2*np.pi/samples
    radii = .26*np.exp(1j*angles)
    directions = np.array(POLYNOMIAL_POINTS)
    values = np.array([[native.defect(z,z*d) for d in directions] for z in radii])
    fft = np.fft.fft(values,axis=0)/samples
    coeffs = []
    for order in (2,4):
        a = cubic_basis(directions,1.,order).reshape(-1,4 if order==2 else 10)
        b = (fft[order]/.26**order).real.ravel()
        c, _, rank, _ = np.linalg.lstsq(a,b,rcond=None)
        coeffs.append(c)
        print("coefficient", order, c.tolist(), "relative fit",np.linalg.norm(a@c-b)/np.linalg.norm(b),
              "rank",rank,flush=True)
    h = SIDE3/num
    t = K*h
    def_symbol = np.max(abs(native.defect(t,t*np.array([1.6,.9,.7]))
                             -alternate.defect(t,t*np.array([1.6,.9,.7]))))
    report = dict(coeff2=coeffs[0].tolist(), coeff4=coeffs[1].tolist(),
                  ewald_split_residual=float(def_symbol), static_defect=float(np.max(abs(native.defect(0.,np.zeros(3))))),
                  odd_order_bound=float(np.max(abs(fft[1:6:2]))), phases=[])
    for epsilon in (8.6+.26j,12+.26j):
        target = t*np.sqrt(epsilon)
        for name,u,p in DIRECTIONS:
            u = np.array(u)/np.linalg.norm(u)
            p = np.array(p)/np.linalg.norm(p)
            for degree in (0,2,4):
                def equation(z):
                    s=complex(*z)
                    q=s*u
                    bloch=(t*t*IDENTITY-outer(q,q))/(q@q-t*t)+native.defect(t,q)
                    if degree:
                        bloch += correction(q,t,coeffs,degree)
                    constraint=1/(epsilon-1)-p@bloch@p
                    return [constraint.real,constraint.imag]
                solution=root(equation,[target.real,target.imag],tol=3e-11)
                x=complex(*solution.x)
                row=dict(epsilon=[epsilon.real,epsilon.imag], direction=name, order=degree, exact=[target.real,target.imag],
                         numerical=[x.real,x.imag], phase_error_rad=float(x.real-target.real),
                         relative_complex_error=float(abs(x/target-1)), pole_residual=float(np.linalg.norm(equation(solution.x))))
                report["phases"].append(row)
                print("native phase",row,flush=True)
    return coeffs,report


def correction(q,t,coeffs,degree):
    second = cubic_basis(q,t,2,True,corrected=degree==4) @ coeffs[0]
    if degree == 2:
        return -second
    # The fourth-order part of (sin q_i)*(1+D_i/6) products has support ≤2 per axis.
    return -second - cubic_basis(q,t,4,True) @ coeffs[1]


def wave_table(num, coeffs, out):
    started=perf_counter()
    tx,pol=polar_modes(POSITIONS)
    hold=np.triu(np.ones((8,8),bool)) & (np.arange(8)[None]>=6)
    idx,points,offsets,integ=cells(num,RADIUS,CENTER)
    active=integ[:,0]>1e-12
    idx,points,offsets,integ=(a[active] for a in (idx,points,offsets,integ))
    grid,d,extent,delta=build_green(num,idx,points,"near",12)
    near=(extent<=2)
    base,source=set_moment(grid,points,offsets,integ)
    del grid.green
    t=K*grid.h
    freq=np.fft.fftfreq(7)*2*np.pi
    frequencies=np.stack(np.meshgrid(freq,freq,freq,indexing="ij"),axis=-1)
    stencil={degree: np.fft.ifftn(correction(frequencies,t,coeffs,degree),axes=(0,1,2)) for degree in (2,4)}
    fixed=dict(hold=hold,coordinates=points,fill=integ[:,0])
    rows=[]
    for epsilon in (8.6+.26j,12+.26j):
        tag=f"e{round(epsilon.real*10):03d}"
        dz=PORT_SCALE*mie_far(RADIUS,epsilon,CENTER,tx,pol,-tx,pol)
        dz=(dz+dz.T)/2
        chart=make_measurement(ZB,ZB+dz,71880,"nominal",ideal_standards=True)
        fixed[tag+"_reference"]=chart.raw_target_clean
        mapping=LFT(chart.truth["ideal_native_map"])
        for change_near in (False,True):
            for degree in (0,2,4):
                start=perf_counter()
                G=base.copy()
                if change_near:
                    G[near]+=delta[near]
                if degree:
                    i,j,values=embed_bulk(stencil[degree],d,near,integ[:,0])
                    G[i,j]+=values
                X,_=local_tensor(integ[:,0],offsets,epsilon,"tensor")
                raw,residual,_=state_and_tangent(grid,G,source,X,mapping)
                name=f"{tag}_near{int(change_near)}_native{degree}"
                fixed[name]=raw
                err=(raw-chart.raw_target_clean)/SIGMA
                row=dict(case=tag,name=name,near=change_near,degree=degree,
                         held_sigma=float(np.sqrt(np.mean(abs(err[hold])**2))),
                         fit_sigma=float(np.sqrt(np.mean(abs(err[np.triu(np.ones((8,8),bool))&~hold])**2))),
                         residual=float(residual),seconds=perf_counter()-start)
                if degree==4 and not change_near:
                    direction=.35-.17j
                    arguments=[0,0,0,0,direction.real,direction.imag]
                    _,dX=local_tensor(integ[:,0],offsets,epsilon,"tensor",np.zeros(len(integ)),arguments)
                    _,_,dW=state_and_tangent(grid,G,source,X,mapping,dX)
                    checks=[]
                    for step in (3e-4,1e-4,3e-5):
                        wave=[]
                        for sign in (-1,1):
                            pert,_=local_tensor(integ[:,0],offsets,epsilon+sign*step*direction,"tensor")
                            wave.append(state_and_tangent(grid,G,source,pert,mapping)[0])
                        relative=np.linalg.norm((wave[1]-wave[0])/(2*step)-dW)/np.linalg.norm(dW)
                        checks.append([step,float(relative)])
                    row["tangents"]=checks
                rows.append(row)
                print("native wave",row,flush=True)
                np.savez_compressed(out / f"native_waves{num}.npz",**fixed)
                (out / f"native_factors{num}.json").write_text(json.dumps(dict(n=num,rows=rows,active=len(idx),
                                                                       wall=perf_counter()-started),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n",type=int,default=24)
    parser.add_argument("--output",type=Path,default=HERE.parents[1]/".artifacts/maxwell_interface_rank_20261208/bulk_run")
    parser.add_argument("--phase-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    coeffs,report=compensation(args.n)
    (args.output / f"native_phase{args.n}.json").write_text(json.dumps(report,indent=2)+"\n")
    if not args.phase_only:
        wave_table(args.n,coeffs,args.output)
