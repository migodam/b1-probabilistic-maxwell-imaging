"""Decompose the native pulse/tensor constitutive defect on the two exposed spheres.

Independent internal/external fields use the matched Maxwell traces. No blind
files or observed target fields are read. The Mie function supplies the same
external port reference as the archived gate. Every returned constituent uses
the same old 24^3 adjoint and exact two-endpoint port transform.
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "research/interface_oed_20261207/oed.py").is_file())
sys.path.insert(0, str(ROOT / "research/maxwell_interface_rank_20261208"))
from bulk_audit import (CENTER, K, LFT, PORT_SCALE, POSITIONS, RADIUS, SIGMA, ZB, cells,
                        CoarseGrid, local_tensor, make_measurement, mie_far, polar_modes, set_moment)
from cut_trace import cut_surface
from trace_maxwell import Angular, Transmission, radial, trace_grid


def split_intervals(low, high, bands):
    inner = np.asarray(bands)
    t = np.unique(np.r_[low, inner[(low < inner) & (inner < high)], high])
    return zip(t[:-1], t[1:])


def sphere_splits(radius2):
    radius2 = np.atleast_1d(radius2)
    pos = np.sqrt(radius2[radius2 > 0])
    return np.r_[-pos, pos]


def cut_quadrature(cut_indices, offsets, h, order):
    """Nested Gaussian rules with separate material intervals along each z line."""
    nodes, weights = leggauss(order)
    chunks, owner, measure, side = [], [], [], []
    r2 = RADIUS**2
    for i in cut_indices:
        low, high = offsets[i] - h/2, offsets[i] + h/2
        yz = np.meshgrid([0., low[1], high[1]], [0., low[2], high[2]])
        xs = sphere_splits(r2 - yz[0].ravel()**2 - yz[1].ravel()**2)
        for xl, xr in split_intervals(low[0], high[0], xs):
            for x, wx in zip((xr+xl)/2 + (xr-xl)/2 * nodes, weights * (xr-xl)/2):
                a2 = r2 - x*x
                ys = sphere_splits(a2 - np.array([0., low[2]**2, high[2]**2]))
                for yl, yr in split_intervals(low[1], high[1], ys):
                    for y, wy in zip((yr+yl)/2 + (yr-yl)/2 * nodes, weights * (yr-yl)/2):
                        b2 = a2 - y*y
                        for zl, zr in split_intervals(low[2], high[2], sphere_splits(b2)):
                            z = (zl+zr)/2 + (zr-zl)/2 * nodes
                            chunks.append(np.column_stack((np.full(order, x), np.full(order, y), z)))
                            measure.append(wx * wy * weights * (zr-zl)/(2*h**3))
                            owner.append(np.full(order, i, dtype=int))
                            side.append(np.full(order, ((zr+zl)/2)**2 < b2, dtype=bool))
    return np.vstack(chunks), np.concatenate(owner), np.concatenate(measure), np.concatenate(side)


def regular_harmonics(direction, degree):
    """Field-readout-only normalized associated-Legendre recurrence."""
    xyz = np.asarray(direction)
    sint = np.hypot(xyz[:,0], xyz[:,1])
    z = xyz[:,2]
    az = np.divide(xyz[:,0]+1j*xyz[:,1], sint, out=np.ones_like(z, dtype=complex), where=sint>0)
    polar = np.column_stack((z*az.real, z*az.imag, -sint))
    azim = np.column_stack((-az.imag, az.real, np.zeros_like(z)))
    values = {(0,0):np.full(len(z), 1/np.sqrt(4*np.pi), dtype=complex)}
    for m in range(degree+1):
        if m:
            values[m,m] = -np.sqrt((2*m+1)/(2*m))*sint*az*values[m-1,m-1]
        if m < degree:
            values[m+1,m] = np.sqrt(2*m+3)*z*values[m,m]
        for l in range(m+2, degree+1):
            a = np.sqrt((4*l*l-1)/(l*l-m*m))
            b = np.sqrt(((2*l+1)*((l-1)**2-m*m))/((2*l-3)*(l*l-m*m)))
            values[l,m] = a*z*values[l-1,m] - b*values[l-2,m]
        if m:
            for l in range(m,degree+1):
                values[l,-m] = (-1)**m*values[l,m].conj()
    indices = [(l,m) for l in range(1,degree+1) for m in range(-l,l+1)]
    ell, mode = np.asarray(indices).T
    y = np.column_stack([values[l,m] for l,m in indices])
    theta = .5*np.column_stack([
        np.sqrt((l-m)*(l+m+1))*az.conj()*values.get((l,m+1),0)
        -np.sqrt((l+m)*(l-m+1))*az*values.get((l,m-1),0) for l,m in indices])
    phi = np.divide(1j*mode*y, sint[:,None], out=np.zeros_like(y), where=sint[:,None]>1e-14)
    pole = sint<=1e-14
    phi[pole] = 1j*(mode*(abs(mode)==1))*theta[pole]*z[pole,None]
    a = np.stack((theta,phi),axis=1)/np.sqrt(ell*(ell+1))
    b = np.stack((-a[:,1],a[:,0]),axis=1)
    return Angular(direction, np.stack((polar,azim),axis=1), ell, y, a, b)


def eval_waves(model, delta, inside):
    """Reconstruct Cartesian E for all eight sources from the solved M/N coefficients."""
    radius = np.linalg.norm(delta, axis=1)
    direction = delta / radius[:, None]
    degree = int(model.grid.basis.ell[-1])
    ang = regular_harmonics(direction, degree)
    region, outgoing, pref = model.field_blocks[1 if inside else 0]
    ref, dref = radial(ang.ell, np.array([K*pref]), outgoing)
    scale = 1 / (abs(ref[0]) + abs(dref[0]))
    m = len(ang.ell)
    offset = 2*m if inside else 0
    cm = scale[:, None] * model.coefficients[offset:offset+m]
    cn = scale[:, None] * model.coefficients[offset+m:offset+2*m]
    z = K * model.index[region] * radius if inside else K*radius
    orders = np.arange(1, degree+1)
    val, dval = radial(orders, z, outgoing)
    val, dval = val[:, ang.ell-1], dval[:, ang.ell-1]
    nr = np.sqrt(ang.ell * (ang.ell+1)) * val/z[:, None] * ang.y
    out = direction[:, :, None] * (nr @ cn)[:, None, :]
    circ = dval + val/z[:, None]
    for a in range(2):
        t = -(val * ang.b[:, a]) @ cm + (circ * ang.a[:, a]) @ cn
        out += ang.frame[:, a, :, None] * t[:, None, :]
    if not inside:
        p = delta + model.centre
        out += np.exp(1j*K*(p@model.tx.T))[:, None, :] * model.tx_pol.T
    return out


def field_checks(model, ref):
    """Independent pointwise E/D jumps and volume-polarization far readout."""
    grid = trace_grid(8, rule=21)
    dirs = grid.basis.direction
    angles = len(dirs)
    eps = model.epsilon[0]
    points = RADIUS * dirs
    inside = eval_waves(model, points, True)
    outside = eval_waves(model, points, False)
    diff = outside-inside
    normal = np.einsum("pi,pis->ps", dirs, diff)
    tang = diff-dirs[:,:,None] * normal[:,None,:]
    dnormal = np.einsum("pi,pis->ps", dirs, outside-eps*inside)
    n, w = leggauss(9)
    z = np.zeros_like(ref)
    for rr, rw in zip(RADIUS*(n+1)/2, RADIUS*w/2):
        offset = rr*dirs
        field = eval_waves(model, offset, True)
        phase = np.exp(1j*K*((model.centre+offset)@model.tx.T))
        inc = phase[:,None,:]*model.tx_pol.T
        z += (rr**2*rw)*np.einsum("p,pjr,pjs->rs", grid.weight, inc, field)
    z *= PORT_SCALE*K*K*(eps-1)/(4*np.pi)
    return dict(trace_degree=int(model.grid.basis.ell[-1]), test_directions=angles,
                jump_Et_over_Eout=float(np.linalg.norm(tang)/np.linalg.norm(outside)),
                jump_Dn_over_Eout=float(np.linalg.norm(dnormal)/np.linalg.norm(outside)),
                volume_far_vs_mie=float(np.linalg.norm(z-ref) / np.linalg.norm(ref)))


def average_fields(model, quadrature, fill):
    points, owners, weights, inside = quadrature
    result = []
    fraction_errors = []
    for flag in (True, False):
        use = np.flatnonzero(inside == flag)
        f = np.bincount(owners[use], weights[use], minlength=len(fill))
        numerator = np.zeros((len(fill), 3, len(model.tx)), dtype=complex)
        for i in range(0, len(use), 1024):
            ind = use[i:i+1024]
            value = eval_waves(model, points[ind], flag)
            ids = owners[ind]
            start = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1])]
            numerator[ids[start]] += np.add.reduceat(weights[ind, None, None]*value, start, axis=0)
        expected = fill if flag else 1-fill
        cut = (fill > 1.e-12) & (fill < 1-1.e-10)
        if np.any((f[cut] == 0) & (expected[cut] > 1e-11)):
            raise ArithmeticError("A resolved subcell interval was never sampled.")
        result.append(np.divide(expected[:,None,None]*numerator, f[:,None,None],
                                out=np.zeros_like(numerator), where=f[:,None,None] > 0))
        fraction_errors.append(float(np.max(abs(f[cut]-expected[cut]))))
    return *result, fraction_errors


def solve_native(grid, green, source, tensor):
    rhs = np.einsum("cij,cjs->cis", tensor, source)
    n = len(tensor)
    system = -np.einsum("cai,cdib->cadb", tensor, green).reshape(3*n, 3*n)
    system.flat[::3*n+1] += 1
    current = solve(system, rhs.reshape(3*n,-1), check_finite=False).reshape(rhs.shape)
    field = source + np.einsum("cdij,djs->cis", green, current)
    coarse_z = ZB + grid.scale * np.einsum("cir,cis->rs", source, current)
    return field, coarse_z


def port_secant(coarse_z, reference_z, chart, delta_z):
    a, _, c, d = chart.blocks
    ib = np.linalg.inv(ZB)
    def half(z0, z1):
        i0, i1 = np.linalg.inv(z0), np.linalg.inv(z1)
        y0, y1 = i0-ib, i1-ib
        left = a-chart.apply(y1)@c
        return -left @ i1 @ delta_z @ i0 @ np.linalg.inv(c@y0+d)
    return .5*(half(coarse_z, reference_z) + half(reference_z, coarse_z))


def run(degree, orders):
    started = perf_counter()
    n = 24
    idx, points, offsets, integrals = cells(n, RADIUS, CENTER)
    act = integrals[:, 0] > 1e-12
    idx, points, offsets, integrals = (x[act] for x in (idx, points, offsets, integrals))
    fill = integrals[:, 0]
    cut = np.flatnonzero(fill < 1-1e-10)
    old = CoarseGrid(n, idx, points)
    g, source = set_moment(old, points, offsets, integrals)
    tx, pol = polar_modes(POSITIONS)
    grid = trace_grid(degree)
    s = cut_surface(grid, CENTER, RADIUS, np.empty(0), n)[0]
    hold = np.triu(np.ones((8, 8), bool)) & (np.arange(8)[None] >= 6)
    results, storage = [], {}
    models, independent = {}, {}
    for ep in (8.6+.26j, 12+.26j):
        physical = Transmission([s], [ep], grid, K, CENTER, tx, pol, -tx, pol)
        ref = PORT_SCALE * mie_far(RADIUS, ep, CENTER, tx, pol, -tx, pol)
        reference_z = ZB + .5*(ref+ref.T)
        native = make_measurement(ZB, reference_z, 71880, "nominal", ideal_standards=True)
        chart = LFT(native.truth["ideal_native_map"])
        X = local_tensor(fill, offsets, ep, "tensor")[0]
        field, coarse_z = solve_native(old, g, source, X)
        total = native.raw_target_clean - chart.apply(np.linalg.inv(coarse_z)-np.linalg.inv(ZB))
        total2 = port_secant(coarse_z, reference_z, chart, reference_z-coarse_z)
        models[ep] = physical, reference_z, chart, X, field, coarse_z, total
        independent[f"{ep.real:g}"] = field_checks(physical, .5*(ref+ref.T))
        defect = np.linalg.norm(total-total2)/np.linalg.norm(total)
        print("native", ep, len(cut), len(fill), np.linalg.norm(total[hold])/np.sqrt(15)/SIGMA, defect, flush=True)
        if defect > 1e-11:
            raise ArithmeticError("The exact finite port transformation did not close.")
    (HERE / "astra_field_verification.json").write_text(json.dumps(independent, indent=2)+"\n")
    for order in orders:
        quadrature = cut_quadrature(cut, offsets, old.h, order)
        print("cut quadrature", order, len(quadrature[0]), flush=True)
        for ep, (model, reference_z, chart, X, field, coarse_z, total) in models.items():
            ein, eout, errors = average_fields(model, quadrature, fill)
            jmean = (ep-1)*ein
            defect = jmean - np.einsum("cij,cjs->cis", X, ein+eout)
            dz = old.scale * np.einsum("cir,cis->rs", field, defect)
            wave = port_secant(coarse_z, reference_z, chart, (dz+dz.T)/2)
            part, target = wave[hold], total[hold]
            share = np.vdot(target, part).real / np.vdot(target, target).real
            result = dict(n=n, eps_real=ep.real, trace_degree=degree, quadrature=order,
                          npoints=len(quadrature[0]), max_cut_volume_fraction_error=errors,
                          total_rms_sigma=float(np.linalg.norm(target) / np.sqrt(15) / SIGMA),
                          local_tensor_defect_rms_sigma=float(np.linalg.norm(part) / np.sqrt(15) / SIGMA),
                          signed_tensor_defect_percent=float(100*share),
                          remaining_percent=float(100*(1-share)),elapsed_seconds=perf_counter()-started)
            print(result, flush=True)
            tag = f"{ep.real:g}_q{order}"
            storage[tag+"_total"] = total
            storage[tag+"_tensor_defect"] = wave
            results.append(result)
            (HERE / "astra_trace_defect.json").write_text(json.dumps(results, indent=2)+"\n")
            np.savez_compressed(HERE / "astra_trace_defect.npz", **storage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree", type=int, default=7)
    p.add_argument("--order", nargs="+", type=int, default=[2,4,6])
    args = p.parse_args()
    run(args.degree, args.order)
