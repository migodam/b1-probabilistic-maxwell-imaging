"""Numerical cross-check of the radiation Gram and explicit expanding waveports."""
import argparse
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import j1

from audit import HERE, PhysicalGreen, VARIANTS, write_json


def radiation_form(g, count):
    angles = 2*np.pi*np.arange(count)/count
    cos, sin = np.cos(angles), np.sin(angles)
    kh = g.k*g.h
    if g.variant.endswith("_disk") or g.variant == "tm_point_offdiag":
        ka = kh/np.sqrt(np.pi)
        weight = 2*j1(ka)/ka if g.variant != "tm_point_offdiag" else 1.
        form = np.full(count, weight)
    elif g.variant == "te_square":
        nodes, weights = np.polynomial.legendre.leggauss(4)
        form = (np.cos(.5*kh*cos[:,None]*nodes) @ (weights/2)
                * (np.cos(.5*kh*sin[:,None]*nodes) @ (weights/2)))
    else:
        form = np.sinc(kh*cos/(2*np.pi))**2 * np.sinc(kh*sin/(2*np.pi))**2
        if g.variant == "tm_deconvolved":
            sx, sy = 2-2*np.cos(kh*cos), 2-2*np.cos(kh*sin)
            form *= (1+sx/12+sx**2/90)*(1+sy/12+sy**2/90)
    return cos, sin, form


def radiation_kernel(g, count):
    cos, sin, form = radiation_form(g, count)
    kh = g.k*g.h
    shifts = np.arange(1-g.n,g.n)
    x, y = np.meshgrid(shifts, shifts, indexing="xy")
    weights = (kh**2/4/count)*form
    if g.c == 2:
        t = np.column_stack((sin**2, -cos*sin, cos**2))
        weights = weights[:,None]*t
    else:
        weights = weights[:,None]
    basis = np.empty((x.size, weights.shape[1]))
    for i in range(0, x.size, 256):
        sl = slice(i,i+256)
        phase = kh*(x.ravel()[sl,None]*cos + y.ravel()[sl,None]*sin)
        basis[sl] = np.cos(phase) @ weights
    kernel = basis.reshape(x.shape + (weights.shape[1],))
    return (kernel[:,:,0] if g.c == 1 else kernel), float(form.min())


def signed_correction(g, analytic):
    zero = g.n-1
    # Compare the independently integrated diagonal against native self quadrature.
    if g.variant == "te_square":
        correction = g.kernel.imag[zero,zero,0] - analytic[zero,zero,0]
        analytic[zero,zero,[0,2]] += correction
    elif g.variant == "tm_point_offdiag":
        kh = g.k*g.h
        ka = kh/np.sqrt(np.pi)
        correction = (kh**2/4)*(2*j1(ka)/ka-1)
        analytic[zero,zero] += correction
    else:
        correction = 0.
    return float(correction)


def case(g):
    model, least_form = radiation_kernel(g, 256)
    check, _ = radiation_kernel(g, 512)
    ring_refinement = float(np.max(abs(check-model)))
    correction = signed_correction(g, model)
    difference = abs(g.imag_stencil() - model)
    if g.c == 2:
        all_lag_row_sum = max(np.sum(difference[:,:,0] + difference[:,:,1]),
                              np.sum(difference[:,:,2] + difference[:,:,1]))
    else:
        all_lag_row_sum = np.sum(difference)
    lower_h = float(correction-all_lag_row_sum)
    lower_a = 1.+lower_h
    upper_u = float(np.sqrt(1.+4*max(0.,-lower_h)/lower_a**2)) if lower_a > 0 else None
    result = dict(variant=g.variant, n=g.n, width=g.width, k=g.k,
                  angular_nodes=256, angular_refinement_max_abs=ring_refinement,
                  form_min=least_form, diagonal_correction=correction,
                  max_H_entry_defect=float(difference.max()),
                  H_operator_defect_upper_from_all_lags=float(all_lag_row_sum),
                  H_lower_bound_from_angular_model=lower_h, U_norm_upper_gamma1=upper_u)
    v = np.zeros(g.d)
    order = 16
    if g.n >= order+1:
        start = g.n*(g.n//2) + g.n//2 - order//2
        v[g.c*(start + np.arange(order+1))] = [(-1)**i*comb(order,i) for i in range(order+1)]
        v /= np.linalg.norm(v)
        gv = g.green(v)
        a, b = gv + 1j*v, gv - 1j*v
        rayleigh = float(np.vdot(v, gv).imag)
        sq_diff = float(-4*rayleigh/np.vdot(a,a).real)
        result.update(finite_difference_order=order, H_rayleigh=rayleigh,
                      U_test_gain_minus_one_stable=float(sq_diff/(np.sqrt(1+sq_diff)+1)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--n", nargs="+", default=[32,128], type=int)
    parser.add_argument("--width", nargs="+", default=[2.5,8], type=float)
    parser.add_argument("--out", type=Path, default=HERE/"sign_witness.json")
    args = parser.parse_args()
    rows = []
    for variant in args.variant:
        for n in args.n:
            for width in args.width:
                rows.append(case(PhysicalGreen(variant,n,width)))
    # Same source discretization as the exact archival DIR3 audit.
    rows.append(case(PhysicalGreen("tm_deconvolved",32,1.2,5*np.pi,receiver_order=4)))
    write_json(args.out, rows)


if __name__ == "__main__":
    main()
