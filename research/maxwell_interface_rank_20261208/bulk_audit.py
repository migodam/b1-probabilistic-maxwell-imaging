"""Matched pulse-cell Green and finite-band dispersion audit for the two exposed spheres."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
from scipy.optimize import root

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "interface_oed_20261207"))

from sphere_forward import (CENTER, IDENTITY, K, LFT, PORT_SCALE, POSITIONS, RADIUS, SIDE3, SIGMA, ZB,
                            CoarseGrid, cells, dyadic, local_tensor, make_measurement, mie_far, polar_modes)


def stable_quadrature(dim, order):
    """Integrate the unit box, including its potentially singular corner."""
    t, w = leggauss(order)
    t, w = (1 + t) / 2, w / 2
    x = np.stack(np.meshgrid(*([t] * dim), indexing="ij"), axis=-1).reshape(-1, dim)
    weights = np.prod(np.stack(np.meshgrid(*([w] * dim), indexing="ij"), axis=-1), axis=-1).ravel()
    r = x[:, 0]
    points = []
    for i in range(dim):
        order = list(range(1, dim))
        order.insert(i, 0)
        q = x[:, order].copy() * r[:, None]
        q[:, i] = r
        points.append(q)
    return (x, weights), (np.concatenate(points), np.tile(weights * r**(dim-1), dim))


class PulseGreen:
    """Apply integration by parts twice, so only the scalar 1/r singularity is integrated."""

    def __init__(self, t, order, fast_order=4):
        self.t = t
        self.high = {d: stable_quadrature(d, order) for d in (2, 3)}
        self.low = {d: stable_quadrature(d, fast_order) for d in (2, 3)}
        self.cache = {}

    def integrate(self, offset, fixed=None, diff=()):
        """Integrate triangular weights or their first derivatives in each open orthant."""
        if fixed is None:
            axes = (0, 1, 2)
        else:
            axes = tuple(i for i in (0, 1, 2) if i != fixed[0])
        near = np.max(abs(offset)) <= 2
        regular, singular = (self.high if near else self.low)[len(axes)]
        integral = 0j
        for s in product((-1, 1), repeat=len(axes)):
            sign = np.array(s)
            singular_corner = -offset[list(axes)]
            singular_here = np.all((singular_corner == 0) | (singular_corner == sign))
            if fixed is not None:
                singular_here &= (offset[fixed[0]] + fixed[1] == 0)
            if singular_here:
                z, w = singular
                # Use Duffy from the singular corner, so the 1/r factor is bounded
                # after the radial Jacobian has been multiplied in.
                q = np.where(singular_corner == 0, z, 1 - z)
            else:
                q, w = regular
            u = np.zeros((len(q), 3))
            if fixed is not None:
                u[:, fixed[0]] = fixed[1]
            u[:, axes] = q * sign
            rr = np.linalg.norm(u + offset, axis=1)
            vals = w * np.exp(1j * self.t * rr) / (4 * np.pi * rr)
            signs = dict(zip(axes, sign))
            for d in axes:
                vals *= -signs[d] if d in diff else (1 - abs(u[:, d]))
            integral += np.sum(vals)
        return integral

    def block(self, offset):
        reindex = np.argsort(abs(offset))
        inverse = np.argsort(reindex)
        d = abs(offset[reindex])
        key = tuple(int(x) for x in d)
        if key not in self.cache:
            mass = self.integrate(d) * self.t**2
            result = np.eye(3, dtype=complex) * mass
            for i in range(3):
                result[i, i] += sum(c * self.integrate(d, fixed=(i, a))
                                     for a, c in ((-1, 1), (0, -2), (1, 1)))
            for i, j in combinations(range(3), 2):
                if d[i] != 0 and d[j] != 0:
                    result[i, j] = self.integrate(d, diff=(i, j))
                    result[j, i] = result[i, j]
            self.cache[key] = result
        result = self.cache[key][np.ix_(inverse, inverse)]
        signs = np.where(offset < 0, -1., 1.)
        return result * np.outer(signs, signs)


def defect_coefficients(q, t, transverse_inverse=None, lattice=False):
    """Alias terms D2,D4. q is dimensionless and t=kh."""
    q = np.asarray(q)
    qi2 = q**2
    q2 = qi2.sum(axis=-1)
    if transverse_inverse is None:
        outer = np.einsum("...i,...j->...ij", q, q)
        g0 = (t*t * IDENTITY - outer) / (q2[..., None, None] - t*t)
    else:
        g0 = transverse_inverse * IDENTITY
    d2i = qi2
    d4i = qi2**2
    q_cross = np.einsum("...i,...j->...ij", q, q)
    if lattice:
        centered2 = 2 - 2 * np.cos(q)
        d2i = centered2
        d4i = centered2**2
        q_cross = np.einsum("...i,...j->...ij", np.sin(q), np.sin(q))
        ii = np.arange(3)
        q_cross[..., ii, ii] = centered2
        qi2 = centered2
    q2_for_d2 = d2i.sum(axis=-1)
    q2_for_d4 = qi2.sum(axis=-1)
    factor4 = d4i.sum(axis=-1) / 360
    for i, j in combinations(range(3), 2):
        factor4 += qi2[..., i] * qi2[..., j] / 144
    d2 = -q2_for_d2[..., None, None] * g0 / 12
    d2 = d2 - np.einsum("...i,ij->...ij", d2i, IDENTITY) / 12
    d4 = factor4[..., None, None] * g0 + np.zeros_like(d2)
    for i in range(3):
        E = np.outer(IDENTITY[i], IDENTITY[i])
        rank2 = (np.einsum("j,...k->...jk", IDENTITY[i], q_cross[..., i, :])
                 + np.einsum("...j,k->...jk", q_cross[..., i, :], IDENTITY[i]))
        bracket = ((q2_for_d4 - t*t - 11*qi2[..., i])[..., None, None] * E
                   + 4 * rank2 + t*t * IDENTITY - q_cross)
        d4 += ((qi2[..., i] * q2_for_d4)[..., None, None] * E / 144
               + qi2[..., i, None, None] * bracket / 720)
    for i, j in combinations(range(3), 2):
        E = np.outer(IDENTITY[i], IDENTITY[i]) + np.outer(IDENTITY[j], IDENTITY[j])
        d4 -= (qi2[..., i] * qi2[..., j])[..., None, None] * E / 288
    if lattice:
        # q_i² = (2-2 cos q_i)+(2-2 cos q_i)^2/12 + O(q_i^6).
        # Include this correction at fourth rather than second order.
        d4 -= (d4i.sum(axis=-1)[..., None, None] * g0
               + np.einsum("...i,ij->...ij", d4i, IDENTITY)) / 144
    return d2, d4


def dispersion_stencil(t, epsilon, degree, derivative=0):
    freq = np.fft.fftfreq(7) * 2*np.pi
    q = np.stack(np.meshgrid(freq, freq, freq, indexing="ij"), axis=-1)
    if derivative == 0:
        second, fourth = defect_coefficients(q, t, 1/(epsilon - 1), True)
    else:
        second, fourth = [d * (-derivative/(epsilon - 1)**2)
                          for d in np.subtract(defect_coefficients(q, t, 1., True),
                                               defect_coefficients(q, t, 0., True))]
    value = -second if degree == 2 else -second - fourth
    return np.fft.ifftn(value, axes=(0, 1, 2))


def alias_axis_indices(m):
    u = np.arange(-m, m + 1)
    return np.stack(np.meshgrid(u, u, u, indexing="ij"), axis=-1).reshape(-1, 3)


class PulseSymbol:
    """Numerical check of the analytic Bloch expansion; analytic axis-tail subtraction."""

    def __init__(self, m=25):
        self.alias = alias_axis_indices(m)
        self.nonzero = self.alias != 0
        self.axis_only = self.nonzero.sum(axis=1) == 1
        self.tok = self.nonzero[self.axis_only].argmax(axis=1)

    def action(self, q, t, p):
        x = q + 2 * np.pi * self.alias
        w = np.prod(np.sinc(x / (2*np.pi))**2, axis=-1)
        # Reciprocity uses q^T, no conjugation; polarization is real here.
        d = (t*t - (x @ p)**2) / (np.sum(x*x, axis=1) - t*t)
        d[self.axis_only] += p[self.tok]**2
        wz = np.sinc(q / (2*np.pi))**2
        tail = sum((1-wz[j]) * np.prod(np.delete(wz, j)) * p[j]**2 for j in range(3))
        return w @ d - tail


def homogeneous(num):
    directions = (
        ("axis", [1, 0, 0], [0, 1, 0]),
        ("face-in", [1, 1, 0], [1, -1, 0]),
        ("face-out", [1, 1, 0], [0, 0, 1]),
        ("body", [1, 1, 1], [1, -1, 0]),
    )
    symbol = PulseSymbol()
    h = SIDE3 / num
    t = K * h
    result = []
    for epsilon in (8.6 + .26j, 12 + .26j):
        target = t * np.sqrt(epsilon)
        for name, u, p in directions:
            u = np.array(u) / np.linalg.norm(u)
            p = np.array(p) / np.linalg.norm(p)
            for order in (0, 2, 4):
                def equation(z):
                    radial = complex(*z)
                    q = radial * u
                    s = symbol.action(q, t, p)
                    if order:
                        a, b = defect_coefficients(q, t, 1/(epsilon-1), True)
                        s -= p @ (a if order == 2 else a + b) @ p
                    rho = 1 / (epsilon - 1) - s
                    return np.array([rho.real, rho.imag])
                zero = root(equation, [target.real, target.imag], tol=5e-11)
                radial = complex(*zero.x)
                defect = np.linalg.norm(equation(zero.x))
                result.append(dict(epsilon=[epsilon.real, epsilon.imag], direction=name, order=order,
                                   exact=[target.real, target.imag], numerical=[radial.real, radial.imag],
                                   phase_error_rad=float(radial.real - target.real),
                                   relative_complex_error=float(abs(radial/target-1)),
                                   pole_residual=float(defect)))
    for row in result:
        print("phase", row, flush=True)
    return result


def build_green(n, indices, points, integrated, order):
    grid = CoarseGrid(n, indices, points)
    h = grid.h
    d = indices[:, None, :] - indices[None, :, :]
    extent = np.max(abs(d), axis=-1)
    pulse = PulseGreen(K * h, order)
    if integrated == "near":
        keep = extent <= 2
    else:
        keep = np.ones_like(extent, dtype=bool)
    st = perf_counter()
    change = np.zeros_like(grid.green)
    x = d[keep]
    keys, index = np.unique(x, axis=0, return_inverse=True)
    new = np.stack([pulse.block(key) for key in keys])
    change[keep] = new[index] - grid.green[keep]
    print(f"{integrated} exact cube-pulse assembly n={n}: {perf_counter()-st:.2f}s ({len(keys)} offsets)", flush=True)
    return grid, d, extent, change


def set_moment(grid, points, offsets, integ):
    fill = integ[:, 0]
    cent = np.divide(integ[:, 1:4], fill[:, None], out=np.zeros_like(offsets), where=fill[:, None] > 1e-12)
    source = grid.source * np.exp(1j*K*(cent @ grid.tx.T))[:, None, :]
    row, col = np.nonzero(grid.well_separated)
    changed = np.max(abs(cent), axis=1) > 0
    use = changed[row] | changed[col]
    row, col = row[use], col[use]
    sep = points[row] - points[col]
    shift = cent[row] - cent[col]
    base = grid.green.copy()
    base[row, col] += grid.h**3 * (dyadic(sep+shift, K) - dyadic(sep, K))
    return base, source


def embed_bulk(stencil, displacements, which, fill):
    r, c = np.nonzero(which)
    n = stencil.shape[0]
    ind = displacements[r, c] % n
    weights = fill**4
    value = stencil[ind[:, 0], ind[:, 1], ind[:, 2]]
    return r, c, value * (weights[r] * weights[c])[:, None, None]


def state_and_tangent(grid, G, source, material, chart, dmaterial=None, dgreen=None):
    X = material
    n = len(X)
    rhs = np.einsum("cij,cjs->cis", X, source)
    system = -np.einsum("cai,cdib->cadb", X, G).reshape(3*n, 3*n)
    system.flat[::3*n+1] += 1
    current = solve(system, rhs.reshape(3*n, -1), check_finite=False).reshape(rhs.shape)
    field = source + np.einsum("cdij,djs->cis", G, current)
    defect = np.linalg.norm(current - np.einsum("cij,cjs->cis", X, field)) / np.linalg.norm(rhs)
    dz = grid.scale * np.einsum("cir,cis->rs", source, current)
    inverse = np.linalg.inv(ZB + dz)
    bare = inverse - np.linalg.inv(ZB)
    if dmaterial is None:
        return chart.apply(bare), defect, None
    zdot = np.einsum("cir,cij,cjs->rs", field, dmaterial, field)
    if dgreen is not None:
        r, c, vals = dgreen
        zdot += np.einsum("pir,pij,pjs->rs", current[r], vals, current[c], optimize=True)
    return chart.apply(bare), defect, chart.jvp(bare, -grid.scale*inverse @ zdot @ inverse)


def factorize(num, order, output):
    start = perf_counter()
    tx, pol = polar_modes(POSITIONS)
    keep = np.triu(np.ones((8, 8), bool)) & (np.arange(8)[None] >= 6)
    train = np.triu(np.ones((8, 8), bool)) & ~keep
    idx, points, offsets, integ = cells(num, RADIUS, CENTER)
    active = integ[:, 0] > 1e-12
    idx, points, offsets, integ = (a[active] for a in (idx, points, offsets, integ))
    grid, d, extent, delta = build_green(num, idx, points, "all", order)
    near = (extent <= 2)
    base, source = set_moment(grid, points, offsets, integ)
    del grid.green
    fixed = dict(hold=keep, train=train, coordinates=points, fill=integ[:, 0])
    rows, tangents = [], []
    for ep in (8.6+.26j, 12+.26j):
        tag = f"e{round(ep.real*10):03d}"
        dz = PORT_SCALE * mie_far(RADIUS, ep, CENTER, tx, pol, -tx, pol)
        dz = (dz + dz.T) / 2
        chart = make_measurement(ZB, ZB + dz, 71880, "nominal", ideal_standards=True)
        raw_ref = chart.raw_target_clean
        fixed[tag+"_reference"] = raw_ref
        mapping = LFT(chart.truth["ideal_native_map"])
        # Q is the parent-cell double integration, split between near and far.
        # D is the Taylor dispersion correction; its formal pole statement
        # applies with both quadratures enabled, in an infinite homogeneous region.
        for quadrature_near, quadrature_far, degree in product((False, True), (False, True), (0, 2, 4)):
            started = perf_counter()
            G = base.copy()
            if quadrature_near:
                G[near] += delta[near]
            if quadrature_far:
                G[~near] += delta[~near]
            if degree:
                block = dispersion_stencil(K*grid.h, ep, degree)
                i, j, vals = embed_bulk(block, d, near, integ[:, 0])
                G[i, j] += vals
            material, _ = local_tensor(integ[:, 0], offsets, ep, "tensor")
            w, defect, _ = state_and_tangent(grid, G, source, material, mapping)
            name = f"{tag}_near{int(quadrature_near)}_far{int(quadrature_far)}_disp{degree}"
            fixed[name] = w
            residual = (w - raw_ref) / SIGMA
            entry = dict(case=tag, epsilon=[ep.real, ep.imag], name=name,
                         near_pulse=quadrature_near, far_pulse=quadrature_far, dispersion_degree=degree,
                         held_sigma=float(np.sqrt(np.mean(abs(residual[keep])**2))),
                         fit_sigma=float(np.sqrt(np.mean(abs(residual[train])**2))),
                         residual=float(defect), seconds=perf_counter()-started)
            rows.append(entry)
            print("wave", entry, flush=True)
            if quadrature_near and quadrature_far and degree == 4:
                direction = .35 - .17j
                db = dispersion_stencil(K * grid.h, ep, degree, direction)
                dg = embed_bulk(db, d, near, integ[:, 0])
                derivative_args = [0, 0, 0, 0, direction.real, direction.imag]
                material, dm = local_tensor(integ[:,0], offsets, ep, "tensor", np.zeros(len(integ)), derivative_args)
                _, _, analytical = state_and_tangent(grid, G, source, material, mapping, dm, dg)
                steps = [3.e-4, 1.e-4, 3.e-5]
                for step in steps:
                    waves = []
                    for sign in (-1, 1):
                        p = ep + sign * step * direction
                        x, _ = local_tensor(integ[:,0], offsets, p, "tensor")
                        a, b, coeff = embed_bulk(dispersion_stencil(K*grid.h, p, degree), d, near, integ[:,0])
                        trial = G.copy()
                        trial[a,b] += coeff - vals
                        waves.append(state_and_tangent(grid, trial, source, x, mapping)[0])
                    numerical = (waves[1] - waves[0]) / (2*step)
                    tangents.append(dict(epsilon=entry["epsilon"], step=step, direction=[.35, -.17],
                                         relative_error=float(np.linalg.norm(numerical-analytical)/np.linalg.norm(analytical))))
                    print("tangent", tangents[-1], flush=True)
            output.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(output / f"waves{num}.npz", **fixed)
            (output / f"factor{num}.json").write_text(json.dumps(dict(rows=rows, tangents=tangents,
                                                                     active=len(points), wall=perf_counter()-start),
                                                               indent=2) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--mode", choices=("phase", "factor", "all"), default="all")
    parser.add_argument("--output", type=Path, default=HERE.parents[1]/".artifacts/maxwell_interface_rank_20261208/bulk_run")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.mode != "factor":
        rows = homogeneous(args.n)
        (args.output / f"phase{args.n}.json").write_text(json.dumps(rows, indent=2) + "\n")
    if args.mode != "phase":
        factorize(args.n, args.order, args.output)
