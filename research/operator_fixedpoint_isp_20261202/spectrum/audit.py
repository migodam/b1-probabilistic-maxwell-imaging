"""Gate-0 audit using repository Toeplitz operators and verified symmetry blocks."""
import argparse
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import eigh, lu_factor, lu_solve, svdvals
from scipy.linalg.blas import zherk
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from research.base_polarization_20261202.coarse import _tm_regular, _tm_self
from research.base_polarization_20261202.te_operator import TEOperator
from research.tm_information_boundary_20261202.physics import TMOperator

VARIANTS = ("tm_disk", "tm_pulse9", "tm_point_offdiag", "tm_deconvolved", "te_disk", "te_square")
SIZES = (32, 48, 64, 96, 128)
WIDTHS = (1, 2.5, 4, 6, 8)
MATERIALS = (1, 5, 16, 5 + .5j)


def relative(x, reference):
    return float(np.linalg.norm(x - reference) / max(np.linalg.norm(reference), 1e-300))


def clock_delta(wall, cpu):
    return {"wall_s": perf_counter() - wall, "cpu_s": process_time() - cpu}


def write_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class PhysicalGreen:
    """Direct or FFT entry point for identical finite-ROI coefficients."""

    def __init__(self, variant, n, width, k=2 * np.pi, receiver_order=3):
        self.variant, self.n, self.width, self.k = variant, n, width, k
        self.c = 2 if variant.startswith("te") else 1
        self.d = n*n*self.c
        self.h = width / n
        self.indices = np.arange(self.d)
        theta = np.array([.37])
        angles = np.arange(20) * (2*np.pi/20)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        rx = 1.5*width*directions
        shifts = np.arange(1 - n, n)
        if self.c == 2:
            self.native = TEOperator(n, width, k, variant.split("_")[1])
            self.kernel = self.native.kernel
            self.b = self.native.incident(theta).ravel()
            self.s = self.native.receivers(rx, np.column_stack((-directions[:,1], directions[:,0])))
        elif variant in ("tm_pulse9", "tm_point_offdiag", "tm_deconvolved"):
            rule = {"tm_pulse9": "square", "tm_point_offdiag": "disk",
                    "tm_deconvolved": "deconvolved"}[variant]
            # Repository convention uses angle toward source rather than propagation.
            self.native = TMOperator(n, width, k, theta + np.pi, angles, 1.5*width,
                                     quadrature=rule, receiver_order=receiver_order, dense_limit=0)
            self.kernel = self.native.kernel[np.ix_(abs(shifts), abs(shifts))]
            self.b, self.s = self.native.E[:, 0], self.native.S
        else:
            self.native = None
            dx, dy = np.meshgrid(shifts * self.h, shifts * self.h, indexing="xy")
            off_center = (dx != 0) | (dy != 0)
            self.kernel = np.empty(dx.shape, dtype=complex)
            self.kernel[off_center] = _tm_regular(dx[off_center], dy[off_center], self.h, k, "disk")
            self.kernel[~off_center] = _tm_self(self.h, k, "disk")
            axis = (np.arange(n) + .5 - n/2)*self.h
            x, y = np.meshgrid(axis, axis, indexing="xy")
            centers = np.column_stack((x.ravel(), y.ravel()))
            self.b = np.exp(1j*k*(centers @ np.array([np.cos(theta[0]), np.sin(theta[0])])))
            dx, dy = (rx[:, None, :] - centers[None, :, :]).transpose(2, 0, 1)
            self.s = _tm_regular(dx, dy, self.h, k, "disk")
            self.pad = next_fast_len(2*n-1)
            embedding = np.zeros((self.pad, self.pad), dtype=complex)
            embedding[np.ix_(shifts % self.pad, shifts % self.pad)] = self.kernel
            self.spectrum = fft2(embedding, workers=1)
        self.y, self.x = np.divmod(self.indices // self.c, n)
        self.component = self.indices % self.c

    def green(self, values):
        if self.c == 2:
            return self.native.apply(values.reshape(self.n, self.n, 2)).ravel()
        if self.native is not None:
            return self.native.green(values)
        transformed = fft2(values.reshape(self.n, self.n), s=(self.pad, self.pad), workers=1)
        return ifft2(transformed*self.spectrum, workers=1)[:self.n,:self.n].ravel()

    def green_adjoint(self, values):
        rhs_shape = values.shape[1:]
        if self.c == 2:
            fields = values.reshape((self.n,self.n,2) + rhs_shape)
            return self.native.adjoint(fields).reshape(values.shape)
        fields = values.reshape(self.n,self.n,-1)
        pad, spectrum = ((self.pad,self.spectrum) if self.native is None
                         else (self.native.pad,self.native.spectrum))
        z = fft2(fields, s=(pad,pad), axes=(0,1), workers=1)
        out = ifft2(z*spectrum.conj()[...,None],axes=(0,1),workers=1)
        return out[:self.n,:self.n].reshape(values.shape)

    def imag_stencil(self):
        return (self.kernel-self.kernel[::-1,::-1].conj())/(2j)

    def entries(self, rows, cols):
        delta_y = self.y[rows, None] - self.y[cols] + self.n - 1
        delta_x = self.x[rows, None] - self.x[cols] + self.n - 1
        if self.c == 1:
            return self.kernel[delta_y, delta_x]
        return self.kernel[delta_y, delta_x,
                           self.component[rows, None] + self.component[cols]]

    def symmetry_defects(self):
        k = self.kernel
        if self.c == 1:
            transforms = (k[:, ::-1], k[::-1, :], k.T)
        else:
            reflection = np.array([1, -1, 1])
            transforms = (k[:, ::-1]*reflection, k[::-1, :]*reflection,
                          k.transpose(1,0,2)[:,:, [2,1,0]])
        result = {}
        for name, transformed in zip(("reflection_x","reflection_y","swap_xy"), transforms, strict=True):
            difference = abs(k - transformed)
            if self.c == 1:
                defect = difference.sum()
            else:
                defect = max((difference[:,:,0]+difference[:,:,1]).sum(),
                             (difference[:,:,2]+difference[:,:,1]).sum())
            result[name] = float(defect)
        return result

    def flip(self, states, axis):
        x, y = self.x[states], self.y[states]
        comp = self.component[states]
        if axis == 0:
            x = self.n - 1 - x
        else:
            y = self.n - 1 - y
        sign = np.where(comp == axis, -1, 1) if self.c == 2 else np.ones(len(states), int)
        return (y*self.n + x)*self.c + comp, sign

    def quadrant_orbits(self, diagonal):
        quadrant = self.indices[(self.x < self.n//2) & (self.y < self.n//2)]
        if diagonal is None:
            return quadrant, None, np.ones(len(quadrant))
        swap = ((self.x[quadrant]*self.n + self.y[quadrant])*self.c
                + (1-self.component[quadrant] if self.c == 2 else 0))
        chosen = quadrant <= swap if diagonal == 1 else quadrant < swap
        a, b = quadrant[chosen], swap[chosen]
        return a, b, np.where(a == b, 1., 1/np.sqrt(2))

    def basis(self, px, py, diagonal):
        a, b, weights = self.quadrant_orbits(diagonal)
        columns = np.arange(len(a))
        x_states, y_states, entries = [], [], []

        def add_reflections(states, ids, weights):
            cx, sx = self.flip(states, 0)
            cy, sy = self.flip(states, 1)
            cxy, sxy = self.flip(cx, 1)
            x_states.extend((states, cx, cy, cxy))
            y_states.extend((ids, ids, ids, ids))
            entries.extend((weights, px*sx*weights, py*sy*weights, px*py*sx*sxy*weights))

        add_reflections(a, columns, weights/2)
        if b is not None:
            free = a != b
            add_reflections(b[free], columns[free], diagonal*weights[free]/2)
        return csr_matrix((np.concatenate(entries),
                           (np.concatenate(x_states), np.concatenate(y_states))),
                          shape=(self.d, len(a)))

    def block(self, px, py, diagonal):
        a, b, weights = self.quadrant_orbits(diagonal)

        def reflection_sum(rows, cols):
            cx, sx = self.flip(cols, 0)
            cy, sy = self.flip(cols, 1)
            cxy, sxy = self.flip(cx, 1)
            total = self.entries(rows, cols)
            total += self.entries(rows, cx) * (px*sx)
            total += self.entries(rows, cy) * (py*sy)
            total += self.entries(rows, cxy) * (px*py*sx*sxy)
            return total

        out = np.empty((len(a), len(a)), dtype=complex, order="F")
        for start in range(0, len(a), 96):
            sl = slice(start, start+96)
            values = reflection_sum(a, a[sl])
            if b is not None:
                # Use one row representative for each orbit, using commutation
                # with swap to transport the other row. Fixed points have norm 1.
                nonfixed = a[sl] != b[sl]
                values[:, nonfixed] += diagonal*reflection_sum(a, b[sl][nonfixed])
                values *= ((np.where(a == b, 1, 2)*weights)[:, None]*weights[sl])
            out[:, sl] = values
        return out


def eigs(a):
    return eigh(a, eigvals_only=True, overwrite_a=True, check_finite=False, driver="evd")


def hermitian_imag(matrix):
    return np.asfortranarray((matrix - matrix.conj().T)/(2j))


def spectra(g, gamma, validate=False):
    cpu, wall = process_time(), perf_counter()
    parts, details = [], []
    blocks = [(p, p, diag, 1) for p in (1, -1) for diag in (1, -1)]
    blocks += [(1, -1, None, 2)]
    for px, py, diag, multiplicity in blocks:
        w, c = perf_counter(), process_time()
        matrix = g.block(px, py, diag)
        d = matrix.shape[0]
        if not d:
            continue
        defect = float(np.linalg.norm(matrix - matrix.T) / np.linalg.norm(matrix))
        angles = hermitian_imag(matrix)
        h = eigs(np.array(angles, order="F"))
        matrix.ravel(order="F")[::d+1] += 1j*gamma
        normal = zherk(1., matrix, trans=2, lower=1)
        a_squared = eigs(np.array(normal, order="F"))
        # U* U is congruent through G+iγI to B−4γH, B=(G+iγI)*(G+iγI).
        # Solve the pencil H v= λ B v to keep the near-unit deviations explicit.
        delta = -4*gamma*eigh(angles, normal, eigvals_only=True, overwrite_a=True,
                              overwrite_b=True, check_finite=False, driver="gv")[::-1]
        parts.append((h, a_squared, delta, multiplicity))
        details.append({"parity": [px, py], "swap": diag, "d": d,
                        "multiplicity": multiplicity, "reciprocity_relative": defect,
                        **clock_delta(w, c)})
    h, a_squared, delta = [np.sort(np.concatenate([np.tile(part[i], part[3]) for part in parts]))
                           for i in range(3)]
    if len(h) != g.d:
        raise RuntimeError(f"Symmetry multiplicity {len(h)} differs from {g.d}")
    sig_u = np.sqrt(np.maximum(0., 1+delta))
    sig_a = np.sqrt(a_squared)
    tolerance = np.finfo(float).eps*g.d*max(abs(h[0]), abs(h[-1]))
    h0_min, h0_max = 2+delta[0], 2+delta[-1]
    result = dict(H0_eigen_min=float(h0_min), H0_eigen_max=float(h0_max),
                  H0_cond2=float(h0_max/h0_min), H_min=float(h[0]), H_max=float(h[-1]), H_sign_tolerance=tolerance,
                  H_negative_above_tol=int(np.sum(h < -tolerance)), H_negative_raw=int(np.sum(h < 0)),
                  U_smax=float(sig_u[-1]), U_smin=float(sig_u[0]),
                  U_norm_minus1_stable=float(delta[-1]/(sig_u[-1]+1)),
                  U_norm_squared_minus1=float(delta[-1]), A_smin=float(sig_a[0]),
                  A_smax=float(sig_a[-1]), A_cond2=float(sig_a[-1]/sig_a[0]),
                  upper_norm_bound_from_H=float(np.sqrt(1+4*gamma*max(0, -h[0])/a_squared[0])),
                  blocks=details, symmetry_defect_all_lag_sums=g.symmetry_defects(),
                  **clock_delta(wall, cpu))
    arrays = dict(H_eigenvalues=h, U_singular_values=sig_u, U_sigma_squared_minus_1=delta,
                  GD_plus_i_gamma_I_singular_values=sig_a)
    if validate:
        full = np.asfortranarray(g.entries(g.indices, g.indices))
        sample = np.random.default_rng(994).normal(size=(2,g.d)).view(complex).ravel()
        result["fft_dense_relative"] = relative(g.green(sample), full @ sample)
        h_full = eigs(hermitian_imag(full))
        a = full + 1j*gamma*np.eye(g.d)
        inverse = lu_solve(lu_factor(a), np.eye(g.d, dtype=complex))
        u = np.eye(g.d) - 2j*gamma*inverse
        result.update(validation_full_H_max_abs=float(np.max(abs(h_full-h))),
                      validation_full_U_singular_max_abs=float(np.max(abs(svdvals(u)[::-1]-sig_u))),
                      validation_full_A_singular_max_abs=float(np.max(abs(svdvals(a)[::-1]-sig_a))))
    return result, arrays


def direct_reference(g, contrast):
    mask = g.x*g.h + (.5-g.n/2)*g.h, g.y*g.h + (.5-g.n/2)*g.h
    active = g.indices[np.hypot(*mask) <= .14*g.width]
    values = np.zeros(g.d, dtype=complex)
    m = np.zeros(g.d, dtype=complex)
    m[active] = contrast
    block = g.entries(active, active)
    a = np.asfortranarray(np.eye(len(active)) - contrast*block)
    rhs = contrast*g.b[active]
    lu = lu_factor(a, overwrite_a=True, check_finite=False)
    values[active] = lu_solve(lu, rhs, check_finite=False)
    # Refine using the independently preserved active Green block.
    for _ in range(2):
        r = rhs - (values[active] - contrast*(block @ values[active]))
        values[active] += lu_solve(lu, r, check_finite=False)
    defect = float(np.linalg.norm(values[active] - contrast*(block @ values[active]) - rhs)
                   / np.linalg.norm(rhs))
    return values, m, g.s @ values, defect


def iterative_shifted(g, gamma):
    calls = {"solves": 0, "green": 0, "worst_relative_defect": 0., "gmres_flags": 0}
    diag = g.entries(g.indices[:1], g.indices[:1])[0,0] + 1j*gamma

    def apply(z):
        calls["green"] += 1
        return g.green(z) + 1j*gamma*z

    mat = LinearOperator((g.d, g.d), matvec=apply, dtype=complex)
    preconditioner = LinearOperator(mat.shape, matvec=lambda z: z/diag, dtype=complex)

    def solve(psi, rtol):
        calls["solves"] += 1
        if not np.any(psi):
            return psi.copy()
        current, status = gmres(mat, psi, M=preconditioner, restart=60, maxiter=8, rtol=rtol, atol=0.)
        defect = float(np.linalg.norm(apply(current) - psi)/np.linalg.norm(psi))
        calls["worst_relative_defect"] = max(calls["worst_relative_defect"], defect)
        calls["gmres_flags"] += int(status != 0)
        return current
    return solve, calls


def factored_shifted(g, gamma):
    """Exact shifted solve in the finite operator orthonormal symmetry sectors."""
    wall, cpu = perf_counter(), process_time()
    sectors = [(p, p, diag) for p in (1, -1) for diag in (1, -1)]
    sectors += [(1, -1, None), (-1, 1, None)]
    factors = []
    for px, py, diagonal in sectors:
        a = g.block(px, py, diagonal)
        d = a.shape[0]
        if d:
            a.ravel(order="F")[::d+1] += 1j*gamma
            q = g.basis(px, py, diagonal)
            factors.append((q, q.T.tocsr(), lu_factor(a, overwrite_a=True, check_finite=False)))
    setup = dict(block_factors=len(factors), **clock_delta(wall, cpu),
                 factor_bytes=sum(int(lu.nbytes+piv.nbytes) for _, _, (lu,piv) in factors))
    calls = {"solves": 0, "green": 0, "worst_relative_defect": 0., "gmres_flags": 0}

    def solve(psi, rtol):
        calls["solves"] += 1
        if not np.any(psi):
            return psi.copy()
        values = np.zeros_like(psi)
        for q, qt, factor in factors:
            values += q @ lu_solve(factor, qt @ psi, check_finite=False)
        return values
    return solve, calls, setup


def algebra_check(g, gamma, reference, m, data, shifted_solve, calls):
    a = g.green(reference)
    psi = a + 1j*gamma*reference
    s = (1+1j*gamma*m)/(1-1j*gamma*m)
    decoded = shifted_solve(psi, 2e-15)
    defect = float(np.linalg.norm(g.green(decoded)+1j*gamma*decoded-psi)/np.linalg.norm(psi))
    calls["green"] += 1
    u_psi = psi - 2j*gamma*decoded
    w_minus, w_plus = g.b + psi, g.b + u_psi
    out = dict(relative_current_decode=relative(decoded, reference),
               relative_port_decode=relative(g.s @ decoded, data),
               relative_scattering_law=relative(w_minus, s*w_plus),
               S_abs_range=[float(abs(s).min()), float(abs(s).max())],
               shifted_counts=dict(calls), shifted_backward_defect=defect)
    if g.n <= 12:
        full = g.entries(g.indices, g.indices)
        a = full + 1j*gamma*np.eye(g.d)
        b = full - 1j*gamma*np.eye(g.d)
        u = lu_solve(lu_factor(a.T), b.T).T
        fixed = np.eye(g.d) - s[:, None]*u
        alternative_psi = lu_solve(lu_factor(fixed), (s-1)*g.b)
        alternative_current = lu_solve(lu_factor(a), alternative_psi)
        out.update(direct_Cayley_current=relative(alternative_current, reference),
                   direct_Cayley_port=relative(g.s@alternative_current, data))
    return out


def advance(g, gamma, j_ref, m, d_ref, method, shots, seconds, shifted_solve, calls):
    start, cpu_start = perf_counter(), process_time()
    s = (1+1j*gamma*m)/(1-1j*gamma*m)
    forcing = (s-1)*g.b
    psi = np.zeros(g.d, dtype=complex)
    previous_psi, previous_error = [], []
    trace = []
    reason = "step_limit"
    for step in range(shots+1):
        current = shifted_solve(psi, 1e-11)
        u_psi = psi - 2j*gamma*current
        defect = forcing + s*u_psi - psi
        # Audit the original finite-ROI physics, including inexact shift solve error.
        scattered = g.green(current)
        calls["green"] += 1
        physical = current - m*(g.b + scattered)
        norm_psi = np.linalg.norm(psi)
        if norm_psi:
            shifted_defect = np.linalg.norm(scattered + 1j*gamma*current - psi)/norm_psi
            calls["worst_relative_defect"] = max(calls["worst_relative_defect"], float(shifted_defect))
        trace.append((step, perf_counter()-start, process_time()-cpu_start,
                      relative(current, j_ref), relative(g.s @ current, d_ref),
                      float(np.linalg.norm(physical)/np.linalg.norm(m*g.b)),
                      float(np.linalg.norm(defect)/np.linalg.norm(forcing)),
                      calls["green"]))
        if not np.all(np.isfinite(trace[-1])):
            reason = "nonfinite"
            trace.pop()
            break
        if max(trace[-1][3:6]) < 1e-8:
            reason = "target"
            break
        if perf_counter()-start >= seconds:
            reason = "wall_limit"
            break
        if method == "Anderson":
            previous_psi.append(psi)
            previous_error.append(defect)
            if len(previous_psi) > 7:
                previous_psi.pop(0)
                previous_error.pop(0)
            if len(previous_psi) > 1:
                dx = np.diff(np.column_stack(previous_psi), axis=1)
                df = np.diff(np.column_stack(previous_error), axis=1)
                weights = np.linalg.lstsq(df, defect, rcond=1e-10)[0]
                psi = psi + .5*defect - (dx + .5*df) @ weights
                continue
        psi = psi + .5*defect
    return np.array(trace), dict(method=method, reason=reason, shifted_counts=dict(calls),
                                iterations=trace[-1][0] if trace else None,
                                **clock_delta(start, cpu_start))


def run_forward(g, gamma, output, stem, steps, seconds, shift):
    metadata = {}
    if shift == "block_lu":
        shifted_solve, calls, setup = factored_shifted(g, gamma)
    else:
        shifted_solve, calls = iterative_shifted(g, gamma)
        setup = None
    write_json(output/f"{stem}__shift_setup.json", {"backend": shift, "cost": setup})
    zero_counts = dict.fromkeys(calls, 0)
    for i, contrast in enumerate(MATERIALS):
        start, cpu = perf_counter(), process_time()
        j, m, d, defect = direct_reference(g, contrast)
        reference_time = clock_delta(start, cpu)
        np.savez_compressed(output/f"{stem}__ref_{i}.npz", current=j, contrast=m, ports=d,
                            incident=g.b, relative_original_active_defect=defect)
        calls.update(zero_counts)
        check = algebra_check(g, gamma, j, m, d, shifted_solve, calls)
        row = dict(chi=[contrast.real,contrast.imag], original_active_defect=defect,
                   reference_cost=reference_time, check=check)
        curves = {}
        if steps:
            for method in ("KM", "Anderson"):
                calls.update(zero_counts)
                trace, summary = advance(g, gamma, j, m, d, method, steps, seconds,
                                         shifted_solve, calls)
                curves[method] = trace
                row[method] = summary
            np.savez_compressed(output/f"{stem}__curves_{i}.npz", **curves,
                columns=np.array(["step", "wall_s", "cpu_s", "current_error", "port_error",
                                  "original_residual", "fixed_point_residual", "Green_RHS"]))
        metadata[str(i)] = row
        write_json(output/f"{stem}__forward.json", metadata)
        print(stem, contrast, row, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--n", nargs="+", type=int, default=SIZES)
    parser.add_argument("--width", nargs="+", type=float, default=WIDTHS)
    parser.add_argument("--gamma", type=float, default=1.)
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--shift", choices=("block_lu", "fft_gmres"), default="block_lu")
    parser.add_argument("--skip-spectrum", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--native-k", type=float, default=2*np.pi)
    parser.add_argument("--receiver-order", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for variant in args.variant:
        for n in args.n:
            for width in args.width:
                if n % 2 != 0:
                    raise ValueError("Symmetry quadrants require an even grid")
                stem = f"{variant}__n{n:03d}__L{width:g}__gamma{args.gamma:g}"
                target = args.out/f"{stem}__spectrum.json"
                if not args.forward and target.exists() and not args.validate:
                    continue
                wall, cpu = perf_counter(), process_time()
                g = PhysicalGreen(variant, n, width, args.native_k, args.receiver_order)
                setup = clock_delta(wall,cpu)
                if (not args.skip_spectrum and not target.exists()) or args.validate:
                    result, arrays = spectra(g, args.gamma, validate=args.validate)
                    result.update(variant=variant, n=n, width=width, k=g.k, gamma=args.gamma,
                                  dimension=g.d, setup=setup, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  architecture=platform.machine(), system=platform.system())
                    np.savez_compressed(args.out/f"{stem}__spectrum.npz", **arrays)
                    write_json(target, result)
                    print(stem, {k:v for k,v in result.items() if k != "blocks"}, flush=True)
                if args.forward:
                    run_forward(g, args.gamma, args.out, stem, args.steps, args.seconds, args.shift)


if __name__ == "__main__":
    main()
