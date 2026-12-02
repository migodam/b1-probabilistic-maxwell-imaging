"""Perturbation-checked high-grid spectrum with finite-domain shifted solves."""
import argparse
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.blas import zherk
from scipy.sparse.linalg import LinearOperator, eigsh

from audit import HERE, PhysicalGreen, VARIANTS, clock_delta, eigs, write_json
from sign_witness import radiation_form, radiation_kernel, signed_correction


def gram_spectrum(v, dimension):
    gram = zherk(1., v, trans=2, lower=1)
    eigen = np.maximum(eigs(gram), 0)
    return np.r_[np.zeros(dimension-len(eigen)), eigen]


def solve_shift_adjoint(g, rhs, gamma):
    """Solve all plane-wave right-hand sides by exact finite operator blocks."""
    sectors = [(p, p, diag) for p in (1, -1) for diag in (1, -1)]
    sectors.append((1, -1, None))
    swap = ((g.x*g.n + g.y)*g.c + (1-g.component if g.c == 2 else 0))
    result = np.zeros_like(rhs)
    for px, py, diagonal in sectors:
        block = g.block(px, py, diagonal)
        d = block.shape[0]
        if not d:
            continue
        block.ravel(order="F")[::d+1] += 1j*gamma
        q = g.basis(px, py, diagonal)
        bases = (q,q[swap]) if diagonal is None else (q,)
        lu = lu_factor(block, overwrite_a=True, check_finite=False)
        for basis in bases:
            reduced_rhs = np.asfortranarray(basis.T @ rhs)
            solved = lu_solve(lu, reduced_rhs, trans=2, overwrite_b=True, check_finite=False)
            result += basis @ solved
    return result


def passive_bounds(g, q, gamma):
    start, cpu_start = perf_counter(), process_time()
    ang_x, ang_y, form = radiation_form(g, q)
    phase = g.k*g.h*(g.x[:,None]*ang_x + g.y[:,None]*ang_y)
    wave = np.exp(1j*phase) * np.sqrt((g.k*g.h)**2/(4*q)*form)
    if g.c > 1:
        wave *= np.where(g.component[:,None] == 0, -ang_y, ang_x)
    kernel, _ = radiation_kernel(g, q)
    correction = signed_correction(g, kernel)
    d = abs(g.imag_stencil() - kernel)
    row_bound = (np.sum(d) if g.c == 1 else
                 max(np.sum(d[:,:,0]+d[:,:,1]), np.sum(d[:,:,2]+d[:,:,1])))
    total_H_error = float(abs(correction)+row_bound)
    # The minimum real Rayleigh quotient of -iA bounds sigma_min(A) from below.
    smin_lower = gamma + min(0.,correction) - row_bound
    if smin_lower <= 0:
        raise ValueError("Shift inverse bound needs a positive lower singular value")
    stage_gram = clock_delta(start, cpu_start)
    w_angular = gram_spectrum(np.asfortranarray(wave), g.d)
    solution = solve_shift_adjoint(g, wave, gamma)
    u_delta = -4*gamma*gram_spectrum(np.asfortranarray(solution), g.d)[::-1]
    residual_squared = 0.
    for i in range(0,q,8):
        sl = slice(i,i+8)
        r = g.green_adjoint(solution[:,sl]) - 1j*gamma*solution[:,sl] - wave[:,sl]
        residual_squared += np.vdot(r,r).real
    residual_bound = np.sqrt(residual_squared)
    solve_error = float(residual_bound/np.linalg.norm(wave))
    solution_norm = np.sqrt(max(0.,-u_delta[0]/(4*gamma)))
    delta_solution = residual_bound/smin_lower
    shift_bound = 4*gamma*(2*solution_norm*delta_solution + delta_solution**2)
    error = 4*gamma*total_H_error/smin_lower**2 + shift_bound
    stage_U = clock_delta(start, cpu_start)

    def apply(z):
        return g.green(z)+1j*gamma*z

    def normal(z):
        y = apply(z)
        return g.green_adjoint(y) - 1j*gamma*y

    normal_fft = LinearOperator((g.d,g.d), matvec=normal, dtype=complex)
    v0 = np.random.default_rng(861).normal(size=g.d)
    a_max, vec = eigsh(normal_fft, k=1, which="LA", tol=1e-11, ncv=30, v0=v0)
    max_eigenvalue_residual = float(np.linalg.norm(normal(vec[:,0])-a_max[0]*vec[:,0]))
    x, y = np.pi*(g.x+.5)/g.n, np.pi*(g.y+.5)/g.n
    envelope = (np.sin(x)*np.sin(y))**4
    eps = []
    for wx, wy in ((0,np.pi),(np.pi,0),(np.pi,np.pi),(.6*np.pi, .6*np.pi)):
        norm = np.hypot(wx, wy)
        t = ((-wy)/norm, wx/norm)
        curr = envelope*np.exp(1j*(wx*g.x+wy*g.y))
        if g.c == 2:
            curr *= np.array(t)[g.component]
        eps.append(float(np.linalg.norm(apply(curr)) / np.linalg.norm(curr)))
    smin_upper = min(eps)
    smax_ritz = np.sqrt(a_max[0])
    lags = abs(g.kernel)
    abs_row_bound = (float(lags.sum()) if g.c==1 else
                     max(np.sum(lags[:,:,0]+lags[:,:,1]),np.sum(lags[:,:,2]+lags[:,:,1])))
    smax_fallback_upper = abs_row_bound + gamma
    h0_eig_min = 2+u_delta[0]
    h0_eig_max = 2+u_delta[-1]
    h0_condition_bounds = [float(max(1.,(h0_eig_max-error)/(h0_eig_min+error))),
                           float((h0_eig_max+error)/max(1.,h0_eig_min-error))]
    result = dict(H0_cond2_interval=h0_condition_bounds, variant=g.variant, n=g.n, width=g.width, dimension=g.d, gamma=gamma,
                  mathematical_method="radiation angular Gram plus active-operator Weyl discrepancy",
                  angular_nodes=q, all_H_eigenvalue_abs_error_bound=total_H_error,
                  H_lower_bound=float(correction-row_bound), H_min_model=float(w_angular[0]+correction),
                  U_norm_interval=[float(np.sqrt(max(0.,1-error))),float(np.sqrt(1+error))],
                  all_U_singular_value_squared_abs_error_bound=error,
                  A_smin_bracket=[float(smin_lower),smin_upper],
                  A_smax_ritz=float(smax_ritz), A_smax_squared_ritz_residual=max_eigenvalue_residual,
                  A_cond2_using_ritz_numerator_interval=[float(smax_ritz/smin_upper),
                                                          float(smax_ritz/smin_lower)],
                  A_cond2_conservative_interval=[float(smax_ritz/smin_upper),
                                                  float(smax_fallback_upper/smin_lower)],
                  numerical_note="Bounds cover Green model discrepancy in exact arithmetic. "
                                 "No outward-rounded arithmetic or rigorous top-Ritz certificate. "
                                  "All shifted-adjoint plane-wave residuals are included in the squared-U perturbation bound.",
                  radiation_wall_cpu_s=stage_gram, through_U_wall_cpu_s=stage_U,
                  shifted_adjoint_Frobenius_relative_defect=solve_error,
                  squared_U_shift_solve_error_bound=float(shift_bound),
                  **clock_delta(start,cpu_start))
    return result, dict(H_eigenvalues_model=w_angular+correction,
                        U_singular_values_model=np.sqrt(np.maximum(0,1+u_delta)),
                        U_sigma_squared_minus_1_model=u_delta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", nargs="+", choices=VARIANTS, default=["te_disk", "te_square"])
    p.add_argument("--n", type=int,nargs="+",default=[96,128])
    p.add_argument("--width", type=float,nargs="+",default=[1,2.5,4,6,8])
    p.add_argument("--angular",type=int,default=256)
    p.add_argument("--gamma",type=float,default=1.)
    args = p.parse_args()
    out = HERE/"bounded"
    out.mkdir(exist_ok=True)
    for n in args.n:
        for width in args.width:
            for variant in args.variant:
                stem = f"{variant}__n{n:03d}__L{width:g}__gamma{args.gamma:g}"
                if (out/f"{stem}.json").exists():
                    continue
                result, arrays = passive_bounds(PhysicalGreen(variant,n,width),args.angular,args.gamma)
                np.savez_compressed(out/f"{stem}.npz",**arrays)
                write_json(out/f"{stem}.json",result)
                print(stem,result,flush=True)


if __name__ == "__main__":
    main()
