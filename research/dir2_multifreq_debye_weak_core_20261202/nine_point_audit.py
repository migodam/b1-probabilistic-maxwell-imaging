"""Mac CPU qualification against an outgoing analytic lossy cylinder and explicit refactor."""
from argparse import ArgumentParser
import json
import os
import platform
from pathlib import Path
from subprocess import check_output
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.special import hankel1, h1vp, jv, jvp

from fine_forward import C0, FineTM, green, grid_xy
from inherited_axial import inherited_axial_operator
from nine_point import NinePointTM


def points(radius, count, shift):
    a = 2*np.pi*(np.arange(count)+shift)/count
    return radius*np.column_stack((np.cos(a), np.sin(a)))


def material(f, background, n, side, radius, quadrature=12):
    s = 2*np.pi*f
    # Passive dispersive synthetic reference, distinct from blinded anatomies.
    eps = 6.7 + 2.55/(1-1j*s*115e-12) + 1j*0.22/(s*8.8541878188e-12)
    xy = grid_xy(n, side)
    step = side/n
    offsets = ((np.arange(quadrature)+0.5)/quadrature-0.5)*step
    fraction = np.zeros((n,n))
    for dx in offsets:
        for dy in offsets:
            fraction += np.sum((xy+[dx,dy])**2, axis=-1) <= radius**2
    fraction /= quadrature**2
    return background + fraction*(eps-background), eps


def analytic_cylinder(f, radius, eps, bg, sources, receivers):
    """Scalar transmission solution with continuity of field and normal derivative."""
    k0 = 2*np.pi*f/C0
    kb, ki = k0*np.sqrt(bg), k0*np.sqrt(eps)
    m = np.arange(-36,37)
    jb, ji = jv(m, kb*radius), jv(m, ki*radius)
    db, di = kb*jvp(m, kb*radius), ki*jvp(m, ki*radius)
    hb, dh = hankel1(m, kb*radius), kb*h1vp(m, kb*radius)
    coefficient = (di*jb-db*ji)/(dh*ji-di*hb)

    def external(port_xy):
        r = np.linalg.norm(port_xy, axis=1)
        a = np.arctan2(port_xy[:,1], port_xy[:,0])
        return hankel1(m[None,:], kb*r[:,None]), np.exp(1j*a[:,None]*m)

    hr, pr = external(receivers)
    hs, ps = external(sources)
    return 0.25j*(hr*pr*coefficient) @ (hs*ps.conj()).T


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))


def factor_reuse_trial(model, i, permittivity, repeats):
    """Exactly match perturbation state, operator, ports, and RHS on both paths."""
    scaled, stiffness, pml_area, incident, ports = model._geometry(i)
    eps = permittivity.ravel()
    corr = 1 + scaled*eps/12
    corr_b = 1 + scaled*model.eps_background/12
    beta_b = scaled*model.eps_background/corr_b
    beta_diff = scaled*eps/corr-beta_b
    contrast = eps-model.eps_background
    diagonal = pml_area*beta_b
    diagonal[model.material] += beta_diff
    a = (stiffness-diags(diagonal, format="csc")).tocsc()
    right_f = np.zeros((a.shape[0], incident.shape[1]), complex, order="F")
    right_t = np.zeros((a.shape[0], ports.shape[0]), complex, order="F")
    right_f[model.material] = beta_diff[:,None] * corr_b*incident
    right_t[model.material] = (ports*(contrast/corr)).T
    timing, _, _ = timed_pair(a, right_f, right_t, repeats)
    return timing


def timed_pair(a, right_f, right_t, repeats):
    at = a.T.tocsc()

    def path(reuse):
        started = perf_counter()
        cpu_started = process_time()
        factor = splu(a, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        fwd_factor_elapsed = perf_counter()-started
        fwd = factor.solve(right_f)
        if reuse:
            adj = factor.solve(right_t, trans="T")
            adjoint_factor_elapsed = 0.0
        else:
            adjoint_start = perf_counter()
            factor_t = splu(at, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
            adjoint_factor_elapsed = perf_counter()-adjoint_start
            adj = factor_t.solve(right_t)
        wall = perf_counter()-started
        cpu = process_time()-cpu_started
        return {
            "wall_s": wall,
            "cpu_s": cpu,
            "forward_factor_wall_s": fwd_factor_elapsed,
            "adjoint_factor_wall_s": adjoint_factor_elapsed,
        }, fwd, adj

    records = {"reuse": [], "refactor": []}
    for run in range(repeats):
        order = (True, False) if run % 2 == 0 else (False, True)
        for reuse in order:
            timing, fwd, adj = path(reuse)
            name = "reuse" if reuse else "refactor"
            records[name].append(timing)
            if reuse:
                reuse_fwd, reuse_adj = fwd, adj
            else:
                ref_fwd, ref_adj = fwd, adj

    defect = a-at
    max_entry = np.max(np.abs(a.data))
    result = {
        "exact_complex_symmetry_max_abs": float(np.max(np.abs(defect.data), initial=0)),
        "non_hermitian_max_abs_over_matrix_max": float(np.max(np.abs((a-a.conj().T).data))/max_entry),
        "forward_linear_residual": relative(a@reuse_fwd, right_f),
        "transpose_linear_residual": relative(at@reuse_adj, right_t),
        "forward_field_difference": relative(reuse_fwd, ref_fwd),
        "transpose_field_difference": relative(reuse_adj, ref_adj),
        "forward_rhs": right_f.shape[1],
        "adjoint_rhs": right_t.shape[1],
        "median_wall_speedup": np.median([r["wall_s"] for r in records["refactor"]])
            /np.median([r["wall_s"] for r in records["reuse"]]),
        "median_cpu_speedup": np.median([r["cpu_s"] for r in records["refactor"]])
            /np.median([r["cpu_s"] for r in records["reuse"]]),
        "raw_timings": records,
    }
    return result, reuse_fwd, reuse_adj


def inherited_axial_audit(repeats):
    side, radius = 0.42, 0.053
    frequencies = np.array([0.50, 0.78, 1.18, 1.90, 3.00])*1e9
    bg = 3.024+0.010j
    sources = points(.143, 12, .19)
    receivers = points(.137, 24, .73)
    rows = []
    for n in (64, 128):
        xy = grid_xy(n, side).reshape(-1, 2)
        h = side/n
        for f in frequencies:
            eps_map, eps = material(f, bg, n, side, radius)
            k0 = 2*np.pi*f/C0
            kb = k0*np.sqrt(bg)
            contrast = eps_map.ravel()-bg
            active = contrast != 0
            u_inc = green(kb, xy[active, None, :]-sources)
            ports = (k0*h)**2 * green(kb, receivers[:, None, :]-xy[active])
            a = inherited_axial_operator(eps_map, h, k0, bg)
            rhs = np.zeros((len(xy), len(sources)), dtype=complex, order="F")
            rhs[active] = ((k0*h)**2 * contrast[active])[:, None] * u_inc
            adjoint_rhs = np.zeros((len(xy), len(receivers)), dtype=complex, order="F")
            adjoint_rhs[active] = (ports * contrast[active]).T
            timing, scattered, _ = timed_pair(a, rhs, adjoint_rhs, repeats)
            data = ports @ (contrast[active,None] * (scattered[active]+u_inc))
            reference = analytic_cylinder(f, radius, eps, bg, sources, receivers)
            error = relative(data, reference)
            rows.append({"computational_n": n, "computational_side_m": side,
                         "frequency_ghz": f/1e9, "analytic_port_relative_l2": error,
                         "operator_nnz": a.nnz, "matched_forward_and_adjoint": timing})
            print(f"inherited n={n} f={f/1e9:g} analytic error={error:.3%} "
                  f"wall speedup={timing['median_wall_speedup']:.3f}", flush=True)
    return rows


def nine_point_audit(grids, repeats):
    side, radius = 0.18, 0.053
    frequencies = np.array([0.50, 0.78, 1.18, 1.90, 3.00])*1e9
    bg = 3.024+0.010j
    sources = points(.143, 12, 0.19)
    receivers = points(.137, 24, 0.73)
    rows = []
    for n in grids:
        model = NinePointTM(n, side, frequencies, sources, receivers, eps_background=bg)
        for i, f in enumerate(frequencies):
            eps_map, eps = material(f, bg, n, side, radius)
            data = model.forward_one(i, eps_map)
            reference = analytic_cylinder(f, radius, eps, bg, sources, receivers)
            stats = model.last_audit[i]
            timing = factor_reuse_trial(model, i, eps_map, repeats)
            row = {
                "material_n": n,
                "padded_n": model.computational_n,
                "frequency_ghz": f/1e9,
                "material_epsilon": [eps.real, eps.imag],
                "analytic_port_relative_l2": relative(data, reference),
                "production_forward": stats,
                "matched_forward_and_adjoint": timing,
            }
            print(f"n={n} f={f/1e9:g} analytic error={row['analytic_port_relative_l2']:.3%} "
                  f"wall speedup={timing['median_wall_speedup']:.3f}", flush=True)
            rows.append(row)

    fine_rows = []
    fine = FineTM(96, side, frequencies, sources, receivers, eps_background=bg)
    for i, f in enumerate(frequencies):
        eps_map, eps = material(f, bg, 96, side, radius)
        started = perf_counter()
        data, fields = fine.forward_one(i, eps_map, return_fields=True)
        elapsed = perf_counter()-started
        reference = analytic_cylinder(f, radius, eps, bg, sources, receivers)
        fine_rows.append({
            "material_n": 96,
            "frequency_ghz": f/1e9,
            "analytic_port_relative_l2": relative(data, reference),
            "build_and_solve_wall_s": elapsed,
            "shape_fields": fields.shape,
            **fine.last_audit[i],
        })
        print(f"fine 96 f={f/1e9:g} analytic error={fine_rows[-1]['analytic_port_relative_l2']:.3%}",
              flush=True)

    n = 32
    check = NinePointTM(n, side, frequencies[-1:], sources, receivers, eps_background=bg)
    eps, _ = material(frequencies[-1], bg, n, side, radius)
    _, _, jac = check.solve(0, eps, derivative=True)
    rng = np.random.default_rng(562)
    direction = rng.standard_normal((n,n)) + 1j*rng.standard_normal((n,n))
    predicted = np.einsum("rsxy,xy->rs", jac, direction)
    step = 2e-5
    difference = (check.forward_one(0, eps+step*direction)
                  -check.forward_one(0, eps-step*direction))/(2*step)
    derivative = {"frequency_ghz": 3.0, "material_n": n, "centered_difference_step": step,
                  "complex_direction_relative_error": relative(predicted, difference)}
    processor = platform.processor()
    if platform.system() == "Darwin":
        processor = check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return {
        "contract": {"model": "synthetic dispersive lossy TM cylinder, analytic harmonics ±36",
                     "side_m": side, "radius_m": radius, "background_epsilon": [bg.real,bg.imag],
                     "port_radii_m": [.143,.137], "source_count": 12, "receiver_count": 24,
                     "fraction_quadrature_per_axis": 12,
                     "production_pml_gap_m": .023, "production_pml_thickness_m": .09,
                     "production_pml_design_round_trip": 1e-6,
                     "sparse_timing_boundary": "factor, forward and transpose solves; identical matrices and RHS, setup and Jacobian packing excluded",
                     "repeats_per_row": repeats},
        "host": {"platform": platform.platform(), "processor": processor,
                 "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                 "thread_settings": {k: os.getenv(k) for k in (
                     "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")}},
        "nine_point": rows, "independent_fine": fine_rows, "tangent": derivative,
    }


def production_tangent_audit(grids, output):
    side, radius = .18, .053
    fg = np.array([.50, .78, 1.18, 1.90, 3.00])*1e9
    bg = 3.024+.010j
    sources, receivers = points(.143, 12, .19), points(.137, 24, .73)
    results = {
        "contract": "One actual NinePointTM.solve per frequency on an analytic lossy cylinder. "
                    "Wall and process CPU include setup, factorization, all RHS, port projection, "
                    "and full complex Jacobian construction. No optimizer.",
        "grids_requested": grids,
        "rows": [],
    }
    for n in grids:
        model = NinePointTM(n, side, fg, sources, receivers, eps_background=bg)
        for i, f in enumerate(fg):
            eps, _ = material(f, bg, n, side, radius)
            wall0, cpu0 = perf_counter(), process_time()
            data, total, jac = model.solve(i, eps, derivative=True)
            wall, cpu = perf_counter()-wall0, process_time()-cpu0
            if not np.isfinite(jac).all():
                raise RuntimeError("non-finite Jacobian")
            row = {"material_n": n, "frequency_ghz": f/1e9,
                   "total_wall_s": wall, "total_cpu_s": cpu,
                   "data_shape": data.shape, "total_field_shape": total.shape,
                   "jacobian_shape": jac.shape, **model.last_audit[i]}
            results["rows"].append(row)
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(results, indent=2)+"\n")
            temp.replace(output)
            print(f"full tangent n={n} f={f/1e9:g}: {wall:.4f} s wall, {cpu:.4f} s CPU",
                  flush=True)
    return results


def main():
    parser = ArgumentParser()
    parser.add_argument("--grids", type=int, nargs="+", default=[64,96,128])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inherited-only", action="store_true")
    parser.add_argument("--full-tangent-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("nine_point_audit.json"))
    args = parser.parse_args()
    if args.full_tangent_only:
        production_tangent_audit(args.grids, args.output)
        return
    if args.inherited_only:
        result = {
            "contract": {
                "inherited_original": ".artifacts/va_cie_tap_20261201/part2_large_scale_engine/inherited/track_a/large_helmholtz.py::_components",
                "changes": "actual complex bath and material, removed auxiliary imaginary shift and disk cell factor, retained Neumann-derived axial stencil and impedance face closure",
                "linear_algebra": "same forward and transpose RHS, one versus two SuperLU factorizations, paired alternating order",
                "host": platform.platform(),
                "repeats_per_row": args.repeats,
            },
            "inherited_axial": inherited_axial_audit(args.repeats),
        }
    else:
        result = nine_point_audit(args.grids, args.repeats)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(args.output, result.get("tangent", ""), flush=True)


if __name__ == "__main__":
    main()
