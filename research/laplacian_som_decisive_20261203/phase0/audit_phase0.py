"""Audit the original bundle as supplied and the numerical replay side by side."""
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import block_diag, eigh, lstsq, qr, solve_triangular
from scipy.special import hankel1

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archive" / "experiments"
REPLAY = ROOT / "replay" / "experiments"
sys.path.insert(0, str(REPLAY))
import kill_tests as kt

EPS = np.finfo(float).eps
RNG = np.random.default_rng(20261203)


def norm(value):
    return float(np.linalg.norm(value))


def relative(error, reference):
    return norm(error) / max(norm(reference), np.finfo(float).tiny)


def compare_tables():
    results = {}
    names = [
        "hessian_summary", "feedback_summary", "continuation", "grid_refinement",
        "schur_summary", "reference_summary", "reference_traces",
    ]
    for table in names:
        with (ARCHIVE / f"{table}.csv").open() as stream:
            old = list(csv.DictReader(stream))
        with (REPLAY / f"{table}.csv").open() as stream:
            new = list(csv.DictReader(stream))
        assert len(old) == len(new)
        maximum = (0.0, "", 0)
        for index, (before, after) in enumerate(zip(old, new)):
            assert before.keys() == after.keys()
            for key, value in before.items():
                if "elapsed" in key:
                    continue
                try:
                    a, b = float(value), float(after[key])
                except ValueError:
                    assert value == after[key], (table, index, key, value, after[key])
                    continue
                scale = max(1., abs(a))
                maximum = max(maximum, (abs(a - b) / scale, key, index))
        results[table] = dict(
            rows=len(old), max_scaled_abs_difference=maximum[0],
            limiting_field=maximum[1], limiting_row=maximum[2],
            pass_replay=maximum[0] < 1e-8,
        )
    for table, keys in {
        "lifting_results": [
            "condition_G", "condition_Aqq", "condition_T", "condition_D",
            "correction_numeric_rank", "local_L_plus_I_fit_relative_error",
        ],
    }.items():
        old = json.loads((ARCHIVE / f"{table}.json").read_text())
        new = json.loads((REPLAY / f"{table}.json").read_text())
        maximum = max(abs(new[k] - old[k]) / max(1., abs(old[k])) for k in keys)
        errors = {key: value for key, value in new.items() if key.endswith(("relative_error", "relative_norm")) and key != "local_L_plus_I_fit_relative_error"}
        threshold = 64 * EPS * max(new["condition_G"], new["condition_Aqq"], new["condition_D"])
        results[table] = dict(
            max_scaled_abs_difference=maximum, dense_lifting_errors=errors,
            condition_aware_threshold=threshold, local_fit_error=new["local_L_plus_I_fit_relative_error"],
            pass_replay=maximum < 1e-8 and max(errors.values()) <= threshold,
        )
    results["reference_implementation"] = json.loads(
        (REPLAY / "reference_results.json").read_text()
    )["implementation_checks"]
    check = results["reference_implementation"]
    check["pass_replay"] = (
        check["t1_direct_normal_update_relative_difference"] < 64 * EPS
        and abs(check["t1_exact_line_search_alpha"] - 1.) < 64 * EPS
        and check["uphill_proposal_fallback"]
        and check["uphill_proposal_objective_decrease"] > 0.
    )
    return results


def residual_summary(model, chi, beta, current):
    g, s, b, y = (model[key] for key in ("GD", "GS", "B", "Y"))
    r_raw = current - chi[:, None] * (b + g @ current)
    r_cie = r_raw / (1. + beta * chi[:, None])
    r_data = s @ current - y
    raw_forward_matrix = np.eye(len(chi)) - chi[:, None] * g
    direct = s @ np.linalg.solve(raw_forward_matrix, chi[:, None] * b) - y
    defect = r_data - s @ np.linalg.solve(raw_forward_matrix, r_raw)
    reference_scale = norm(y)
    total = norm(r_cie) ** 2
    bright = norm(model["V"].conj().T @ r_cie)
    weak = norm(model["N"].conj().T @ r_cie)
    return {
        "full_state_norm_per_current": relative(r_cie, current),
        "bright_state_norm_per_current": bright / norm(current),
        "weak_state_norm_per_current": weak / norm(current),
        "original_full_state_norm_per_current": relative(r_raw, current),
        "original_bright_state_norm_per_current": relative(model["V"].conj().T @ r_raw, current),
        "original_weak_state_norm_per_current": relative(model["N"].conj().T @ r_raw, current),
        "receiver_relative_residual": relative(r_data, y),
        "full_objective": 0.5 * (total + norm(r_data) ** 2),
        "direct_forward_receiver_relative_error": norm(direct) / reference_scale,
        "forward_residual_identity_error_per_data": norm(direct - defect) / reference_scale,
        "state_pythagorean_absolute_scaled_error": abs(total - bright**2 - weak**2) / max(1., total),
    }


def weak_state_audit(model, aperture, contrast, chi, point):
    n, g, b_inc, jd = (model[key] for key in ("N", "GD", "B", "Jd"))
    a = np.eye(n.shape[1]) - n.conj().T @ (chi[:, None] * g) @ n
    b = n.conj().T @ (chi[:, None] * (b_inc + g @ jd))
    _, u = eigh(model["Lweak"])
    a_u = u.conj().T @ a @ u
    b_u = u.conj().T @ b
    m = a.shape[0] // 2
    acc, acf = a_u[:m, :m], a_u[:m, m:]
    afc, aff = a_u[m:, :m], a_u[m:, m:]
    bc, bf = b_u[:m], b_u[m:]
    feedback = acf @ np.linalg.solve(aff, afc)
    source = acf @ np.linalg.solve(aff, bf)
    schur = acc - feedback
    coarse = np.linalg.solve(schur, bc - source)
    fine = np.linalg.solve(aff, bf - afc @ coarse)
    schur_recovered = u @ np.vstack([coarse, fine])
    direct = np.linalg.solve(a, b)
    trunc = np.linalg.solve(acc, bc)
    net = source - feedback @ coarse
    conditions = {key: float(np.linalg.cond(value)) for key, value in [
        ("full", a), ("coarse", acc), ("fine", aff), ("schur", schur)
    ]}
    tolerance = 64 * EPS * max(1., *conditions.values())
    error = relative(schur_recovered - direct, direct)
    closure_defect = trunc - coarse - np.linalg.solve(acc, net)
    closure_error = relative(closure_defect, trunc - coarse)
    closure_scaled_error = norm(closure_defect) / (norm(trunc) + norm(coarse))
    current = model["Jd"] + model["N"] @ direct
    state = residual_summary(model, chi, 0., current)
    return dict(
        aperture=aperture, contrast=contrast, point=point, coarse_dimension=m,
        schur_direct_relative_error=error, trunc_coarse_error=relative(trunc - coarse, coarse),
        trunc_coarse_abs_error=norm(trunc - coarse), exact_coarse_norm=norm(coarse),
        feedback_norm=float(np.linalg.norm(feedback, 2)), source_norm=norm(source),
        net_closure_norm=norm(net), closure_identity_relative_error=closure_error,
        closure_identity_scaled_error=closure_scaled_error,
        minimum_singular_values={key: float(np.linalg.svd(value, compute_uv=False)[-1]) for key, value in [
            ("full", a), ("coarse", acc), ("fine", aff), ("schur", schur)
        ]},
        conditions=conditions, condition_aware_threshold=tolerance, original_state_solution=state,
        pass_identity=max(
            error, closure_scaled_error, state["weak_state_norm_per_current"],
            state["forward_residual_identity_error_per_data"], state["state_pythagorean_absolute_scaled_error"],
        ) <= tolerance,
    )


def full_ls_audit(model, aperture, contrast, chi, point, beta):
    g, s, b, y, n, jd = (model[key] for key in ("GD", "GS", "B", "Y", "N", "Jd"))
    material = chi / (1. + beta * chi)
    a = np.eye(len(chi)) - material[:, None] * (g + beta * np.eye(len(chi)))
    d = np.vstack([s @ n, a @ n])
    rhs = np.vstack([y - s @ jd, material[:, None] * b - a @ jd])
    _, u = eigh(model["Lweak"])
    m = u.shape[0] // 2
    dc, df = d @ u[:, :m], d @ u[:, m:]
    q, r = qr(df, mode="economic")
    project_orthogonal = lambda values: values - q @ (q.conj().T @ values)
    reduced = project_orthogonal(dc)
    zc, _, rank_reduced, _ = lstsq(reduced, project_orthogonal(rhs), lapack_driver="gelsd")
    zf = solve_triangular(r, q.conj().T @ (rhs - dc @ zc))
    recovered = u @ np.vstack([zc, zf])
    direct, _, rank_direct, _ = lstsq(d, rhs, lapack_driver="gelsd")
    rank_fine = int(np.linalg.matrix_rank(r))
    conditions = {key: float(np.linalg.cond(value)) for key, value in [
        ("direct", d), ("reduced", reduced), ("fine", df)
    ]}
    tolerance = 64 * EPS * max(1., *conditions.values())
    error = relative(recovered - direct, direct)
    stationarity = norm(d.conj().T @ (d @ recovered - rhs)) / (
        np.linalg.norm(d, 2) * (norm(d @ recovered) + norm(rhs))
    )
    state = residual_summary(model, chi, beta, jd + n @ recovered)
    direct_state = residual_summary(model, chi, beta, jd + n @ direct)
    objective_error = abs(state["full_objective"] - direct_state["full_objective"]) / max(1., direct_state["full_objective"])
    return dict(
        aperture=aperture, contrast=contrast, point=point, beta=beta, coarse_dimension=m,
        ranks={"direct": rank_direct, "reduced": rank_reduced, "fine": rank_fine},
        conditions=conditions, condition_aware_threshold=tolerance,
        qr_vs_direct_relative_error=error, objective_difference_scaled=objective_error,
        stationarity_scaled=stationarity, solution=state, direct_solution=direct_state,
        pass_identity=rank_direct == d.shape[1] and rank_reduced == m and rank_fine == df.shape[1]
        and max(
            error, stationarity, objective_error,
            state["forward_residual_identity_error_per_data"], state["state_pythagorean_absolute_scaled_error"],
        ) <= tolerance,
    )


def feasible_direction_check(model, material, current, direction, hessian, stencil):
    vector = kt.realvec(material, current)
    direction = direction / norm(direction)
    analytic = float(direction @ hessian @ direction)
    nrows, nsources = current.shape
    dm, dj = kt.unvec(direction, nrows, nsources)
    gt = model["GD"] + np.eye(nrows)
    de = gt @ dj
    e = model["B"] + gt @ current
    state = current - material[:, None] * e
    dstate = dj - material[:, None] * de - dm[:, None] * e
    directional_formula = (
        norm(model["GS"] @ dj) ** 2 + norm(dstate) ** 2
        - 2 * np.real(np.vdot(state, dm[:, None] * de))
    )
    weights = {"centered": [(-1, 1.), (0, -2.), (1, 1.)], "one_sided": [(0, 2.), (1, -5.), (2, 4.), (3, -1.)]}
    rows = []
    for h in (1e-3, 5e-4, 2.5e-4):
        points = [(vector + offset * h * direction, weight) for offset, weight in weights[stencil]]
        material_min = min(point[:nrows].min() for point, _ in points)
        material_max = max(point[:nrows].max() for point, _ in points)
        assert material_min >= 0. and material_max <= 20. / 21.
        fd = sum(weight * kt.objective(point, model) for point, weight in points) / h**2
        rows.append(dict(h=h, finite_difference=fd, min_R=material_min, max_R=material_max,
                         scaled_error=abs(fd - analytic) / max(1., abs(analytic))))
    formula_error = abs(directional_formula - analytic) / max(1., abs(analytic))
    return dict(stencil=stencil, analytic=analytic, independent_direction_formula=directional_formula,
                scaled_formula_error=formula_error, finite_differences=rows,
                pass_fd=min(row["scaled_error"] for row in rows) < 3e-6 and formula_error < 1e-12)


def hessian_audit(model, aperture, contrast):
    current = model["Jd"]
    nrows, nsources = current.shape
    complex_current_map = np.kron(np.eye(nsources), model["N"])
    real_current_map = np.block([
        [complex_current_map.real, -complex_current_map.imag],
        [complex_current_map.imag, complex_current_map.real],
    ])
    restricted = block_diag(np.eye(nrows), real_current_map)
    results = []
    for point, chi in [("uniform_interior", np.full(nrows, .5)), ("truth_material_boundary", model["chi"])]:
        material = chi / (1. + chi)
        hessian, _, _ = kt.exact_hessian(material, current, model)
        minimum_full, vec_full = eigh(hessian, subset_by_index=(0, 0))
        minimum_restricted, vec_restricted = eigh(restricted.T @ hessian @ restricted, subset_by_index=(0, 0))
        checks = []
        for label, transform, eigenvector in [
            ("full", np.eye(hessian.shape[0]), vec_full[:, 0]),
            ("som_restricted", restricted, vec_restricted[:, 0]),
        ]:
            directions = [(f"random_{i + 1}", transform @ RNG.standard_normal(transform.shape[1])) for i in range(3)]
            if point == "uniform_interior":
                directions.append(("minimum_eigenvector", transform @ eigenvector))
            for key, direction in directions:
                stencil = "centered"
                if point == "truth_material_boundary":
                    # Moving forward in free directions and inward at active lower faces.
                    direction[:nrows][material == 0.] = np.abs(direction[:nrows][material == 0.])
                    stencil = "one_sided"
                checks.append(dict(space=label, direction=key, **feasible_direction_check(
                    model, material, current, direction, hessian, stencil
                )))
        results.append(dict(
            aperture=aperture, contrast=contrast, point=point, minimum_full=minimum_full[0],
            minimum_som_restricted=minimum_restricted[0], directional_checks=checks,
            pass_fd=all(check["pass_fd"] for check in checks),
        ))
    return results


def forward_discretization():
    results = []
    for grid in (6, 8, 10):
        kt.NGRID = grid
        h = 1. / grid
        k = 2 * np.pi
        radius = h / np.sqrt(np.pi)
        # Independently integrate the analytic outgoing kernel over its disk cell.
        def polar_integrand(r):
            return (0.5j * np.pi * k * k) * r * hankel1(0, k * r)
        self_value = (
            quad(lambda r: polar_integrand(r).real, 0., radius, epsabs=1e-13)[0]
            + 1j * quad(lambda r: polar_integrand(r).imag, 0., radius, epsabs=1e-13)[0]
        )
        for aperture in ("full", "half"):
            for contrast in (1., 5., 10.):
                model = kt.physical_model(aperture, contrast)
                gd, gs, coords, b, chi, current, y = (model[key] for key in ("GD", "GS", "pts", "B", "chi", "J", "Y"))
                theta = np.arange(12) * np.pi / 6 if aperture == "full" else (np.arange(12) / 11. - .5) * np.pi
                receiver = 1.5 * np.exp(1j * theta)
                z = coords[:, 0] + 1j * coords[:, 1]
                independent_rec = (0.25j * (k * h)**2) * hankel1(0, k * np.abs(receiver[:, None] - z[None, :]))
                independent_b = np.exp(1j * k * np.column_stack([coords[:, 0], coords[:, 1], -coords[:, 0], -coords[:, 1]]))
                dd = np.abs(z[:, None] - z[None, :])
                off_diag = ~np.eye(grid**2, dtype=bool)
                gd_off = (0.25j * (k * h)**2) * hankel1(0, k * dd[off_diag])
                checks = dict(
                    disk_self_error=relative(np.diag(gd) - self_value, np.full(grid**2, self_value)),
                    off_diagonal_error=relative(gd[off_diag] - gd_off, gd_off),
                    receiver_error=relative(gs - independent_rec, independent_rec),
                    incident_cardinal_phase_error=relative(b - independent_b, independent_b),
                    forward_state_error=relative(current - chi[:, None] * (b + gd @ current), current),
                    measurement_consistency=relative(y - independent_rec @ current, y),
                    reciprocity_symmetry_error=relative(gd - gd.T, gd),
                )
                results.append(dict(
                    grid=grid, aperture=aperture, contrast=contrast, side_wavelengths=1., k0=k,
                    receiver_radius_wavelengths=1.5, material_cell_count=int(np.count_nonzero(chi)),
                    material_area_wavelength_squared=np.count_nonzero(chi) * h**2,
                    physical_support_bounds=[-.235, .305, -.295, .245],
                    y=y, **checks, pass_discretization=max(checks.values()) < 5e-12
                ))
    kt.NGRID = 6
    for row in results:
        fine = next(r for r in results if r["grid"] == 10 and r["aperture"] == row["aperture"] and r["contrast"] == row["contrast"])
        row["receiver_difference_vs_grid10"] = relative(row["y"] - fine["y"], fine["y"])
    for row in results:
        del row["y"]
    return results


def main():
    comparisons = compare_tables()
    weak, weak_current, ls, hessian = [], [], [], []
    for aperture in ("full", "half"):
        for contrast in (1, 5, 10):
            with np.load(ARCHIVE / f"physical_model_{aperture}_{contrast}.npz") as data:
                model = dict(data)
            for point, chi in [("truth_material", model["chi"]), ("uniform_interior", np.full_like(model["chi"], .5))]:
                rows = weak if point == "truth_material" else weak_current
                rows.append(weak_state_audit(model, aperture, contrast, chi, point))
                for beta in (0., 1.):
                    ls.append(full_ls_audit(model, aperture, contrast, chi, point, beta))
            hessian.extend(hessian_audit(model, aperture, contrast))
    physics = forward_discretization()
    state_v_ls = []
    for row in weak + weak_current:
        ls_row = next(r for r in ls if r["aperture"] == row["aperture"] and r["contrast"] == row["contrast"] and r["point"] == row["point"] and r["beta"] == 0.)
        w, l = row["original_state_solution"], ls_row["solution"]
        truth = row["point"] == "truth_material"
        is_fact = (
            max(w["full_state_norm_per_current"], l["full_state_norm_per_current"],
                w["receiver_relative_residual"], l["receiver_relative_residual"]) <= row["condition_aware_threshold"]
            if truth else w["full_objective"] > l["full_objective"]
            and w["bright_state_norm_per_current"] > 1000 * w["weak_state_norm_per_current"]
        )
        state_v_ls.append(dict(
            aperture=row["aperture"], contrast=row["contrast"], point=row["point"],
            weak_state_full_objective=w["full_objective"], full_ls_objective=l["full_objective"],
            fractional_objective_reduction=None if truth else (w["full_objective"] - l["full_objective"]) / w["full_objective"],
            weak_state_bright_residual=w["bright_state_norm_per_current"],
            weak_state_weak_residual=w["weak_state_norm_per_current"],
            full_ls_bright_residual=l["bright_state_norm_per_current"],
            full_ls_weak_residual=l["weak_state_norm_per_current"],
            pass_distinction=is_fact,
        ))
    target_h = {1: (-.125194, .005039), 5: (-1.213138, -.902462), 10: (-.924810, -.746060)}
    target_coarse = {("full", 1): (.0506, .02463), ("full", 5): (8.1736, 1.48093),
                     ("full", 10): (1.3019, 20.98838), ("half", 1): (.0722, .04590),
                     ("half", 5): (1.4561, 2.18011), ("half", 10): (1.8224, 12.13263)}
    hessian_memo_error = max(
        abs(row[key] - target_h[row["contrast"]][index])
        for row in hessian if row["aperture"] == "half" and row["point"] == "uniform_interior"
        for index, key in enumerate(("minimum_full", "minimum_som_restricted"))
    )
    coarse_memo_error = max(
        abs(row[key] - target_coarse[(row["aperture"], row["contrast"])][index])
        for row in weak for index, key in enumerate(("trunc_coarse_error", "feedback_norm"))
    )
    categories = dict(
        memo_supplements=hessian_memo_error <= 5.1e-7 and coarse_memo_error <= 5.1e-5,
        archive_replay=all(row["pass_replay"] for row in comparisons.values()),
        weak_state_schur=all(row["pass_identity"] for row in weak + weak_current),
        complete_ls_qr=all(row["pass_identity"] for row in ls),
        normalized_state_distinctions=all(row["pass_distinction"] for row in state_v_ls),
        feasible_hessian_directions=all(row["pass_fd"] for row in hessian),
        forward_discretization=all(row["pass_discretization"] for row in physics),
    )
    result = dict(
        pass_all=all(categories.values()), categories=categories,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform()),
        memo_supplements=dict(max_hessian_rounding_error=hessian_memo_error, max_schur_rounding_error=coarse_memo_error),
        archive_replay=comparisons, weak_state_schur=weak, weak_state_schur_uniform=weak_current, complete_ls_qr=ls,
        normalized_state_distinctions=state_v_ls, feasible_hessian_directions=hessian,
        forward_discretization=physics,
    )
    (ROOT / "RESULTS.json").write_text(json.dumps(result, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n")
    print(json.dumps(categories, indent=2))
    return 0 if result["pass_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
