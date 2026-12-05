"""Replay archived 3D PEC cavity waves with opt-in fit and offline score stages."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter, process_time
import sys

for option in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[option] = "1"

import numpy as np
from scipy import linalg as la, optimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = HERE.parents[1] / "port_maxwell_vector_20261206"
sys.path.insert(0, str(ARCHIVE))
import pilot_vec_cavity as p

DATA = ARCHIVE / "pilot_data"
OUT = ROOT / ".artifacts" / HERE.parent.name / "vector3d"
FRONTS = ("no_feedback", "full", "point")
BACKENDS = ("analytic_trf", "powell")
START = np.array([0.55, 0.15])
LOW = np.array([0.04, -1.15])
HIGH = np.array([1.80, 1.15])
DIAGONAL = np.diag(p.DIAGONAL_CONTRAST)
XY = p.TRANSVERSE_COUPLING
LAYOUTS = {item.name: item for item in (*p.POLAR_LAYOUTS, *p.FEEDBACK_LAYOUTS)}
PORTS = 6
I6 = np.eye(PORTS)


def relative(a, b):
    return float(la.norm(a) / max(la.norm(b), 1e-14))


def write_json(file, data):
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def params_to_chi(theta):
    scale, cross = theta
    return scale * (DIAGONAL + cross * XY)


def local_law(model, chi):
    return (-1j * p.OMEGA * model.occupancy[:, None, None]) * chi


def block_left(tensor, matrix):
    return np.einsum("ijk,ikm->ijm", tensor, matrix.reshape(len(tensor), 3, -1)).reshape(matrix.shape)


def open_state(model, chi, drive, counts):
    state = local_law(model, chi)
    mat = model.identity - block_left(state, model.green)
    counts["dense_assembly_count"] += 1
    counts["material_lu_count"] += 1
    factors = la.lu_factor(mat, check_finite=False)
    current = la.lu_solve(factors, block_left(state, drive), check_finite=False)
    counts["dense_solve_rhs"] += drive.shape[1]
    electric = drive + model.green @ current
    counts["G_dense_mvp_rhs"] += current.shape[1]
    dz = -model.voxel * (drive.T @ current)
    physical_error = relative(current - block_left(state, electric), current)
    return dz, electric, physical_error


def wave_map(dz, background, ref, front):
    ub = la.inv(background, check_finite=False)
    wave_b = 2 * la.inv(I6 + ref * ub, check_finite=False) - I6
    if front == "no_feedback":
        u = ub - ub @ dz @ ub
        post = ub
    else:
        u = la.inv(background + dz, check_finite=False)
        post = u
    h = la.inv(I6 + ref * u, check_finite=False)
    return 2 * h - I6 - wave_b, h, post


def wave_derivative(model, fields, h, post, ref, derivative):
    dz = -model.voxel * fields.T @ block_left(local_law(model, derivative), fields)
    return 2 * ref * h @ post @ dz @ post @ h


def direct_state(model, chi, background, ref, counts):
    drive = model.finite
    ub = la.inv(background, check_finite=False)
    gv = model.green + model.voxel * (drive @ ub @ drive.T)
    drive_v = drive @ ub
    law = local_law(model, chi)
    mat = model.identity - block_left(law, gv)
    counts["dense_loaded_assembly_count"] += 1
    counts["material_lu_count"] += 1
    factors = la.lu_factor(mat, check_finite=False)
    current = la.lu_solve(factors, block_left(law, drive_v), check_finite=False)
    counts["dense_solve_rhs"] += current.shape[1]
    ev = drive_v + model.green @ current + model.voxel * (drive_v @ (drive.T @ current))
    counts["G_dense_mvp_rhs"] += current.shape[1]
    closure = relative(current - block_left(law, ev), current)
    delta_u = model.voxel * drive_v.T @ current
    wave = p.raw_wave(ub + delta_u, ref) - p.raw_wave(ub, ref)
    return wave, closure, current


def optimize_case(model, contract, background, observed_fit, mask, front, backend):
    ref, sigma = (contract[key] for key in ("reference_impedance", "sigma_complex"))
    drive = model.point if front == "point" else model.finite
    counts = Counter(G_dense_mvp_rhs=0, G_adjoint_mvp_rhs=0, G_fft_mvp_rhs=0)
    trace = []
    cache = {}
    best = np.inf
    wall, cpu = perf_counter(), process_time()

    def residual(theta):
        nonlocal best
        if cache and np.array_equal(theta, cache["theta"]):
            return cache["residual"]
        dz, electric, closure = open_state(model, params_to_chi(theta), drive, counts)
        wave, h, post = wave_map(dz, background, ref, front)
        z = (wave[mask] - observed_fit) / sigma
        r = np.r_[z.real, z.imag]
        score = float(np.mean(abs(z)**2))
        new_best = score < best
        if new_best:
            best = score
        trace.append(dict(theta=theta.tolist(), training_noise_rms=score**.5,
                          best_so_far=bool(new_best), constitutive_residual=closure,
                          loop_norm=float(la.norm(la.solve(background, dz), 2)),
                          cost=dict(counts), wall_s=perf_counter()-wall, cpu_s=process_time()-cpu))
        cache.update(theta=theta.copy(), residual=r, wave=wave, fields=electric, h=h, post=post)
        return r

    def jacobian(theta):
        residual(theta)
        e, h, post = (cache[key] for key in ("fields", "h", "post"))
        derivatives = (DIAGONAL + theta[1] * XY, theta[0] * XY)
        columns = []
        for derivative in derivatives:
            d_wave = wave_derivative(model, e, h, post, ref, derivative)
            values = d_wave[mask] / sigma
            columns.append(np.r_[values.real, values.imag])
        counts["analytic_jacobian_count"] += 1
        return np.column_stack(columns)

    if backend == "analytic_trf":
        result = optimize.least_squares(
            residual, START, jac=jacobian, bounds=(LOW, HIGH), method="trf",
            ftol=1e-9, gtol=1e-8, xtol=1e-9, max_nfev=75,
        )
    else:
        def scalar_objective(theta):
            r = residual(theta)
            return float(r @ r)

        result = optimize.minimize(
            scalar_objective, START, method="Powell", bounds=optimize.Bounds(LOW, HIGH),
            options=dict(maxfev=180, xtol=2e-6, ftol=1e-8),
        )
    residual(result.x)
    objective = relative(cache["residual"], np.ones(mask.sum()))
    best_index = min(range(len(trace)), key=lambda i: trace[i]["training_noise_rms"])
    if abs(objective - trace[best_index]["training_noise_rms"]) > 2e-8 * (1 + objective):
        raise ArithmeticError("Optimizer endpoint diverges from the best evaluated training point")
    return dict(theta=result.x.tolist(), training_noise_rms=objective, trace=trace,
                stop=str(result.message), converged=bool(result.success), cost=dict(counts),
                wall_s=perf_counter()-wall, cpu_s=process_time()-cpu), cache["wave"].copy()


def fit(args):
    contracts = json.loads((DATA / "cavity_contract.json").read_text())["records"]
    source = np.load(DATA / "cavity_inputs.npz")
    fit_mask = source["fit_mask"]
    box = p.make_box(p.SpectralBox, args.ppw)
    all_rows, states, setups = [], {}, {}
    for tag, layout in LAYOUTS.items():
        start = (perf_counter(), process_time())
        model = p.assemble(box, layout, point_fit=True)
        setups[tag] = dict(model.diagnostics, wall_s=perf_counter()-start[0],
                           cpu_s=process_time()-start[1],
                           background_fft_G_rhs_finite=6, point_fit_extra_fft_G_rhs=6,
                           restricted_dense_green_assemblies=1)
        for index, contract in enumerate(contracts):
            if contract["layout"] != tag:
                continue
            oid = contract["observation_id"]
            if oid != source["ids"][index]:
                raise RuntimeError("Observation identifiers disagree")
            known_z = source["empty_z"][index]
            y_fit = source["wave_observed"][index][fit_mask]
            rows = {}
            for front in FRONTS:
                for backend in BACKENDS:
                    arm = f"{front}__{backend}"
                    fitted, wave = optimize_case(model, contract, known_z, y_fit, fit_mask, front, backend)
                    rows[arm] = fitted
                    states[f"{oid}__{arm}"] = wave
            all_rows.append(dict(contract=contract, arms=rows))
            print(oid, " ".join(f"{name}={row['training_noise_rms']:.2f}/"
                                f"{row['cost']['material_lu_count']}"
                                for name, row in rows.items()), flush=True)
        del model
    np.savez_compressed(args.out / "sealed_native_waves.npz", **states)
    write_json(args.out / "sealed_fit.json", dict(records=all_rows, setup=setups, ppw=args.ppw,
                                                start=START.tolist(), bounds=[LOW.tolist(), HIGH.tolist()],
                                                arm_names=list(all_rows[0]["arms"])))


def held_metrics(wave, ref, sigma, masks):
    out = {}
    for name, mask in masks.items():
        err = wave[mask] - ref[mask]
        out[name] = dict(relative_l2=relative(err, ref[mask]),
                         noise_rms=float(la.norm(err) / (np.sqrt(mask.sum()) * sigma)))
    return out


def prefix_indices(trace):
    good = [i for i, row in enumerate(trace) if row["best_so_far"]]
    # Include fixed-cost prefixes up to the cap, then the best consumed result.
    marks = [0]
    for limit in (2, 4, 8, 16, 32, 64, 128):
        options = [j for j in good if trace[j]["cost"]["material_lu_count"] <= limit]
        if options:
            marks.append(options[-1])
    return sorted(set(marks + good[-1:]))


def direct_reuse(model, chi, z, zref):
    # Fixed material, same known positive additive series resistance on all ports.
    weights = np.array([0., .05, .15, .30, .60, 1.20])
    loads = z[None] + (zref * weights)[:, None, None] * I6
    ds, sc = Counter(), Counter()
    wall, cpu = perf_counter(), process_time()
    direct = [direct_state(model, chi, zz, zref, ds)[0] for zz in loads]
    direct_cost = dict(ds, wall_s=perf_counter()-wall, cpu_s=process_time()-cpu)
    wall, cpu = perf_counter(), process_time()
    dz = open_state(model, chi, model.finite, sc)[0]
    schur = [wave_map(dz, zz, zref, "full")[0] for zz in loads]
    schur_cost = dict(sc, port_sized_updates=len(loads), wall_s=perf_counter()-wall,
                      cpu_s=process_time()-cpu)
    return dict(additive_series_over_reference=weights.tolist(), direct=direct_cost, schur=schur_cost,
                max_relative_wave_discrepancy=max(relative(a-b, a) for a, b in zip(direct, schur)))


def derivative_audit(model, bg, ref):
    counts, errors = Counter(), {}
    for front in FRONTS:
        drive = model.point if front == "point" else model.finite
        dz, fields, _ = open_state(model, params_to_chi(START), drive, counts)
        _, h, post = wave_map(dz, bg, ref, front)
        errors[front] = []
        for coordinate, derivative in enumerate((DIAGONAL + START[1] * XY, START[0] * XY)):
            offset = 1e-5 * np.eye(2)[coordinate]
            w1, w2 = [
                wave_map(open_state(model, params_to_chi(theta), drive, counts)[0], bg, ref, front)[0]
                for theta in (START + offset, START - offset)
            ]
            numerical = (w1 - w2) / (2e-5)
            analytic = wave_derivative(model, fields, h, post, ref, derivative)
            errors[front].append(relative(analytic - numerical, numerical))
    return dict(relative_to_centered_difference=errors, perturbation=1e-5, cost=dict(counts))


def score(args):
    frozen = json.loads((args.out / "sealed_fit.json").read_text())
    native = np.load(args.out / "sealed_native_waves.npz")
    source = np.load(DATA / "cavity_inputs.npz")
    offline = json.loads((DATA / "cavity_offline.json").read_text())["records"]
    scoring = np.load(DATA / "cavity_scoring.npz")
    assert np.array_equal(source["ids"], scoring["ids"])
    by_id = {key: i for i, key in enumerate(source["ids"])}
    masks = dict(fit=source["fit_mask"], held=source["holdout_mask"],
                 held_both=source["double_holdout_mask"])
    box = p.make_box(p.SpectralBox, frozen["ppw"])
    assessed, arrays, reuse_trials, derivative_checks = [], {}, [], {}
    for tag, layout in LAYOUTS.items():
        model = p.assemble(box, layout, point_fit=True)
        for record in frozen["records"]:
            contract = record["contract"]
            if contract["layout"] != tag:
                continue
            oid = contract["observation_id"]
            index = by_id[oid]
            truth_data = offline[index]
            assert truth_data["observation_id"] == oid
            y_ideal, bg = scoring["wave"][index], source["empty_z"][index]
            ref, sigma = contract["reference_impedance"], contract["sigma_complex"]
            if tag not in derivative_checks:
                derivative_checks[tag] = derivative_audit(model, bg, ref)
            true_theta = [truth_data["scale"], truth_data["anisotropy"]]
            true_chi = params_to_chi(true_theta)
            oracle_cost = Counter()
            coarse_truth_wave, coarse_truth_residual, _ = direct_state(
                model, true_chi, bg, ref, oracle_cost,
            )
            rows = {}
            arrays[f"{oid}__truth_chi"] = true_chi
            arrays[f"{oid}__clean_reference"] = y_ideal
            arrays[f"{oid}__cells"] = model.indices
            arrays[f"{oid}__occupancy"] = model.occupancy
            for arm, answer in record["arms"].items():
                path = []
                wall, cpu = perf_counter(), process_time()
                audit_counts = Counter(G_adjoint_mvp_rhs=0, G_fft_mvp_rhs=0)
                for i in prefix_indices(answer["trace"]):
                    event = answer["trace"][i]
                    chi = params_to_chi(event["theta"])
                    exact_wave, direct_error, _ = direct_state(model, chi, bg, ref, audit_counts)
                    path.append(dict(
                        index=i, theta=event["theta"], online_wall_s=event["wall_s"],
                        online_cost=event["cost"], training_noise_rms=event["training_noise_rms"],
                        audit_held=held_metrics(exact_wave, y_ideal, sigma, masks)["held"],
                        audit_dense_constitutive_residual=direct_error,
                        material_relative_l2=relative(chi - true_chi, true_chi),
                    ))
                chi = params_to_chi(answer["theta"])
                exact_wave, direct_error, _ = direct_state(model, chi, bg, ref, audit_counts)
                wave = native[f"{oid}__{arm}"]
                arrays[f"{oid}__{arm}__audit_wave"] = exact_wave
                arrays[f"{oid}__{arm}__chi"] = chi
                arrays[f"{oid}__{arm}__chi_cell"] = model.occupancy[:, None, None] * chi
                rows[arm] = dict(
                    theta=answer["theta"], wall_s=answer["wall_s"], cpu_s=answer["cpu_s"],
                    cost=answer["cost"], training_noise_rms=answer["training_noise_rms"],
                    stop=answer["stop"], converged=answer["converged"],
                    material_relative_l2=relative(chi-true_chi, true_chi),
                    diagonal_relative_l2=relative(np.diag(chi-true_chi), np.diag(true_chi)),
                    symmetric_xy_absolute_error=float(abs(chi[0, 1] - true_chi[0, 1])),
                    native_waves=held_metrics(wave, y_ideal, sigma, masks),
                    exact_loaded_waves=held_metrics(exact_wave, y_ideal, sigma, masks),
                    exact_loaded_constitutive_residual=direct_error,
                    audit_path=path, audit_cost=dict(audit_counts, wall_s=perf_counter()-wall,
                                                     cpu_s=process_time()-cpu),
                )
            if tag in ("close_tuned", "close_damped", "parity_sheet") and not any(
                r["layout"] == tag for r in reuse_trials
            ):
                material = params_to_chi(record["arms"]["full__analytic_trf"]["theta"])
                reuse_trials.append(dict(observation_id=oid, layout=tag,
                                         **direct_reuse(model, material, bg, ref)))
            assessed.append(dict(
                contract=contract, truth_theta=true_theta, arms=rows,
                reference_32_to_40=held_metrics(scoring["check_wave"][index], y_ideal, sigma, masks),
                at_true_material_24_to_40=held_metrics(coarse_truth_wave, y_ideal, sigma, masks),
                coarse_truth_constitutive_residual=coarse_truth_residual,
                saved_true_feedback_omission=held_metrics(scoring["wave_dropped_feedback"][index],
                                                          y_ideal, sigma, masks),
            ))
        del model
    np.savez_compressed(args.out / "scored_reconstruction_arrays.npz", **arrays)
    write_json(args.out / "results_vector3d.json", dict(
        records=assessed, schur_reuse=reuse_trials, setups=frozen["setup"],
        derivative_audits=derivative_checks,
        solver_ppw=frozen["ppw"], cpu_thread_count=1, historical_refinement_ppw=[32, 40, 48],
        counters="One RHS of an explicit G matrix multiply is one dense G MVP. Dense LU and solve RHS are separate; G^H and iterative FFT MVP not used during fit. Setup FFT RHS are shown separately.",
        score_input="unseen-source/receiver archived clean independent Yee data; all candidate rerenders solve the same full voltage-constrained 24 PPW original physics",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--ppw", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        fit(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
