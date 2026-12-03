"""Audit archived learning predictions with explicit complex residual components."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import svd
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PM = HERE.parents[1]
W3 = PM / "w3_learning_graft"
LR = PM / "report_revision" / "learning"
sys.path[:0] = [str(W3), str(LR)]
from port_maxwell_reference import LFT
from run_learning_review import perturbed_fixture
from w3_calibration import _cayley, _patterns, _series, _swap, fit_native_background, make_measurement
from w3_evaluate import material_metrics
from w3_physics import (FAMILIES, FIT, HELD, SIDE, XMAX, Fixture, RawForward, RawObjective,
                        each_material, matrix_noise_rms, noise_limit, refine)

ARCHIVE = EXISTING = MODELS = OBJECTS = None
THREADS = None
SEED = 20261203
SIGMA = 2.e-4
FIT_LEVEL, HELD_LEVEL = noise_limit(len(FIT)), noise_limit(len(HELD))
NAMES = ("noise", "discretization", "target_time_change", "background_map_estimation",
         "material_initial", "material_after_30", "material_after_120")
PORTS = {"fit": FIT, "held": HELD}


def init_worker():
    global ARCHIVE, EXISTING, MODELS, OBJECTS, THREADS
    THREADS = threadpool_limits(limits=1)
    with np.load(W3 / "ood_reconstructions.npz", allow_pickle=False) as data:
        ARCHIVE = {k:data[k] for k in data.files}
    EXISTING = {r["observation_id"]:r for r in json.loads(
        (HERE / "ws3_learning_gate_budget.json").read_text())["per_observation"]}
    MODELS = {"coarse": Fixture(SIDE), "fine": Fixture(2*SIDE),
              **{f"host_{pct}": perturbed_fixture(pct/100.) for pct in (1, 5, 10)}}
    OBJECTS = {m.object_id:m for family in FAMILIES for m in each_material(SEED, "ood_test", family, 12)}


def assert_agreement(value, ref, errors, name, tol=1e-10):
    err = float(np.max(np.abs(value-ref)))
    errors[name] = max(err, errors.get(name, 0.))
    if err > tol:
        raise ValueError(f"{name} differed from archived values by {err:.3g}.")


def nominal_wave(impedance):
    return LFT(_cayley(len(impedance))).apply(impedance)


def target_time_lft(measurement, reference_z):
    truth = measurement.truth
    n = len(reference_z)
    anchor = np.linalg.inv(reference_z) + truth["common_off"] + truth["target_extra_off"]
    return truth["target_instrument_map"] @ _swap(n) @ _series(anchor)


def real_vector(m):
    top = m[np.triu_indices(len(m))]
    return np.concatenate((top.real, top.imag))


def format_norm(m):
    return matrix_noise_rms(m, SIGMA)


class BothPortGroups:
    """Truth-assisted, two-group diagnostic. Excluded from estimate selection."""

    def __init__(self, first, second):
        self.objectives = (first, second)
        self.ports = np.arange(len(first.ports)+len(second.ports))

    def eval(self, x, want_jacobian=False):
        states = [obj.eval(x, want_jacobian=want_jacobian) for obj in self.objectives]
        raw = tuple(fwd.raw for fwd, _, _ in states)
        jac = np.vstack([fwd.jacobian for fwd, _, _ in states]) if want_jacobian else None
        margin = min(fwd.denominator_margin for fwd, _, _ in states)
        return RawForward(raw, jac, margin), tuple(states), None

    def jacobian(self, states, raw, _):
        return np.vstack([obj.jacobian(e, w, r) for obj, w, (_,e,r)
                          in zip(self.objectives, raw, states, strict=True)])

    def residual(self, raw):
        return np.concatenate([obj.residual(w) for obj,w in zip(self.objectives, raw, strict=True)])


def run_both_reference(chi, first, second):
    objective = BothPortGroups(first, second)
    fwd, _, _ = objective.eval(chi, want_jacobian=True)
    jac = fwd.jacobian
    rhs = -objective.residual(fwd.raw)
    # Area-average map is feasible. The linearized approximation has a
    # declared, small box around that map, followed by an exact state evaluation.
    radius = .10
    lower = np.maximum(-chi, -radius)
    upper = np.minimum(XMAX-chi, radius)
    solved = lsq_linear(jac, rhs, bounds=(lower, upper), method="bvls", tol=1e-10, max_iter=160)
    dual_vec = solved.fun
    gradient = jac.T @ dual_vec
    primal_sq = float(dual_vec @ dual_vec)
    quadratic_dual = float(-.5*primal_sq-rhs @ dual_vec
                           + np.minimum(lower*gradient,upper*gradient).sum())
    dual_sigma = np.sqrt(max(2.*quadratic_dual,0.)/46.)/SIGMA
    x_lin = np.clip(chi+solved.x, 0., XMAX)
    w_lin = objective.eval(x_lin)[0].raw
    x_end, _, w_end, trace, work = refine(chi, objective, 120)
    values = {
        "linear_box_achieved_joint_sigma": float(np.sqrt(primal_sq/46.)/SIGMA),
        "linear_box_dual_lower_joint_sigma": float(dual_sigma),
        "linear_box_dual_objective_gap": float(.5*primal_sq-quadratic_dual),
        "linear_box_fit_sigma": float(np.linalg.norm(solved.fun[:72])/(SIGMA*6)),
        "linear_box_held_sigma": float(np.linalg.norm(solved.fun[72:])/(SIGMA*np.sqrt(10))),
        "linear_box_solver_success": bool(solved.success), "linear_box_first_order_optimality": float(solved.optimality),
        "at_linear_box_point_exact_fit_sigma": format_norm(w_lin[0]-first.observed),
        "at_linear_box_point_exact_held_sigma": format_norm(w_lin[1]-second.observed),
        "joint_clean_fit_sigma": format_norm(w_end[0]-first.observed),
        "joint_clean_held_sigma": format_norm(w_end[1]-second.observed),
        "joint_clean_combined_sigma": float(np.sqrt(trace[-1]/46.)/SIGMA),
        "joint_clean_relative_l2": material_metrics(x_end.reshape(SIDE, SIDE), chi.reshape(SIDE, SIDE))["relative_l2"],
        "joint_clean_work": work,
    }
    return values, {"joint_clean_material": x_end, "joint_clean_wave_fit": w_end[0],
                    "joint_clean_wave_held": w_end[1], "local_linear_material":x_lin,
                    "local_linear_forward_fit":w_lin[0],"local_linear_forward_held":w_lin[1]}


def replay(index):
    a = ARCHIVE
    obs_id, object_id, condition, grid, family = [str(a[key][index]) for key in
        ("observation_id", "object_id", "condition", "discretization", "family")]
    archived = EXISTING[obs_id]
    obj = OBJECTS[object_id]
    match = grid == "matched"
    coarse, fine = MODELS["coarse"], MODELS["fine"]
    acquisition = coarse if match else fine
    chi = a["truth"][index].ravel()
    fine_chi = obj.raster(2*SIDE)
    area_average = fine_chi.reshape(SIDE,2,SIDE,2).mean(axis=(1,3)).ravel()
    checks = {}
    assert_agreement(chi, area_average, checks, "area_average", tol=1e-14)
    z_coarse, _ = coarse.solve(chi)
    z_reference = z_coarse if match else fine.solve(fine_chi)[0]
    l2 = list(a["method_names"]).index("L2_Native_5Plus1_Input")
    x0, x30 = a["x0"][index,l2].ravel(), a["refined"][index,l2].ravel()
    evals, reference_objectives, result, arrays = {}, {}, {}, {"material_reference":chi, "x0":x0, "x30":x30}
    if not match:
        arrays["fine_material_reference"] = fine_chi
    for direction, seed in (("fit", obj.hardware_seed), ("held", obj.hardware_seed+2**32)):
        ids = PORTS[direction]
        band = np.ix_(ids, ids)
        ref_zb = acquisition.zb(ids)
        fine_target_z = z_reference[band]
        measured = make_measurement(ref_zb, fine_target_z, seed, condition, SIGMA)
        raw = a[f"raw_target_{direction}"][index]
        clean = a[f"raw_target_{direction}_noise_free"][index]
        observed_bg = a[f"raw_background_{direction}"][index]
        assert_agreement(measured.raw_target_clean, clean, checks, f"{direction}_clean_raw", tol=1e-12)
        assert_agreement(measured.raw_target, raw, checks, f"{direction}_noisy_raw", tol=1e-12)
        assert_agreement(measured.raw_background, observed_bg, checks, f"{direction}_background_raw", tol=1e-12)
        estimated, _ = fit_native_background(_patterns(len(ids)), observed_bg)
        true_bg = measured.truth["ideal_native_map"]
        true_target = target_time_lft(measured, ref_zb)
        delta_coarse = np.linalg.inv(z_coarse[band]) - np.linalg.inv(coarse.zb(ids))
        delta_acquisition = np.linalg.inv(fine_target_z) - np.linalg.inv(ref_zb)
        predicted_ref = LFT(true_target).apply(delta_coarse)
        predicted_same = LFT(true_bg).apply(delta_coarse)
        predicted_est = LFT(estimated).apply(delta_coarse)
        assert_agreement(LFT(true_target).apply(delta_acquisition), clean, checks,
                         f"{direction}_target_time_identity", tol=1e-12)
        assert_agreement(format_norm(predicted_same-clean), archived["truth_coarse_truecal"][f"{direction}_clean_sigma"],
                         checks, f"{direction}_archived_reference", tol=1e-8)
        assert_agreement(format_norm(predicted_est-raw), archived["truth_coarse_estcal"][f"{direction}_noisy_sigma"],
                         checks, f"{direction}_archived_estimated_reference", tol=1e-8)
        ideal_coarse, ideal_acq = nominal_wave(z_coarse[band]), nominal_wave(fine_target_z)
        ideal_noise = raw-clean
        objective = RawObjective(coarse, ids, estimated, raw)
        refs = RawObjective(coarse, ids, true_bg, clean)
        w0, w30 = objective.eval(x0)[0].raw, objective.eval(x30)[0].raw
        assert_agreement(w0, a[f"raw_prediction_{direction}"][index,l2,0], checks, f"{direction}_network_wave")
        assert_agreement(w30, a[f"raw_prediction_{direction}"][index,l2,1], checks, f"{direction}_refined_wave")
        components = [clean-raw, predicted_ref-clean, predicted_same-predicted_ref,
                      predicted_est-predicted_same, w0-predicted_est, w30-predicted_est]
        assert_agreement(sum(components[:4])+components[4], w0-raw, checks, f"{direction}_x0_closure", tol=1e-12)
        assert_agreement(sum(components[:4])+components[5], w30-raw, checks, f"{direction}_x30_closure", tol=1e-12)
        arrays[direction+"_residual_components"] = np.array(components)
        arrays[direction+"_reference_waves"] = np.array([clean,raw,predicted_ref,predicted_same,predicted_est,w0,w30,
                                                         ideal_acq,ideal_coarse])
        result[direction] = dict(
            component_rms={k: format_norm(v) for k,v in zip(NAMES[:6],components,strict=True)},
            ideal_instrument_grid_discrepancy=format_norm(ideal_coarse-ideal_acq),
            ideal_instrument_with_paired_noise=format_norm(ideal_coarse-ideal_acq-ideal_noise),
            target_time_exact_reference_noisy=format_norm(predicted_ref-raw),
            shared_exact_reference_noisy=format_norm(predicted_same-raw),
            estimated_reference_noisy=format_norm(predicted_est-raw),
            network_noisy=format_norm(w0-raw), after_30_noisy=format_norm(w30-raw),
        )
        evals[direction], reference_objectives[direction] = objective, refs
    replay30, _, _, _, work30 = refine(x0, evals["fit"], 30)
    assert_agreement(replay30, x30, checks, "optimizer30_material")
    result["optimizer30_work"] = work30

    if condition in ("nominal","ood_shared"):
        x120, _, _, _, work120 = refine(x0, evals["fit"], 120)
        arrays["x120"] = x120
        result["optimizer120_work"] = work120
        for direction, obj_est in evals.items():
            w = obj_est.eval(x120)[0].raw
            comps = arrays[direction+"_residual_components"]
            pred_est = arrays[direction+"_reference_waves"][4]
            material = w-pred_est
            result[direction].update(after_120_noisy=format_norm(w-obj_est.observed))
            result[direction]["component_rms"]["material_after_120"] = format_norm(material)
            arrays[direction+"_residual_components"] = np.concatenate((comps, material[None]))
            assert_agreement(sum(comps[:4])+material,w-obj_est.observed,checks,f"{direction}_x120_closure",tol=1e-12)
            assert_agreement(format_norm(w-obj_est.observed),archived["refined120"][f"{direction}_sigma"],
                             checks,f"{direction}_archived_120",tol=1e-7)

    if match and condition == "nominal":
        jac_f = reference_objectives["fit"].eval(chi,want_jacobian=True)[0].jacobian
        jac_h = reference_objectives["held"].eval(chi,want_jacobian=True)[0].jacobian
        _, sf, vh = svd(jac_f, full_matrices=False, check_finite=False)
        rank = int(np.count_nonzero(sf > np.finfo(float).eps*max(jac_f.shape)*sf[0]))
        basis = vh[:rank].T
        h_null = jac_h-(jac_h@basis)@basis.T
        null_ratio = float(np.linalg.norm(h_null)/np.linalg.norm(jac_h))
        assert_agreement(null_ratio,archived["nullspace_analysis"]["J_held_fro_frac_exact_null"],
                         checks,"jacobian_null_projection",tol=1e-10)
        exact_x, _, _, _, exact_work = refine(x0, reference_objectives["fit"], 120)
        arrays["clean_known_map_120_material"] = exact_x
        result["local_sensitivity"] = dict(fit_numerical_rank=rank,fit_null_dim=len(chi)-rank,
                                          held_frobenius_null_ratio=null_ratio)
        result["clean_known_map_120_work"] = exact_work
        for direction, objective in reference_objectives.items():
            wave = objective.eval(exact_x)[0].raw
            arrays[direction+"_clean_known_map_120_wave"]=wave
            val = format_norm(wave-objective.observed)
            result[direction]["clean_known_map_120"] = val
            result[direction]["noisy_score_clean_known_map_120"] = format_norm(wave-evals[direction].observed)
            assert_agreement(val,archived["noisefree_truecal_control"][f"step120_{direction}_clean_sigma"],
                             checks,f"{direction}_clean_known_map_120",tol=1e-7)

    if match and condition == "nominal" and archived["bg_mismatch"] is not None:
        for direction, ids in PORTS.items():
            obj_ref = reference_objectives[direction]
            origin = obj_ref.eval(chi)[0].raw
            measured = make_measurement(coarse.zb(ids),z_coarse[np.ix_(ids,ids)],
                       obj.hardware_seed+(0 if direction=="fit" else 2**32),condition,SIGMA)
            bg_delta = []
            result[direction]["background_mismatch"] = {}
            for pct in (1,5,10):
                model = MODELS[f"host_{pct}"]
                field = RawObjective(model,ids,measured.truth["ideal_native_map"],obj_ref.observed)
                residual = field.eval(chi)[0].raw-origin
                bg_delta.append(residual)
                val = format_norm(residual)
                result[direction]["background_mismatch"][str(pct)] = val
                assert_agreement(val,archived["bg_mismatch"][f"plus_{pct}pct"][f"truth_pure_model_{direction}_sigma"],
                                 checks,f"{direction}_host_{pct}",tol=1e-8)
            arrays[direction+"_known_map_background_components"] = np.array(bg_delta)

    if not match:
        values, add_arrays = run_both_reference(chi, reference_objectives["fit"], reference_objectives["held"])
        result["offline_two_port_group_diagnostic"] = values
        arrays.update(add_arrays)

    result.update(observation=obs_id, object=object_id, family=family, condition=condition,
                  discretization=grid, replay_max_differences=checks, archive_index=int(index))
    return result, arrays


def summary(rows):
    data = {}
    standard_keys = ("target_time_exact_reference_noisy", "shared_exact_reference_noisy",
                     "estimated_reference_noisy", "network_noisy", "after_30_noisy", "after_120_noisy",
                     "ideal_instrument_grid_discrepancy","ideal_instrument_with_paired_noise",
                     "clean_known_map_120","noisy_score_clean_known_map_120")
    for name, selected in (
        ("nominal", [r for r in rows if r["discretization"]=="matched" and r["condition"]=="nominal"]),
        ("shared", [r for r in rows if r["condition"]=="ood_shared"]),
        ("target_only", [r for r in rows if r["condition"]=="ood_nonshared"]),
        ("cross_grid", [r for r in rows if r["discretization"]!="matched"]),
    ):
        data[name] = {"observations":len(selected)}
        for direction, threshold in (("fit",FIT_LEVEL),("held",HELD_LEVEL)):
            stats = {}
            for key in standard_keys:
                values = [r[direction][key] for r in selected if key in r[direction]]
                if values:
                    stats[key] = dict(median=float(np.median(values)),within_noise=int(sum(v<=threshold for v in values)),
                                      minimum=float(min(values)),maximum=float(max(values)))
            stats["component_medians"] = {k:float(np.median([r[direction]["component_rms"][k] for r in selected
                if k in r[direction]["component_rms"]])) for k in NAMES
                if any(k in r[direction]["component_rms"] for r in selected)}
            data[name][direction] = stats
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",default=2,type=int)
    cfg = parser.parse_args()
    with np.load(W3/"ood_reconstructions.npz",allow_pickle=False) as archive:
        indices = np.flatnonzero(archive["split"]=="ood_test")
    start = perf_counter()
    output = HERE/"learning_residual_arrays"
    output.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=cfg.workers,initializer=init_worker) as pool:
        for i,(row,arrays) in enumerate(pool.map(replay,indices),1):
            np.savez_compressed(output/f"{row['observation']}.npz",**arrays)
            rows.append(row)
            if i % 24 == 0 or i == len(indices):
                print(f"{i}/{len(indices)} replays complete in {perf_counter()-start:.1f} s",flush=True)
    report = dict(rows=rows, summary=summary(rows),stage_names=list(NAMES),fit_noise_scale=FIT_LEVEL,
                  held_noise_scale=HELD_LEVEL,sigma=SIGMA,wall_seconds=perf_counter()-start)
    (HERE/"ws3_learning_residual_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
