"""Task C (P0-3): Dissect Cross-Frequency Passivity Violation (nl05_double_small sigma_max=8.86,
2708.1% holdout error), audit passivity & LFT denominator margin across ALL 8 Table VIII cases
at 350 and transported 425 MHz, evaluate 3 principled legal remedies (Fixed GLS,
Passive-Constrained Physical-Terminal GLS + Passivity-Guarded Joint, Legal Two-Frequency
Background Calibration), and compute the exact 3-way holdout error decomposition."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ws1_common import (
    COARSE_SIDE, FREQUENCIES_HZ, N_PORTS, P04_DIR, SOLVERS, WS1_DIR,
    Budget, CompositeLink, PassiveGuardedAnchor, RawJointLikelihood,
    atomic_npz, dump_json, fit_initial, link_passivity_audit, make_coarse,
    read_npz, refit_five_backgrounds, refit_passive_constrained_gls,
    run_single_arm, score_arm, sym, w2,
)

REC_T8_DIR = WS1_DIR / "reconstructions_t8"
REC_C_DIR = WS1_DIR / "reconstructions_task_c"


def three_way_decomposition(
    scenario: int,
    chi: np.ndarray,
    fit_z: np.ndarray,
    fit_nom_z: np.ndarray,
    front_end: str,
    hold_link: CompositeLink,
    held: dict,
    offline: dict,
    hold_model,
) -> dict:
    """Exact telescoping 3-way decomposition of 425 MHz raw increment error:
      P0 = fine 96^2 true raw increment
      P1 = coarse 32^2(chi_true; Z_b_true, N_b_true)
      P2 = coarse 32^2(chi_hat;  Z_b_true, N_b_true)   [common_physics]
      P3 = coarse 32^2(chi_hat;  Z_b_assumed, N_b_true)
      P4 = coarse 32^2(chi_hat;  Z_b_assumed, N_b_deployed)  [deployed]
    so P4 - P0 = (P1 - P0) [grid] + (P2 - P1) [material] + (P3 - P2) [Zb_model] + (P4 - P3) [cal_extrap].
    """
    hold_f = float(held["frequency_hz"])
    true_z = offline["Z_b"][1]
    true_lk = w2.true_link(offline, 1)
    true_chi = offline["chi_coarse"][scenario].ravel()

    clean_hold = offline["raw_clean"][scenario, 1]
    p0 = clean_hold[6] - clean_hold[0]
    p0_norm = float(np.linalg.norm(p0))

    blk_true = w2.make_block(hold_model, hold_f, true_z)
    zero_d = np.zeros((N_PORTS, N_PORTS), dtype=complex)

    def inc(lk, d):
        return lk.predict(d) - lk.predict(zero_d)

    # P1: coarse truth through true Z_b & true N_b
    d_coarse_true = blk_true.forward(true_chi)
    p1 = inc(true_lk, d_coarse_true)

    # P2: reconstructed chi through true Z_b & true N_b
    d_hat_true_z = blk_true.forward(chi.ravel())
    p2 = inc(true_lk, d_hat_true_z)

    # Assumed Z_b(425)
    hold_z = hold_model.Z_b
    if front_end == w2.FRONTS[1]:
        hold_z = hold_z + fit_z - fit_nom_z
    elif front_end == w2.FRONTS[3]:
        hold_z = true_z
    blk_assumed = blk_true if np.array_equal(hold_z, true_z) else w2.make_block(hold_model, hold_f, hold_z)
    d_hat_assumed_z = blk_assumed.forward(chi.ravel())

    # P3: reconstructed chi through assumed Z_b & true N_b
    p3 = inc(true_lk, d_hat_assumed_z)

    # P4: deployed (reconstructed chi through assumed Z_b & deployed hold_link)
    p4 = inc(hold_link, d_hat_assumed_z)

    return {
        "total_deployed_err": float(np.linalg.norm(p4 - p0) / p0_norm),
        "a_cal_extrap_passivity_err": float(np.linalg.norm(p4 - p3) / p0_norm),
        "b1_forward_grid_96_to_32_err": float(np.linalg.norm(p1 - p0) / p0_norm),
        "b2_background_zb_mismatch_err": float(np.linalg.norm(p3 - p2) / p0_norm),
        "b_total_forward_physical_model_err": float(np.linalg.norm((p1 - p0) + (p3 - p2)) / p0_norm),
        "c_material_inversion_err": float(np.linalg.norm(p2 - p1) / p0_norm),
        "common_physics_total_err": float(np.linalg.norm(p2 - p0) / p0_norm),
        "telescoping_closure_check": float(
            np.linalg.norm((p4 - p0) - ((p1 - p0) + (p2 - p1) + (p3 - p2) + (p4 - p3))) / p0_norm
        ),
    }


def replay_nl05_double_small_trajectory(fit: dict, held: dict, offline: dict, hold_model) -> dict:
    """Replay nl05_double_small (scenario 6) F2 Immediate Joint DBIM-GN with full iteration trace
    and verify exact match to sealed Table VIII reconstruction."""
    scen = 6  # nl05_double_small
    assert str(fit["scenario_ids"][scen]) == "nl05_double_small"
    row, arrays = run_single_arm(
        fit, scen, "F2_immediate_joint", SOLVERS[0], wall_limit=90.0, iter_limit=120
    )
    score_arm(row, arrays, fit, held, offline, {False: hold_model})

    # Verify against sealed P0-4 reconstruction
    sealed = read_npz(P04_DIR / "reconstructions/nl05_double_small__F2__S1__native.npz")
    chi_diff = float(np.linalg.norm(arrays["chi"] - sealed["chi"]) / np.linalg.norm(sealed["chi"]))
    link_d_diff = float(np.linalg.norm(arrays["fit_link_d"] - sealed["fit_link_d"]) / np.linalg.norm(sealed["fit_link_d"]))

    # Compute iteration-by-iteration passivity & denominator trajectory
    delta_ub_nom = w2.inverse_matrix(hold_model.Z_b) - w2.inverse_matrix(arrays["fit_Z_b"])
    loads350 = fit["loads"]
    loads425 = held["loads"]
    hold_f = float(held["frequency_hz"])
    hold_blk = w2.make_block(hold_model, hold_f, hold_model.Z_b)
    clean_inc = offline["raw_clean"][scen, 1, 6] - offline["raw_clean"][scen, 1, 0]
    clean_norm = float(np.linalg.norm(clean_inc))
    zero_d = np.zeros((N_PORTS, N_PORTS), dtype=complex)

    trace_eta = arrays["trace_fixture_eta"]
    trace_it = arrays["trace_iteration"]
    trace_bg = arrays["trace_raw_background_nll"]
    trace_tg = arrays["trace_raw_target_conditional_nll"]

    # Sample unique outer iterations (and every iteration where eta changed)
    traj = []
    seen = set()
    for idx_i in range(len(trace_it)):
        it_num = int(trace_it[idx_i])
        is_change = idx_i == 0 or not np.array_equal(trace_eta[idx_i], trace_eta[idx_i - 1])
        if not (is_change or idx_i == len(trace_it) - 1 or (it_num % 10 == 0 and it_num not in seen)):
            continue
        seen.add(it_num)
        lk350 = CompositeLink.unpack(trace_eta[idx_i], N_PORTS)
        lk425 = lk350.transport(delta_ub_nom)
        a350 = link_passivity_audit(lk350, loads350)
        a425 = link_passivity_audit(lk425, loads425)
        # Also evaluate holdout error using final chi if we want to isolate fixture effect,
        # OR at current fixture with final chi!
        d_final_425 = hold_blk.forward(arrays["chi"].ravel())
        pred_inc = lk425.predict(d_final_425) - lk425.predict(zero_d)
        h_err_at_final_chi = float(np.linalg.norm(pred_inc - clean_inc) / clean_norm)
        a425_t = link_passivity_audit(lk425, loads425, d_final_425)
        traj.append({
            "trace_index": int(idx_i),
            "iteration": it_num,
            "eta_changed": bool(is_change),
            "bg5_nll": float(trace_bg[idx_i]),
            "tgt_cond_nll": float(trace_tg[idx_i]),
            "sigma_min_D350": a350["off_denom_sigma_min"],
            "sigma_max_Woff350": a350["off_wave_sigma_max"],
            "sigma_min_D425": a425["off_denom_sigma_min"],
            "sigma_max_Woff425": a425["off_wave_sigma_max"],
            "sigma_max_Wt425_at_final_chi": a425_t["target_wave_sigma_max"],
            "holdout_err_at_final_chi": h_err_at_final_chi,
        })

    # Spectral dissection of the near-pole D_425 = D_350 + delta_Ub_nom
    lk_init = CompositeLink(arrays["initial_link_a"], arrays["initial_link_t"], arrays["initial_link_d"])
    lk_final = CompositeLink(arrays["fit_link_a"], arrays["fit_link_t"], arrays["fit_link_d"])
    sv_d350_init = np.linalg.svd(lk_init.D, compute_uv=False)
    sv_d425_init = np.linalg.svd(lk_init.D + delta_ub_nom, compute_uv=False)
    sv_d350_final = np.linalg.svd(lk_final.D, compute_uv=False)
    sv_d425_final = np.linalg.svd(lk_final.D + delta_ub_nom, compute_uv=False)
    # Check alignment of delta_D = D_final - D_init with D_init + delta_ub_nom's smallest singular vector
    u_f, s_f, vh_f = np.linalg.svd(lk_final.D + delta_ub_nom)
    u_min, v_min = u_f[:, -1], vh_f[-1, :].conj()
    proj_d350_final = complex(u_min.conj() @ lk_final.D @ v_min)
    proj_dub_nom = complex(u_min.conj() @ delta_ub_nom @ v_min)
    proj_d350_init = complex(u_min.conj() @ lk_init.D @ v_min)

    return {
        "replay_vs_sealed_chi_rel_diff": chi_diff,
        "replay_vs_sealed_D_rel_diff": link_d_diff,
        "final_holdout_err": float(row["holdout_raw_increment_relative_clean"]),
        "final_common_physics_err": float(row["holdout_common_physics_raw_increment_relative_clean"]),
        "final_passivity_350": row["passivity_350"],
        "final_passivity_425": row["passivity_425"],
        "pole_cancellation_mechanism": {
            "init_D350_sv_min_max": [float(sv_d350_init[-1]), float(sv_d350_init[0])],
            "init_D425_sv_min_max": [float(sv_d425_init[-1]), float(sv_d425_init[0])],
            "final_D350_sv_min_max": [float(sv_d350_final[-1]), float(sv_d350_final[0])],
            "final_D425_sv_min_max": [float(sv_d425_final[-1]), float(sv_d425_final[0])],
            "along_pole_mode_D350_init": [proj_d350_init.real, proj_d350_init.imag],
            "along_pole_mode_D350_final": [proj_d350_final.real, proj_d350_final.imag],
            "along_pole_mode_delta_Ub_nom": [proj_dub_nom.real, proj_dub_nom.imag],
            "along_pole_mode_sum_abs": float(abs(proj_d350_final + proj_dub_nom)),
            "delta_D_frobenius_norm": float(np.linalg.norm(lk_final.D - lk_init.D)),
            "delta_D_rel_norm": float(np.linalg.norm(lk_final.D - lk_init.D) / np.linalg.norm(lk_init.D)),
        },
        "iteration_trajectory": traj,
    }


def high_noise_passive_gls_stress_test(fit: dict, hold_model) -> dict:
    """Stress-test Passive-Constrained Physical-Terminal GLS under elevated 350 MHz calibration
    noise (and perturbed initializers) where unconstrained 5-state GLS violates passivity or
    LFT denominator margin at transported 425 MHz."""
    scen = 6  # nl05_double_small
    coarse350 = make_coarse(float(fit["frequency_hz"]))
    delta_ub_nom = w2.inverse_matrix(hold_model.Z_b) - w2.inverse_matrix(coarse350.Z_b)
    loads = fit["loads"]
    rng = np.random.default_rng(2026120599)

    results = []
    # Also test repairing the corrupted nl05_double_small Immediate Joint link directly via passive-constrained GLS!
    sealed = read_npz(P04_DIR / "reconstructions/nl05_double_small__F2__S1__native.npz")
    corrupted_lk = CompositeLink(sealed["fit_link_a"], sealed["fit_link_t"], sealed["fit_link_d"])
    repaired_lk, rep_diag = refit_passive_constrained_gls(
        fit, scen, corrupted_lk, delta_ub_nom, Budget(90.0, 120),
        passivity_margin=0.02, denom_min=0.50,
    )
    results.append({
        "test_name": "repair_corrupted_joint_link_by_passive_bg5_gls",
        "before_425_off_sv": rep_diag["initial_425"]["off_wave_sigma_max"],
        "before_425_den_min": rep_diag["initial_425"]["off_denom_sigma_min"],
        "after_425_off_sv": rep_diag["final_425"]["off_wave_sigma_max"],
        "after_425_den_min": rep_diag["final_425"]["off_denom_sigma_min"],
        "bg5_nll_before": rep_diag["bg5_nll_initial"],
        "bg5_nll_after": rep_diag["bg5_nll_final"],
        "constraint_active": rep_diag["constraint_active"],
        "final_feasible": rep_diag.get("final_feasible", True),
    })

    # Elevated calibration noise stress tests on 350 MHz 5-state observations
    for noise_mult in (1.0, 20.0, 60.0, 120.0):
        fit_mod = dict(fit)
        raw_mod = fit["raw_obs"].copy()
        if noise_mult > 1.0:
            # Add extra proper complex noise scaled by (noise_mult - 1) * RAW_SIGMA to bg5 states
            extra = (rng.standard_normal((5, N_PORTS, N_PORTS)) + 1j * rng.standard_normal((5, N_PORTS, N_PORTS))) / np.sqrt(2.0)
            raw_mod[scen, :5] = raw_mod[scen, :5] + (noise_mult - 1.0) * float(fit["raw_sigma"]) * extra
        fit_mod["raw_obs"] = raw_mod
        try:
            alg_lk, _ = fit_initial(loads, raw_mod[scen, :5])
            unc_lk, _ = refit_five_backgrounds(fit_mod, scen, alg_lk, Budget(90.0, 120))
            con_lk, cdiag = refit_passive_constrained_gls(
                fit_mod, scen, unc_lk, delta_ub_nom, Budget(90.0, 120),
                passivity_margin=0.02, denom_min=0.50,
            )
            results.append({
                "test_name": f"bg5_noise_x{int(noise_mult)}",
                "noise_multiplier": float(noise_mult),
                "unconstrained_350_sv_max": cdiag["initial_350"]["loads_wave_sigma_max"],
                "unconstrained_425_sv_max": cdiag["initial_425"]["loads_wave_sigma_max"],
                "unconstrained_425_den_min": cdiag["initial_425"]["loads_denom_sigma_min"],
                "constrained_350_sv_max": cdiag["final_350"]["loads_wave_sigma_max"],
                "constrained_425_sv_max": cdiag["final_425"]["loads_wave_sigma_max"],
                "constrained_425_den_min": cdiag["final_425"]["loads_denom_sigma_min"],
                "constraint_active": cdiag["constraint_active"],
                "final_feasible": cdiag.get("final_feasible", True),
            })
        except Exception as exc:
            results.append({"test_name": f"bg5_noise_x{int(noise_mult)}", "error": str(exc)})
    return {"stress_tests": results}


_FIT_C = None
_DELTA_UB_NOM = None
_THREADS_C = None


def _init_guard_worker():
    global _FIT_C, _DELTA_UB_NOM, _THREADS_C
    _THREADS_C = threadpool_limits(limits=1)
    _FIT_C = read_npz(P04_DIR / "data/fit_observations.npz")
    c350 = make_coarse(float(FREQUENCIES_HZ[0]))
    c425 = make_coarse(float(FREQUENCIES_HZ[1]))
    _DELTA_UB_NOM = w2.inverse_matrix(c425.Z_b) - w2.inverse_matrix(c350.Z_b)


def _guard_worker(scen: int):
    sname = str(_FIT_C["scenario_ids"][scen])
    tag = f"{sname}__F2_joint_passive_guard__S1__i120"
    npz_path = REC_C_DIR / f"{tag}.npz"
    json_path = REC_C_DIR / f"{tag}.json"
    if npz_path.is_file() and json_path.is_file():
        return tag, "cached", 0.0
    guard = PassiveGuardedAnchor(_FIT_C["loads"], _DELTA_UB_NOM, passivity_margin=0.02, denom_min=0.50)
    row, arrays = run_single_arm(
        _FIT_C, scen, "F2_immediate_joint", SOLVERS[0],
        wall_limit=90.0, iter_limit=120, custom_anchor=guard,
    )
    row["method"] = "F2_joint_passive_guard"
    row["tag"] = tag
    atomic_npz(npz_path, arrays)
    dump_json(json_path, row)
    return tag, f"{row['status']}/{row['stop_reason']}", row["wall_seconds"]


def main():
    t0 = perf_counter()
    REC_C_DIR.mkdir(parents=True, exist_ok=True)
    fit = read_npz(P04_DIR / "data/fit_observations.npz")
    held = read_npz(P04_DIR / "data/frequency_holdout.npz")
    offline = read_npz(P04_DIR / "data/offline_truth_and_circuit.npz")
    hold_model = make_coarse(float(held["frequency_hz"]))
    coarse350 = make_coarse(float(fit["frequency_hz"]))
    delta_ub_nom = w2.inverse_matrix(hold_model.Z_b) - w2.inverse_matrix(coarse350.Z_b)
    scenarios = [str(s) for s in fit["scenario_ids"]]

    print("=== Task C.1: Replaying nl05_double_small Immediate Joint DBIM-GN outlier ===", flush=True)
    with threadpool_limits(limits=1):
        outlier_dissection = replay_nl05_double_small_trajectory(fit, held, offline, hold_model)
    print(f"  Replay match vs sealed: chi_diff={outlier_dissection['replay_vs_sealed_chi_rel_diff']:.2e}, "
          f"D_diff={outlier_dissection['replay_vs_sealed_D_rel_diff']:.2e}", flush=True)
    print(f"  Final 425 MHz: off_sv={outlier_dissection['final_passivity_425']['off_wave_sigma_max']:.4f}, "
          f"off_den={outlier_dissection['final_passivity_425']['off_denom_sigma_min']:.5f}, "
          f"hold_err={100*outlier_dissection['final_holdout_err']:.2f}%", flush=True)

    print("=== Task C.2: Running Remedy 2b (Passivity-Guarded Joint DBIM-GN) on all 8 Table VIII cases ===", flush=True)
    with ProcessPoolExecutor(max_workers=4, initializer=_init_guard_worker) as pool:
        futs = [pool.submit(_guard_worker, s) for s in range(len(scenarios))]
        for k, fut in enumerate(as_completed(futs), start=1):
            tag, st, sec = fut.result()
            print(f"  [{k}/8] {tag:50s} {st:22s} {sec:5.1f}s", flush=True)

    print("=== Task C.3: Auditing ALL 8 Table VIII cases across all methods + 3 Remedies + 3-way Decomposition ===", flush=True)
    with threadpool_limits(limits=1):
        # Score Remedy 2b
        guard_rows = {}
        for s_idx, s_name in enumerate(scenarios):
            tag = f"{s_name}__F2_joint_passive_guard__S1__i120"
            r = json.loads((REC_C_DIR / f"{tag}.json").read_text())
            a = read_npz(REC_C_DIR / f"{tag}.npz")
            score_arm(r, a, fit, held, offline, {False: hold_model})
            atomic_npz(REC_C_DIR / f"{tag}.npz", a)
            dump_json(REC_C_DIR / f"{tag}.json", r)
            guard_rows[s_name] = (r, a)

        # Fit Legal Two-Frequency Background-Only 5-shunt GLS at 425 MHz (ZERO 425 target data!)
        bg425_links = {}
        for s_idx, s_name in enumerate(scenarios):
            alg425, _ = fit_initial(held["loads"], held["raw_obs"][s_idx, :5])
            gls425, _ = refit_five_backgrounds(held, s_idx, alg425, Budget(90.0, 120))
            bg425_links[s_name] = gls425

        # Audit all methods on DBIM-GN (plus subspace summary for Immediate Joint)
        per_case_audit = {}
        for s_idx, s_name in enumerate(scenarios):
            case_entry = {}
            # Sources to audit for DBIM-GN:
            # 1. Sealed Immediate Joint (P04)
            # 2. Sealed F1 7-state (P04)
            # 3. Sealed Oracle (P04)
            # 4. Remedy 1: F2_fixed_gls (WS1 Task A.1)
            # 5. F2_fixed_gls_covprop (WS1 Task A.1)
            # 6. F2_gls_fisher (WS1 Task A.1)
            # 7. Remedy 2a: F2_passive_gls (certify feasibility on Fixed GLS)
            # 8. Remedy 2b: F2_joint_passive_guard (Task C)
            # 9. Remedy 3: F2_two_freq_bg_cal (Fixed GLS chi + 425 MHz 5-state background-only GLS!)
            sources = [
                ("F2_immediate_joint", P04_DIR / f"reconstructions/{s_name}__F2__S1__native.npz", w2.FRONTS[2]),
                ("F1_7state", P04_DIR / f"reconstructions/{s_name}__F1__S1__native.npz", w2.FRONTS[1]),
                ("Oracle", P04_DIR / f"reconstructions/{s_name}__F3__S1__native.npz", w2.FRONTS[3]),
                ("F2_fixed_gls", REC_T8_DIR / f"{s_name}__F2_fixed_gls__S1__i120.npz", w2.FRONTS[2]),
                ("F2_fixed_gls_covprop", REC_T8_DIR / f"{s_name}__F2_fixed_gls_covprop__S1__i120.npz", w2.FRONTS[2]),
                ("F2_gls_fisher", REC_T8_DIR / f"{s_name}__F2_gls_fisher__S1__i120.npz", w2.FRONTS[2]),
                ("F2_joint_passive_guard", REC_C_DIR / f"{s_name}__F2_joint_passive_guard__S1__i120.npz", w2.FRONTS[2]),
            ]
            for mname, path, front in sources:
                if not path.is_file():
                    continue
                arr = read_npz(path)
                chi = arr["chi"]
                fit_lk = CompositeLink(arr["fit_link_a"], arr["fit_link_t"], arr["fit_link_d"])
                fit_z = arr["fit_Z_b"]
                fit_nom_z = arr["fit_nominal_Z_b"]
                if front == w2.FRONTS[3]:
                    hold_lk = w2.true_link(offline, 1)
                    hold_z = offline["Z_b"][1]
                else:
                    hold_z = hold_model.Z_b + (fit_z - fit_nom_z if front == w2.FRONTS[1] else 0.0)
                    hold_lk = fit_lk.transport(w2.inverse_matrix(hold_z) - w2.inverse_matrix(fit_z))
                hold_blk = w2.make_block(hold_model, float(held["frequency_hz"]), hold_z)
                hold_d = hold_blk.forward(chi.ravel())
                a350 = link_passivity_audit(fit_lk, fit["loads"], arr["fit_predicted_latent_delta"])
                a425 = link_passivity_audit(hold_lk, held["loads"], hold_d)
                decomp = three_way_decomposition(s_idx, chi, fit_z, fit_nom_z, front, hold_lk, held, offline, hold_model)
                truth = offline["chi_coarse"][s_idx].reshape(COARSE_SIDE, COARSE_SIDE)
                mm = w2.material_metrics(chi, truth)
                case_entry[mname] = {
                    "material_l2_relative": mm["material_l2_relative"],
                    "support_iou": mm["support_iou"],
                    "passivity_350": a350,
                    "passivity_425": a425,
                    "decomposition_425": decomp,
                }

            # Remedy 2a: Check Passive-Constrained Physical-Terminal GLS on Fixed GLS
            if "F2_fixed_gls" in case_entry:
                arr_f = read_npz(REC_T8_DIR / f"{s_name}__F2_fixed_gls__S1__i120.npz")
                lk_f = CompositeLink(arr_f["fit_link_a"], arr_f["fit_link_t"], arr_f["fit_link_d"])
                _, pdiag = refit_passive_constrained_gls(
                    fit, s_idx, lk_f, delta_ub_nom, Budget(90.0, 120),
                    passivity_margin=0.02, denom_min=0.50,
                )
                case_entry["F2_passive_gls_cert"] = {
                    "already_feasible": pdiag["already_feasible"],
                    "constraint_active": pdiag["constraint_active"],
                    "margin_350_sv_below_1": 1.0 - pdiag["final_350"]["loads_wave_sigma_max"],
                    "margin_425_sv_below_1": 1.0 - pdiag["final_425"]["loads_wave_sigma_max"],
                    "denom_min_350": pdiag["final_350"]["loads_denom_sigma_min"],
                    "denom_min_425": pdiag["final_425"]["loads_denom_sigma_min"],
                }

                # Remedy 3: Legal Two-Frequency Background Calibration (Fixed GLS chi + 425 MHz 5-shunt bg GLS)
                lk425_bg = bg425_links[s_name]
                hold_blk_nom = w2.make_block(hold_model, float(held["frequency_hz"]), hold_model.Z_b)
                hold_d_nom = hold_blk_nom.forward(arr_f["chi"].ravel())
                a425_2f = link_passivity_audit(lk425_bg, held["loads"], hold_d_nom)
                decomp_2f = three_way_decomposition(
                    s_idx, arr_f["chi"], arr_f["fit_Z_b"], arr_f["fit_nominal_Z_b"],
                    w2.FRONTS[2], lk425_bg, held, offline, hold_model,
                )
                case_entry["F2_two_freq_bg_cal"] = {
                    "material_l2_relative": case_entry["F2_fixed_gls"]["material_l2_relative"],
                    "support_iou": case_entry["F2_fixed_gls"]["support_iou"],
                    "passivity_425": a425_2f,
                    "decomposition_425": decomp_2f,
                }

            per_case_audit[s_name] = case_entry

        # High-noise stress test for Passive-Constrained Physical-Terminal GLS
        print("=== Task C.4: Running Passive-Constrained GLS Stress Test ===", flush=True)
        stress = high_noise_passive_gls_stress_test(fit, hold_model)

        # Print clean summary table
        print("\n=== TASK C: CROSS-FREQUENCY PASSIVITY & 3-WAY DECOMPOSITION (ALL 8 TABLE VIII CASES, DBIM-GN) ===")
        for mname in ("F2_immediate_joint", "F2_fixed_gls", "F2_fixed_gls_covprop", "F2_gls_fisher",
                      "F2_joint_passive_guard", "F2_two_freq_bg_cal", "F1_7state", "Oracle"):
            if mname not in per_case_audit[scenarios[0]]:
                continue
            off_svs = [per_case_audit[s][mname]["passivity_425"]["off_wave_sigma_max"] for s in scenarios]
            tgt_svs = [per_case_audit[s][mname]["passivity_425"]["target_wave_sigma_max"] for s in scenarios]
            den_mins = [per_case_audit[s][mname]["passivity_425"]["off_denom_sigma_min"] for s in scenarios]
            tot_errs = [per_case_audit[s][mname]["decomposition_425"]["total_deployed_err"] for s in scenarios]
            cal_errs = [per_case_audit[s][mname]["decomposition_425"]["a_cal_extrap_passivity_err"] for s in scenarios]
            mat_errs = [per_case_audit[s][mname]["decomposition_425"]["c_material_inversion_err"] for s in scenarios]
            n_viol = sum(1 for v in off_svs + tgt_svs if v >= 1.0)
            print(f"{mname:24s} | max_Woff={max(off_svs):6.3f} min_D425={min(den_mins):6.4f} viol={n_viol:2d} | "
                  f"mean_tot={100*np.mean(tot_errs):6.1f}% max_tot={100*max(tot_errs):7.1f}% | "
                  f"mean_cal(a)={100*np.mean(cal_errs):6.1f}% mean_mat(c)={100*np.mean(mat_errs):5.1f}%")

        dump_json(WS1_DIR / "ws1_passivity_audit.json", {
            "elapsed_seconds": perf_counter() - t0,
            "nl05_double_small_outlier_dissection": outlier_dissection,
            "per_case_table_viii_audit": per_case_audit,
            "passive_constrained_stress_test": stress,
        })
        print(f"Task C complete in {perf_counter()-t0:.1f}s -> ws1_passivity_audit.json", flush=True)


if __name__ == "__main__":
    main()
