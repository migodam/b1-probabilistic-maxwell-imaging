"""Task A.2 (P0-1): Generate 2 brand-new independent test geometries (3 noise seeds each = 6 paired instances)
on the exact same 16-port 350/425 MHz fine-to-coarse (96^2 -> 32^2) physics, and compare
Fixed GLS, CovProp Fixed GLS, GLS+Fisher, Immediate Joint, 7-state plug-in, and Oracle
on DBIM-GN and FFT-TSOM."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from generate_p04 import coarse_stress, fine_voltage
from ws1_common import (
    COARSE_SIDE, FINE_SIDE, FREQUENCIES_HZ, GAMMA, LIGHT_M_S, N_PORTS,
    RAW_SIGMA, REFERENCE_OHM, SOLVERS, STATE_IDS, WIDTH, WS1_DIR,
    FineInterior, atomic_npz, dump_json, geometry, make_coarse,
    physical_error_box, points, raw_covariance_factors, read_npz,
    reference_metadata, run_single_arm, score_arm, series_standard,
    shunt_loads, terminal_background, w2, wavenumber,
)

DATA_DIR = WS1_DIR / "independent_data"
REC_DIR = WS1_DIR / "reconstructions_ind"
SEED_BASE = 2026120501
N_SEEDS = 3
ONLINE_BOX = (5.0, 1.1)
METHODS = (
    "F2_fixed_gls", "F2_fixed_gls_covprop", "F2_gls_fisher",
    "F2_immediate_joint", "F1_7state", "Oracle",
)
IND_SOLVERS = (SOLVERS[0], SOLVERS[2])  # S1_DBIM_GN, S3_FFT_TSOM
GEOMETRIES = ("ind01_ccavity_bar", "ind02_lossy_coreshell")

_FIT = None
_ORACLE = None
_THREADS = None


def build_independent_material(xy: np.ndarray, geom_name: str) -> np.ndarray:
    """Two brand-new independent test geometries distinct from W2 and P0-4 phantoms."""
    x, y = xy.T
    chi = np.zeros(len(x), dtype=complex)
    if geom_name == "ind01_ccavity_bar":
        # Asymmetric hollow C-cavity + off-center high-contrast rotated bar + small weak disk
        dx, dy = x + 0.12, y + 0.06
        r = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)
        # Angular distance from opening direction 0.35 rad
        d_ang = np.abs(np.arctan2(np.sin(ang - 0.35), np.cos(ang - 0.35)))
        c_cavity = (r <= 0.34) & (r >= 0.19) & (d_ang >= 0.65)
        chi[c_cavity] = 2.6 + 0.0j

        # Off-center high-contrast rotated rectangular bar at (0.34, 0.24), angle -28 deg
        bx, by = x - 0.34, y - 0.24
        th = np.deg2rad(-28.0)
        u = np.cos(th) * bx + np.sin(th) * by
        v = -np.sin(th) * bx + np.cos(th) * by
        bar = (np.abs(u) <= 0.22) & (np.abs(v) <= 0.085)
        chi[bar] = 3.4 + 0.0j

        # Auxiliary smaller dielectric disk at (-0.38, 0.36)
        aux = (x + 0.38) ** 2 + (y - 0.36) ** 2 <= 0.09 ** 2
        chi[aux] = 1.6 + 0.0j
        return chi

    if geom_name == "ind02_lossy_coreshell":
        # Lossy two-layer eccentric core-shell + detached lossy rotated ellipse
        shell = (x - 0.06) ** 2 + (y + 0.08) ** 2 <= 0.35 ** 2
        core = (x - 0.13) ** 2 + (y + 0.02) ** 2 <= 0.17 ** 2
        chi[shell] = 1.9 + 0.35j
        chi[core] = 3.6 + 0.75j

        ex, ey = x + 0.36, y - 0.26
        th = np.deg2rad(35.0)
        u = np.cos(th) * ex + np.sin(th) * ey
        v = -np.sin(th) * ex + np.cos(th) * ey
        ell = (u / 0.15) ** 2 + (v / 0.09) ** 2 <= 1.0
        chi[ell] = 2.4 + 0.45j
        return chi

    raise ValueError(f"Unknown geometry: {geom_name}")


def generate_independent_dataset() -> tuple[dict, dict, dict, dict]:
    """Generate and audit the 2 geometries x 3 seeds (6 paired instances) on 96^2 fine physics."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (
        (DATA_DIR / "fit_observations.npz").is_file()
        and (DATA_DIR / "frequency_holdout.npz").is_file()
        and (DATA_DIR / "offline_truth_and_circuit.npz").is_file()
        and (DATA_DIR / "oracle_frontend.npz").is_file()
        and (DATA_DIR / "physical_diagnostics.json").is_file()
    ):
        print("Loaded cached independent test dataset.", flush=True)
        return (
            read_npz(DATA_DIR / "fit_observations.npz"),
            read_npz(DATA_DIR / "frequency_holdout.npz"),
            read_npz(DATA_DIR / "offline_truth_and_circuit.npz"),
            read_npz(DATA_DIR / "oracle_frontend.npz"),
        )

    t0 = perf_counter()
    fine_xy = points(FINE_SIDE, WIDTH)
    geom_fine = np.array([build_independent_material(fine_xy, g) for g in GEOMETRIES])
    subdiv = FINE_SIDE // COARSE_SIDE
    geom_coarse = geom_fine.reshape(-1, COARSE_SIDE, subdiv, COARSE_SIDE, subdiv).mean((2, 4)).reshape(-1, COARSE_SIDE ** 2)

    n_inst = len(GEOMETRIES) * N_SEEDS
    port_pair = (N_PORTS, N_PORTS)
    wave_shape = (len(STATE_IDS), *port_pair)

    # Solve 96^2 fine physics once per geometry per band
    ch_st, ch_rx, ch_tx = raw_covariance_factors()
    chol = tuple(np.linalg.cholesky(cov) for cov in (ch_st, ch_rx, ch_tx))
    eye = np.eye(N_PORTS)
    box = physical_error_box(N_PORTS)
    loads = shunt_loads()
    centers, apertures, modes = geometry()

    z_bg, u_bg, link_a, link_t, link_d = (np.empty((2,) + port_pair, complex) for _ in range(5))
    geom_clean = np.empty((len(GEOMETRIES), 2) + wave_shape, complex)
    geom_ut = np.empty((len(GEOMETRIES), 2) + port_pair, complex)
    geom_du = np.empty((len(GEOMETRIES), 2) + port_pair, complex)
    diag_rows = []

    with threadpool_limits(limits=1):
        for band, freq in enumerate(FREQUENCIES_HZ):
            print(f"Building 96^2 fine forward at {freq/1e6:.0f} MHz for 2 new geometries...", flush=True)
            fine = FineInterior(FINE_SIDE, WIDTH, wavenumber(freq), apertures, centers)
            fine.ports = fine.ports @ modes
            zb = terminal_background(freq, physical=True)
            ub = np.linalg.solve(zb, eye)
            z_bg[band], u_bg[band] = zb, ub
            link = box.composite(ub)
            link_a[band], link_t[band], link_d[band] = link.A, link.T, link.D
            nominal_r, actual_r, parasitic = series_standard(freq)
            ub_states = np.concatenate((ub + loads, (np.linalg.solve(zb + actual_r, eye) + parasitic)[None]))
            wave_bg = np.array([box.predict(y) for y in ub_states])
            wave_zero = wave_bg[0]

            for g_idx, g_name in enumerate(GEOMETRIES):
                chi = geom_fine[g_idx]
                cur = fine.solve(chi)
                fa = fine_voltage(fine, chi, ub, cur)
                z_target = zb - 1j * GAMMA * cur["material_port_interaction"]
                target_y = np.linalg.solve(z_target, eye)
                direct_delta = target_y - ub
                geom_ut[g_idx, band] = target_y
                geom_du[g_idx, band] = direct_delta
                raw_c = np.concatenate((wave_bg, box.predict(target_y)[None]))
                geom_clean[g_idx, band] = raw_c

                # Audits
                sv_max = float(np.linalg.svd(raw_c, compute_uv=False)[:, 0].max())
                recip = float(np.linalg.norm(raw_c - raw_c.swapaxes(-2, -1), axis=(-2, -1)).max())
                min_pass = float(np.linalg.eigvalsh(0.5 * (z_target + z_target.conj().T)).min())
                ud = w2.relative(fa["delta_voltage"] - direct_delta, direct_delta)
                raw_inc = raw_c[-1] - wave_zero
                wd = w2.relative(link.predict(fa["delta_voltage"]) - raw_c[-1], raw_inc)
                if min_pass <= 0 or sv_max >= 1.0 or max(ud, wd) > 3e-8 or recip > 2e-8:
                    raise RuntimeError(f"Physical audit failed on {g_name} {freq}: pass={min_pass}, sv={sv_max}, ud={ud}, wd={wd}")

                coarse_info, _, _ = coarse_stress(freq, zb, geom_coarse[g_idx], link, direct_delta)
                support = cur["fine_active_indices"]
                active_xy = fine_xy[support]
                diameter = float(np.max(pdist(active_xy[ConvexHull(active_xy).vertices])))
                row = {
                    "geometry_id": g_name,
                    "frequency_hz": float(freq),
                    "peak_epsilon_real": float(1.0 + chi.real.max()),
                    "peak_epsilon_imag": float(chi.imag.max()),
                    "diameter_free_space_lambda": float(diameter * freq / LIGHT_M_S),
                    "fine_delta_u_closure_rel": ud,
                    "fine_raw_increment_closure_rel": wd,
                    "minimum_hermitian_target_z": min_pass,
                    "maximum_raw_singular": sv_max,
                    "born_gap_raw_increment_rel": w2.relative(link.predict(fa["delta_born"]) - raw_c[-1], raw_inc),
                    "born_gap_delta_u_rel": w2.relative(fa["delta_born"] - direct_delta, direct_delta),
                    **coarse_info,
                }
                diag_rows.append(row)
                print(f"  {g_name:22s} {freq/1e6:.0f} MHz | rho={coarse_info['spectral_radius']:.3f} "
                      f"kappa={coarse_info['condition_state']:.2f} Born_gap={row['born_gap_raw_increment_rel']:.3f} "
                      f"grid_err={coarse_info['coarse_truth_vs_fine_raw_increment']:.4f} closure={wd:.2e}", flush=True)

    # Expand to 6 paired instances (2 geometries x 3 independent noise seeds)
    scen_ids, mat_ids = [], []
    obs_ids = np.empty((n_inst, 2), dtype="<U64")
    raw_clean = np.empty((n_inst, 2) + wave_shape, complex)
    raw_noise = np.empty((n_inst, 2) + wave_shape, complex)
    chi_fine_all = np.empty((n_inst, FINE_SIDE ** 2), complex)
    chi_coarse_all = np.empty((n_inst, COARSE_SIDE ** 2), complex)
    ut_all = np.empty((n_inst, 2) + port_pair, complex)
    du_all = np.empty((n_inst, 2) + port_pair, complex)

    idx = 0
    for g_idx, g_name in enumerate(GEOMETRIES):
        for s_idx in range(N_SEEDS):
            sid = f"{g_name}__s{s_idx}"
            scen_ids.append(sid)
            mat_ids.append(g_name)
            chi_fine_all[idx] = geom_fine[g_idx]
            chi_coarse_all[idx] = geom_coarse[g_idx]
            for band, freq in enumerate(FREQUENCIES_HZ):
                obs_ids[idx, band] = f"{sid}__{int(freq/1e6)}mhz__raw_ws1_ind_v1"
                raw_clean[idx, band] = geom_clean[g_idx, band]
                ut_all[idx, band] = geom_ut[g_idx, band]
                du_all[idx, band] = geom_du[g_idx, band]
                rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE, g_idx, s_idx, band]))
                std = (rng.standard_normal(wave_shape) + 1j * rng.standard_normal(wave_shape)) / np.sqrt(2.0)
                raw_noise[idx, band] = RAW_SIGMA * np.einsum("ai,bj,ck,ijk->abc", *chol, std, optimize=True)
            idx += 1

    raw_obs = raw_clean + raw_noise
    shared = dict(
        material_ids=np.array(mat_ids),
        scenario_ids=np.array(scen_ids),
        state_ids=np.array(STATE_IDS),
        loads=loads,
        series_nominal=nominal_r,
        port_centers=centers,
        aperture_points=apertures,
        aperture_weights=modes,
        raw_sigma=RAW_SIGMA,
        covariance_state=ch_st,
        covariance_rx=ch_rx,
        covariance_tx=ch_tx,
        Z_ref_ohm=REFERENCE_OHM,
        fine_side=FINE_SIDE,
        coarse_side=COARSE_SIDE,
        width_m=WIDTH,
        gamma=GAMMA,
        port_ids=np.arange(N_PORTS),
        material_box_real_upper=np.full(n_inst, ONLINE_BOX[0]),
        material_box_imag_upper=np.full(n_inst, ONLINE_BOX[1]),
        **reference_metadata(),
    )
    fit = shared | dict(raw_obs=raw_obs[:, 0], observation_ids=obs_ids[:, 0], frequency_hz=FREQUENCIES_HZ[0])
    held = shared | dict(raw_obs=raw_obs[:, 1], observation_ids=obs_ids[:, 1], frequency_hz=FREQUENCIES_HZ[1])
    oracle = dict(
        observation_ids=obs_ids, scenario_ids=np.array(scen_ids),
        Z_b=z_bg, U_b=u_bg, link_A=link_a, link_T=link_t, link_D=link_d,
        drift=np.zeros_like(ut_all),
    )
    offline = oracle | dict(
        raw_clean=raw_clean, raw_noise=raw_noise,
        chi_fine=chi_fine_all, chi_coarse=chi_coarse_all,
        fine_xy=fine_xy, coarse_xy=points(COARSE_SIDE, WIDTH),
        U_t=ut_all, delta_U=du_all,
    )
    atomic_npz(DATA_DIR / "fit_observations.npz", fit)
    atomic_npz(DATA_DIR / "frequency_holdout.npz", held)
    atomic_npz(DATA_DIR / "oracle_frontend.npz", oracle)
    atomic_npz(DATA_DIR / "offline_truth_and_circuit.npz", offline)
    dump_json(DATA_DIR / "physical_diagnostics.json", diag_rows)
    print(f"Generated 6 paired independent instances in {perf_counter()-t0:.1f}s.", flush=True)
    return fit, held, offline, oracle


def _init_worker():
    global _FIT, _ORACLE, _THREADS
    _THREADS = threadpool_limits(limits=1)
    _FIT = read_npz(DATA_DIR / "fit_observations.npz")
    _ORACLE = read_npz(DATA_DIR / "oracle_frontend.npz")
    w2.validate_observations(_FIT, 0)


def _worker(job):
    scen, method, solver, tag = job
    npz_path = REC_DIR / f"{tag}.npz"
    json_path = REC_DIR / f"{tag}.json"
    if npz_path.is_file() and json_path.is_file():
        return tag, "cached", 0.0
    row, arrays = run_single_arm(
        _FIT, scen, method, solver,
        wall_limit=90.0, iter_limit=180,
        oracle_data=_ORACLE if method == "Oracle" else None,
        checkpoint_iter=120 if solver == SOLVERS[0] else None,
    )
    row["tag"] = tag
    atomic_npz(npz_path, arrays)
    dump_json(json_path, row)
    return tag, f"{row['status']}/{row['stop_reason']}", row["wall_seconds"]


def main():
    REC_DIR.mkdir(parents=True, exist_ok=True)
    fit, held, offline, oracle = generate_independent_dataset()
    scenarios = [str(s) for s in fit["scenario_ids"]]

    jobs = []
    for s_idx, s_name in enumerate(scenarios):
        for method in METHODS:
            for solver in IND_SOLVERS:
                tag = f"{s_name}__{method}__{solver[:2]}__i180"
                jobs.append((s_idx, method, solver, tag))

    t0 = perf_counter()
    print(f"Launching {len(jobs)} independent-phantom runs (6 instances x 6 methods x 2 backends, 180 iter / 90s)...", flush=True)
    with ProcessPoolExecutor(max_workers=5, initializer=_init_worker) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), start=1):
            tag, st, sec = fut.result()
            print(f"[{k:2d}/{len(jobs)}] {tag:55s} {st:25s} {sec:5.1f}s", flush=True)

    hold_models = {False: make_coarse(float(held["frequency_hz"]))}
    rows = []
    with threadpool_limits(limits=1):
        for scen, method, solver, tag in jobs:
            row = json.loads((REC_DIR / f"{tag}.json").read_text())
            arrays = read_npz(REC_DIR / f"{tag}.npz")
            score_arm(row, arrays, fit, held, offline, hold_models)
            row["arrays"] = str((REC_DIR / f"{tag}.npz").relative_to(WS1_DIR))
            atomic_npz(REC_DIR / f"{tag}.npz", arrays)
            dump_json(REC_DIR / f"{tag}.json", row)
            rows.append(row)

    # Summarize per geometry and overall (6 instances)
    summary = []
    for solver in IND_SOLVERS:
        for method in METHODS:
            sub = [r for r in rows if r["method"] == method and r["solver"] == solver]
            per_geom = {}
            for g in GEOMETRIES:
                gsub = [r for r in sub if r["material_id"] == g]
                per_geom[g] = {
                    "mean_l2": float(np.mean([r["material_l2_relative"] for r in gsub])),
                    "std_l2": float(np.std([r["material_l2_relative"] for r in gsub])),
                    "mean_iou": float(np.mean([r["support_iou"] for r in gsub])),
                    "mean_hold": float(np.mean([r["holdout_raw_increment_relative_clean"] for r in gsub])),
                    "std_hold": float(np.std([r["holdout_raw_increment_relative_clean"] for r in gsub])),
                    "max_hold": float(np.max([r["holdout_raw_increment_relative_clean"] for r in gsub])),
                    "pass_count": int(sum(bool(r["scientific_gate_success"]) for r in gsub)),
                }
            summary.append({
                "method": method,
                "solver": solver,
                "mean_l2": float(np.mean([r["material_l2_relative"] for r in sub])),
                "std_l2": float(np.std([r["material_l2_relative"] for r in sub])),
                "mean_iou": float(np.mean([r["support_iou"] for r in sub])),
                "mean_hold": float(np.mean([r["holdout_raw_increment_relative_clean"] for r in sub])),
                "max_hold": float(np.max([r["holdout_raw_increment_relative_clean"] for r in sub])),
                "pass_count": int(sum(bool(r["scientific_gate_success"]) for r in sub)),
                "n_instances": len(sub),
                "mean_wall_seconds": float(np.mean([r["wall_seconds"] for r in sub])),
                "per_geometry": per_geom,
            })

    csv_cols = [
        "scenario_index", "scenario_id", "material_id", "method", "solver",
        "stop_reason", "outer_iterations", "selected_iteration", "wall_seconds",
        "material_l2_relative", "target_interior_l2_relative",
        "background_ghost_l2_over_total_truth", "support_iou",
        "holdout_raw_increment_relative_clean",
        "holdout_common_physics_raw_increment_relative_clean",
        "scientific_gate_success",
    ]
    with (WS1_DIR / "independent_phantoms_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    diag = json.loads((DATA_DIR / "physical_diagnostics.json").read_text())
    dump_json(WS1_DIR / "independent_phantoms_results.json", {
        "budget": {"iteration_limit": 180, "wall_limit_seconds": 90.0},
        "geometries": list(GEOMETRIES),
        "n_seeds_per_geometry": N_SEEDS,
        "physical_diagnostics": diag,
        "summary": summary,
        "rows": rows,
    })

    print(f"\n=== INDEPENDENT PHANTOMS SUMMARY (2 geom x 3 seeds = 6 paired instances, 180 iter / 90s) ===")
    print(f"{'Solver':12s} {'Method':22s} | {'Mean L2':>7s} {'IoU':>6s} {'MeanHold':>9s} {'MaxHold':>8s} {'Pass':>5s} | {'ind01 L2/Hold':>15s} {'ind02 L2/Hold':>15s}")
    for s in summary:
        g1 = s["per_geometry"]["ind01_ccavity_bar"]
        g2 = s["per_geometry"]["ind02_lossy_coreshell"]
        print(f"{s['solver']:12s} {s['method']:22s} | {s['mean_l2']:7.3f} {s['mean_iou']:6.3f} "
              f"{100*s['mean_hold']:8.1f}% {100*s['max_hold']:7.1f}% {s['pass_count']:2d}/6  | "
              f"{g1['mean_l2']:5.3f}/{100*g1['mean_hold']:6.1f}%   {g2['mean_l2']:5.3f}/{100*g2['mean_hold']:6.1f}%")
    print(f"Task A.2 complete in {perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
