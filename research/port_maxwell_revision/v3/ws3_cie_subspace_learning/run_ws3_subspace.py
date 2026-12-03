"""Reproduce the WS3 state and auxiliary-current controls, with sealed submissions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import run_p1_1_cie_subspace_audit as prior
import numpy as np
from scipy.linalg import eigvals, svdvals
from threadpoolctl import threadpool_limits

from generate_p04 import CASES, DATA
from graft_data import COARSE_SIDE, FREQUENCIES_HZ, atomic_npz, make_coarse
from graft_instrument import sym
from graft_refinement import TVPrior, dbim_gn
from graft_solvers import Budget, Deadline, History, RawTerm
from port_maxwell_block import ContractError
import run_classical_graft as w2
from run_dbim_fixture_ablation import refit_five_backgrounds
from run_p04 import FIT_FRONT_DIR, ITERATION_LIMIT, WALL_LIMIT, read_npz

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "subspace_submissions"
FITTED_REFERENCE = "F2_fixed_gls"
ORACLE = "Oracle"
FIT = None
THREADS = None

BETA_SMALL = (.8, .4, .2)
BETA_LARGE = (3., 1.5, .8)
ZERO = (0., 0., 0.)


def analyze_state():
    """Finite beta scan and an all-beta result for a uniform passive specimen."""
    offline = read_npz(DATA / "offline_truth_and_circuit.npz")
    blocks = [w2.make_block(make_coarse(freq), freq, offline["Z_b"][band])
              for band, freq in enumerate(FREQUENCIES_HZ)]
    rows = []
    for band, (freq, block) in enumerate(zip(FREQUENCIES_HZ, blocks, strict=True)):
        green = block.dense_G()
        for idx, (case, *_) in enumerate(CASES):
            chi = offline["chi_coarse"][idx]
            active = np.flatnonzero(chi)
            xs = chi[active]
            iv = np.eye(len(chi))[active]
            beta_rows = []
            for beta in prior.BETA_SWEEP:
                shifted = (xs/(1+beta*xs))[:, None] * (green[active] + beta*iv)
                active_modes = eigvals(shifted[:, active], check_finite=False)
                rho = float(np.max(np.abs(active_modes)))
                norm = float(svdvals(shifted, check_finite=False)[0])
                if beta:
                    alternate = (beta*xs/(1+beta*xs))[:, None] * (iv+green[active]/beta)
                    equivalence = float(np.linalg.norm(alternate-shifted)/np.linalg.norm(shifted))
                else:
                    equivalence = 0.
                beta_rows.append({"beta": beta, "rho": rho, "norm2": norm,
                                  "reparameterization_relative_error": equivalence})
            rows.append(dict(case=case, frequency_hz=freq, beta=beta_rows,
                             smallest_sampled_rho=min(beta_rows, key=lambda r:r["rho"]),
                             smallest_sampled_norm2=min(beta_rows, key=lambda r:r["norm2"])))
            print(f"{case:18s} at {freq/1e6:.0f} MHz: smallest measured rho {rows[-1]['smallest_sampled_rho']['rho']:.6f}",
                  flush=True)

    # Uniform subtarget made from the pure interior of the simulated high-contrast annulus.
    ring_idx = [name for name, *_ in CASES].index("nl02_ring_high")
    chi = 5.
    support = np.flatnonzero(np.isclose(offline["chi_coarse"][ring_idx], chi, atol=1e-12, rtol=0))
    g = blocks[0].dense_G()[np.ix_(support, support)]
    ev = eigvals(g, check_finite=False)
    dominant = ev[np.argmax(ev.real)]
    eigenvalues, eigenvectors = np.linalg.eig(g)
    k = np.argmin(abs(eigenvalues-dominant))
    v = eigenvectors[:, k]
    relative_residual = np.linalg.norm(g@v-dominant*v)/np.linalg.norm(g)
    if chi*dominant.real <= 1 or relative_residual > 1e-12:
        raise RuntimeError("Uniform annulus did not establish the noncontraction condition.")
    material = np.zeros(COARSE_SIDE**2)
    material[support] = chi
    state = blocks[0].state(material)
    voltage_y = blocks[0].forward(material, state) + offline["U_b"][0]
    z = np.linalg.inv(voltage_y)
    min_dissipation = np.linalg.eigvalsh((z+z.conj().T)/2)[0]
    fixture = w2.true_link(offline, 0)
    wave = fixture.predict(voltage_y-offline["U_b"][0])
    max_singular = svdvals(wave)[0]
    affine = 2*chi*(chi*dominant.real-1.)
    constant = (chi*abs(dominant))**2-1.
    check = []
    for beta in prior.BETA_SWEEP:
        lam = chi*(dominant+beta)/(1+beta*chi)
        check.append(dict(beta=beta, abs_eigenvalue=abs(lam),
                          identity_abs_difference=abs((1+beta*chi)**2*(abs(lam)**2-1)-(affine*beta+constant))))
    counterexample = dict(
        source_case="nl02_ring_high", frequency_hz=FREQUENCIES_HZ[0], support_size=len(support),
        uniform_chi=chi, eigenvalue=dominant, eigenpair_residual=relative_residual,
        chi_times_real_eigenvalue=chi*dominant.real, affine_slope=affine, affine_intercept=constant,
        state_relative_residual=state.relative_residual, reciprocal_condition=state.reciprocal_condition,
        min_hermitian_z_eigenvalue=min_dissipation, max_raw_wave_singular_value=max_singular, beta=check,
    )
    w2.dump_json(HERE / "ws3_beta_and_uniform_annulus.json", dict(rows=rows, counterexample=counterexample))
    atomic_npz(HERE / "uniform_annulus_mode.npz", dict(chi=material, support=support, green_restricted=g,
               eigenmode=v, eigenvalue=dominant, wave=wave, target_impedance=z, terminal_current=state.J))


def configs():
    # All size controls share the 100/256 initial phases.
    result = [("DBIM", "dbim", None, ZERO, "native")]
    result.extend(("TSOM", "svd", corner, ZERO, "native") for corner in (10, 12, 14))
    result.extend(("FFT-TSOM", "fourier", corner, ZERO, "native") for corner in (10, 14))
    result.extend(("NIE/CIE", "fourier", corner, beta, "native")
                  for corner in (10, 14) for beta in (BETA_SMALL, BETA_LARGE))
    offline = [
        (solver, space, corner, beta, start)
        for start in ("warm070", "half_truth")
        for solver, space, corner, beta in (
            ("DBIM", "dbim", None, ZERO),
            ("NIE/CIE", "fourier", 10, BETA_SMALL),
            ("NIE/CIE", "fourier", 14, BETA_SMALL),
        )
    ]
    return result, offline


def jobs():
    base, warm = configs()
    names = [name for name, *_ in CASES]
    return [(names.index(case), case, front, *config)
            for case in prior.HARD_CASES for front in (FITTED_REFERENCE, ORACLE)
            for config in (base if front == FITTED_REFERENCE else base+warm)]


def no_tv_jobs():
    names = [name for name, *_ in CASES]
    return [(names.index(case), case, ORACLE, *cfg)
            for case in prior.HARD_CASES
            for cfg in (("DBIM", "dbim", None, ZERO, "native_no_tv"),
                        ("NIE/CIE", "fourier", 10, BETA_SMALL, "native_no_tv"))]


def tag(job):
    _, case, front, solver, _, corner, beta, start = job
    return f"{case}__{front}__{solver.replace('/', '-')}_L{4*(corner or 0)**2}_b{beta[0]}_{start}"


def init_worker():
    global FIT, THREADS
    THREADS = threadpool_limits(limits=1)
    FIT = read_npz(DATA / "fit_observations.npz")
    FIT["raw_obs"][:, 5] = np.nan
    w2.validate_observations(FIT, 0)
    w2.DATA = FIT_FRONT_DIR


def fit_one(job):
    idx, case, front, solver, space, corner, beta, start = job
    name = tag(job)
    if (CANDIDATES / f"{name}.json").is_file() and (CANDIDATES / f"{name}.npz").is_file():
        return name, "cached", 0.
    budget = Budget(WALL_LIMIT, ITERATION_LIMIT)
    map_kind = w2.FRONTS[2 if front == FITTED_REFERENCE else 3]
    adapter = history = None
    error = None
    background_trace = []
    initial = np.zeros(COARSE_SIDE**2, complex)
    if start == "warm070":
        initial.real = .7
    if start == "half_truth":
        # The assigned truth-initialized diagnostic is excluded from the ordinary estimates.
        with np.load(DATA / "offline_truth_and_circuit.npz", allow_pickle=False) as offline:
            initial = .5*offline["chi_coarse"][idx]
    tv_weight = 0. if start == "native_no_tv" else w2.TV_WEIGHT
    phases = tuple((c, b, .001) for c, b in zip((5, 8, corner), beta, strict=True)) if corner else ()
    try:
        adapter = w2.training_front(map_kind, FIT, idx)
        term, seed = adapter.term, adapter.seed
        link = term.link
        if front == FITTED_REFERENCE:
            link, background_trace = refit_five_backgrounds(FIT, idx, link, budget)
            measured = FIT["raw_obs"][idx]
            seed = sym(link.inverse(sym(measured[6])))
            term = RawTerm(measured[:5], measured[6], None, FIT["loads"], link=link, joint=False,
                           separable_covariance=w2.covariance_factors(FIT))
        limits = tuple(float(FIT[k][idx]) for k in ("material_box_real_upper", "material_box_imag_upper"))
        history = History(adapter.block, term, budget, limits, TVPrior((COARSE_SIDE,)*2, tv_weight, w2.TV_EPSILON))
        if space == "dbim":
            stop = dbim_gn(history, initial, link, update_nuisance_every=0)
        else:
            stop = prior.custom_subspace_inverse(history, initial, link, seed,
                                                 space=space, phases=phases, use_cie=any(beta),
                                                 warm_mode="native" if start == "native_no_tv" else start)
    except Deadline:
        stop = "wall_limit"
    except (ContractError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        stop, error = "numerical_failure", f"{type(exc).__name__}: {exc}"
    row = dict(scenario_index=idx, scenario_id=case, front_end=map_kind, front=front,
               solver=solver, phase_sizes=[(2*c)**2 for c, _, _ in phases], beta=list(beta),
               initialization=start, offline_truth_initialization=start == "half_truth", tv_weight=tv_weight,
               stop_reason=stop, error=error, background_fit_trace=background_trace,
               wall_seconds=budget.elapsed(), cpu_seconds=budget.cpu_elapsed(),
               iteration_cap=ITERATION_LIMIT, time_cap_seconds=WALL_LIMIT)
    arrays = dict(chi_initial=initial)
    if history is not None:
        row.update(online_counts=dict(history.count), operator_counts=dict(adapter.block.counts),
                   phases=history.phases, cost_trace=history.points)
    chosen = None if history is None else history.best
    row["status"] = ("NO_VALID_CANDIDATE" if chosen is None else
                     "NUMERICAL_FAILURE_WITH_CANDIDATE" if error else "OK")
    if chosen is not None:
        row.update(selected_iteration=chosen.iteration, selected_training_objective=chosen.objective,
                   selected_training_data_objective=chosen.point.loss,
                   original_state_relative_residual=chosen.state.relative_residual)
        arrays.update(chi=chosen.chi.reshape(COARSE_SIDE, COARSE_SIDE),
                      fit_Z_b=adapter.anchor_z, fit_nominal_Z_b=adapter.nominal_z,
                      fit_link_a=chosen.point.link.A, fit_link_t=chosen.point.link.T, fit_link_d=chosen.point.link.D,
                      fit_predicted_latent_delta=chosen.point.delta, fit_current=chosen.state.J)
    w2.flatten_counts(row)
    atomic_npz(CANDIDATES / f"{name}.npz", arrays)
    w2.dump_json(CANDIDATES / f"{name}.json", row)
    return name, row["status"]+"/"+stop, row["wall_seconds"]


def inverse(workers, *, no_tv=False):
    CANDIDATES.mkdir(exist_ok=True)
    runs = no_tv_jobs() if no_tv else jobs()
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        futures = [pool.submit(fit_one, job) for job in runs]
        for i, future in enumerate(as_completed(futures), 1):
            name, status, seconds = future.result()
            print(f"{i:2d}/{len(runs)} {name} {status} {seconds:.2f}s", flush=True)
    print(f"Saved all declared submissions in {perf_counter()-started:.1f} s.", flush=True)


def score_subspace():
    out = HERE / "subspace_reconstructions"
    out.mkdir(exist_ok=True)
    fit = read_npz(DATA / "fit_observations.npz")
    hold = read_npz(DATA / "frequency_holdout.npz")
    offline = read_npz(DATA / "offline_truth_and_circuit.npz")
    hold_models = {False: make_coarse(float(hold["frequency_hz"]))}
    rows = []
    for job in jobs()+no_tv_jobs():
        name = tag(job)
        row = json.loads((CANDIDATES / f"{name}.json").read_text())
        row.setdefault("tv_weight", w2.TV_WEIGHT)
        arrays = read_npz(CANDIDATES / f"{name}.npz")
        try:
            w2.score(row, arrays, fit, hold, offline, hold_models)
            row["offline_scoring_status"] = "OK" if bool(arrays["valid_reconstruction"]) else row["status"]
        except (ContractError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row["offline_scoring_status"] = "SCORING_FAILURE"
            row["offline_error"] = f"{type(exc).__name__}: {exc}"
        atomic_npz(out / f"{name}.npz", arrays)
        row["arrays"] = str((out / name).relative_to(HERE)) + ".npz"
        rows.append(row)
    w2.dump_json(HERE / "ws3_subspace_inverse.json", rows)
    print(f"Scored {len(rows)} sealed predictions.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("projection", "beta", "fit", "fit-no-tv", "score"))
    parser.add_argument("--workers", default=2, type=int)
    cfg = parser.parse_args()
    if cfg.mode in ("fit", "fit-no-tv"):
        inverse(cfg.workers,no_tv=cfg.mode=="fit-no-tv")
    else:
        with threadpool_limits(limits=1):
            if cfg.mode == "projection":
                w2.dump_json(HERE / "ws3_subspace_projections.json", prior.audit_subspace_floor())
            elif cfg.mode == "beta":
                analyze_state()
            else:
                score_subspace()


if __name__ == "__main__":
    main()
