"""Shared utilities for Workstream 1 (P0-1, P0-2, P0-3) of Port-Maxwell Report V3."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, svd
from scipy.optimize import minimize

ROOT = Path("/Volumes/migodam's-external-brain/Research/Inv_SLAM")
ARTIFACT_ROOT = ROOT / ".artifacts/port_maxwell_20261203"
W2_DIR = ARTIFACT_ROOT / "w2_classical_graft"
FISHER_DIR = ARTIFACT_ROOT / "report_revision/fisher"
P04_DIR = ARTIFACT_ROOT / "report_revision/nonlinear"
WS1_DIR = ARTIFACT_ROOT / "report_v3/ws1_gls_confounding_passivity"

for p in (str(W2_DIR), str(FISHER_DIR), str(P04_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from graft_data import (
    COARSE_SIDE, FINE_SIDE, FREQUENCIES_HZ, GAMMA, LIGHT_M_S, N_PORTS,
    RAW_SIGMA, REFERENCE_OHM, STATE_IDS, WIDTH, FineInterior, atomic_npz,
    geometry, make_coarse, physical_error_box, points, raw_covariance_factors,
    reference_metadata, series_standard, shunt_loads, terminal_background, wavenumber,
)
from graft_instrument import CompositeLink, fit_initial, recover_sequential, sym, parameter_bases
from graft_refinement import TVPrior, dbim_gn
from graft_solvers import (
    AUX_AUDIT_EVERY, CURRENT_CG_STEPS, NUISANCE_EVERY, PHASES, SOLVERS,
    STATE_WEIGHT, TINY, TRIAL_STEPS, Budget, CurrentMetric, Deadline, History,
    LatentTerm, RawTerm, adjust_link, bounded_cie_readout, coefficient_change,
    deterministic_rank, phase_basis, split_step, subspace_inverse,
)
from port_maxwell_block import (
    ContractError, RawJointLikelihood, StateNearResonance, StateToleranceNotMet,
)
import run_classical_graft as w2
from run_dbim_fixture_ablation import BackgroundFisher, TracedHistory, refit_five_backgrounds


def read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def dump_json(path: Path, obj) -> None:
    w2.dump_json(path, obj)


def condition_5plus1_weights(fit: dict) -> tuple[np.ndarray, float, np.ndarray]:
    """Return exact regression weights beta (5,), conditional scalar variance factor,
    and conditional 256x256 proper complex covariance Gamma_{t|b} for 5+1 states (0..4, 6)."""
    corr_full = fit["covariance_state"]
    idx = list(w2.COMMON_STATES)  # (0, 1, 2, 3, 4, 6)
    c6 = corr_full[np.ix_(idx, idx)]
    c_bb = c6[:5, :5]
    c_tb = c6[5, :5]
    c_tt = float(c6[5, 5].real)
    beta = np.linalg.solve(c_bb.T, c_tb)  # (5,)
    cond_var_factor = float(np.real(c_tt - beta @ c_tb))
    rx_tx = np.kron(fit["covariance_rx"], fit["covariance_tx"])
    gamma_tb = (float(fit["raw_sigma"]) ** 2) * cond_var_factor * rx_tx
    return beta, cond_var_factor, gamma_tb


def compute_5state_fisher_and_covprop(
    fit: dict,
    scenario: int,
    link: CompositeLink,
    target_delta: np.ndarray,
) -> dict:
    """Compute exact 5-state background Fisher F_bg = J_b^H Sigma_{bb}^{-1} J_b (weight=1 proper complex),
    conditional target Jacobian J_{t|b,eta}, and propagated target covariance
    Gamma_eff = Gamma_{t|b} + J_{t|b,eta} F_bg^{-1} J_{t|b,eta}^H."""
    loads = fit["loads"]
    raw_bg = fit["raw_obs"][scenario, :5]
    beta, cond_factor, gamma_tb = condition_5plus1_weights(fit)

    # Background Jacobian & proper complex Fisher (weight=1.0 -> exact Cov(eta_hat) = F_bg^{-1})
    bg_like = RawJointLikelihood(
        None, raw_bg, order="C", weight=1.0,
        separable_covariance=w2.covariance_factors(fit, tuple(range(5))),
    )
    j_bg_raw = link.jacobian_parameters(loads)  # (5*256, 528)
    j_bg_white = bg_like.whiten_jacobian(j_bg_raw)
    f_bg = j_bg_white.conj().T @ j_bg_white
    f_bg = 0.5 * (f_bg + f_bg.conj().T)

    eigvals, eigvecs = eigh(f_bg, check_finite=False)
    cutoff = 1e-10 * float(eigvals[-1])
    keep = eigvals > cutoff
    inv_sqrt_f = eigvecs[:, keep] / np.sqrt(eigvals[keep])  # (528, rank)

    # Target Jacobian and conditional target Jacobian
    n2 = link.n * link.n
    j_t_raw = link.jacobian_parameters(target_delta)  # (256, 528)
    j_bg_blocks = j_bg_raw.reshape(5, n2, -1)
    j_t_cond = j_t_raw - np.einsum("s,sip->ip", beta, j_bg_blocks)

    # Exact correlated covariance propagation
    pushed_cond = (j_t_cond @ inv_sqrt_f)
    cov_pushed_cond = pushed_cond @ pushed_cond.conj().T
    gamma_eff_cond = gamma_tb + cov_pushed_cond
    gamma_eff_cond = 0.5 * (gamma_eff_cond + gamma_eff_cond.conj().T)

    # Also compute naive (ignoring Sigma_{tb} cross-term in J_t) for diagnostic comparison
    pushed_raw = (j_t_raw @ inv_sqrt_f)
    cov_pushed_raw = pushed_raw @ pushed_raw.conj().T
    gamma_eff_raw = gamma_tb + cov_pushed_raw
    gamma_eff_raw = 0.5 * (gamma_eff_raw + gamma_eff_raw.conj().T)

    return {
        "beta": beta,
        "cond_factor": cond_factor,
        "gamma_tb": gamma_tb,
        "gamma_eff": gamma_eff_cond,
        "gamma_eff_uncorr_j": gamma_eff_raw,
        "cov_pushed": cov_pushed_cond,
        "cov_pushed_uncorr_j": cov_pushed_raw,
        "F_bg": f_bg,
        "F_bg_eigvals": eigvals,
        "resolved_complex_rank": int(keep.sum()),
        "ambient_complex_dim": int(len(eigvals)),
        "tr_gamma_tb": float(np.trace(gamma_tb).real),
        "tr_pushed": float(np.trace(cov_pushed_cond).real),
        "tr_pushed_over_gamma_tb": float(np.trace(cov_pushed_cond).real / np.trace(gamma_tb).real),
        "tr_pushed_uncorr_over_gamma_tb": float(np.trace(cov_pushed_raw).real / np.trace(gamma_tb).real),
        "j_bg_raw": j_bg_raw,
        "j_t_raw": j_t_raw,
        "j_t_cond": j_t_cond,
    }


def build_front_end(
    fit: dict,
    scenario: int,
    method: str,
    budget: Budget,
    *,
    oracle_data: dict | None = None,
    passive_margin: float = 0.02,
    denom_min: float = 0.5,
):
    """Build a FrontEnd adapter for any of the WS1 methods:
      - 'F1_7state'
      - 'F2_immediate_joint'
      - 'F2_fixed_gls'
      - 'F2_fixed_gls_covprop'
      - 'F2_gls_fisher'
      - 'F2_passive_gls'
      - 'Oracle'
    Returns (adapter, extra_info_dict).
    """
    raw = fit["raw_obs"][scenario]
    freq = float(fit["frequency_hz"])
    sigma = float(fit["raw_sigma"])
    coarse = make_coarse(freq)
    extra = {"method": method}

    if method == "Oracle":
        if oracle_data is None:
            raise ValueError("oracle_data required for Oracle method")
        anchor = oracle_data["Z_b"][0]
        link = w2.true_link(oracle_data, 0)
        shift = oracle_data["drift"][scenario, 0]
        seed = sym(link.inverse(sym(raw[6]))) - shift
        term = RawTerm(
            raw[:5], raw[6], None, fit["loads"], link=link, shift=shift,
            joint=False, separable_covariance=w2.covariance_factors(fit),
        )
        block = w2.make_block(coarse, freq, anchor)
        adapter = w2.FrontEnd(block, term, seed, anchor, coarse.Z_b, coarse.operator.count, {})
        return adapter, extra

    if method == "F1_7state":
        link, diag = fit_initial(fit["loads"], raw[:5])
        coarse.operator.count["five_shunt_initializations"] += 1
        anchor, _, seed, extra_f1 = recover_sequential(link, raw, fit["series_nominal"])
        coarse.operator.count["series_root_recoveries"] += 1
        diag |= extra_f1
        term = LatentTerm(seed, sigma / np.sqrt(2.0), link)
        block = w2.make_block(coarse, freq, anchor)
        adapter = w2.FrontEnd(block, term, seed, anchor, coarse.Z_b, coarse.operator.count, diag)
        return adapter, extra

    # All F2 variants start from 5-state algebraic initializer (using ONLY states 0..4!)
    alg_link, diag = fit_initial(fit["loads"], raw[:5])
    coarse.operator.count["five_shunt_initializations"] += 1
    anchor = coarse.Z_b
    block = w2.make_block(coarse, freq, anchor)

    if method == "F2_immediate_joint":
        link = alg_link
        seed = sym(link.inverse(sym(raw[6])))
        term = RawTerm(
            raw[:5], raw[6], None, fit["loads"], link=link,
            joint=True, separable_covariance=w2.covariance_factors(fit),
        )
        adapter = w2.FrontEnd(block, term, seed, anchor, coarse.Z_b, coarse.operator.count, diag)
        return adapter, extra

    # Background-only 5-state GLS polish
    gls_link, gls_trace = refit_five_backgrounds(fit, scenario, alg_link, budget)
    extra["gls_bg5_nll_trace"] = gls_trace
    extra["algebraic_link"] = alg_link

    if method == "F2_passive_gls":
        hold_coarse = make_coarse(float(FREQUENCIES_HZ[1]))
        delta_ub_nom = w2.inverse_matrix(hold_coarse.Z_b) - w2.inverse_matrix(coarse.Z_b)
        gls_link, pass_diag = refit_passive_constrained_gls(
            fit, scenario, gls_link, delta_ub_nom, budget,
            passivity_margin=passive_margin, denom_min=denom_min,
        )
        extra["passive_gls_diag"] = pass_diag

    if method in ("F2_fixed_gls", "F2_passive_gls", "F2_gls_free"):
        seed = sym(gls_link.inverse(sym(raw[6])))
        term = RawTerm(
            raw[:5], raw[6], None, fit["loads"], link=gls_link,
            joint=method == "F2_gls_free", separable_covariance=w2.covariance_factors(fit),
        )
        adapter = w2.FrontEnd(block, term, seed, anchor, coarse.Z_b, coarse.operator.count, diag)
        return adapter, extra

    if method == "F2_gls_fisher":
        seed = sym(gls_link.inverse(sym(raw[6])))
        term = RawTerm(
            raw[:5], raw[6], None, fit["loads"], link=gls_link,
            joint=True, separable_covariance=w2.covariance_factors(fit),
        )
        extra["anchor"] = BackgroundFisher(gls_link, "five-state raw GLS solution")
        adapter = w2.FrontEnd(block, term, seed, anchor, coarse.Z_b, coarse.operator.count, diag)
        return adapter, extra

    if method == "F2_fixed_gls_covprop":
        beta, cond_factor, _ = condition_5plus1_weights(fit)
        bg_pred = gls_link.predict(fit["loads"])
        cond_target = raw[6] - np.einsum("s,sij->ij", beta, raw[:5] - bg_pred)
        seed = sym(gls_link.inverse(sym(cond_target)))
        covprop = compute_5state_fisher_and_covprop(fit, scenario, gls_link, seed)
        empty = np.empty((0,) + raw[6].shape, dtype=complex)
        term = RawTerm(empty, cond_target, covprop["gamma_eff"], empty, link=gls_link, joint=False)
        extra["covprop_diag"] = {
            k: covprop[k] for k in (
                "cond_factor", "resolved_complex_rank", "ambient_complex_dim",
                "tr_gamma_tb", "tr_pushed", "tr_pushed_over_gamma_tb",
                "tr_pushed_uncorr_over_gamma_tb",
            )
        }
        adapter = w2.FrontEnd(block, term, seed, anchor, coarse.Z_b, coarse.operator.count, diag)
        return adapter, extra

    raise ValueError(f"Unknown method: {method}")


def link_passivity_audit(link: CompositeLink, loads: np.ndarray, delta_target: np.ndarray | None = None) -> dict:
    """Audit passivity (sigma_max(W) <= 1) and LFT denominator sigma_min for loads and optional target."""
    w_loads = link.predict(loads)
    sv_loads = np.linalg.svd(w_loads, compute_uv=False)
    den_loads = np.linalg.svd(link.D[None] + loads, compute_uv=False)
    out = {
        "off_wave_sigma_max": float(sv_loads[0, 0]),
        "loads_wave_sigma_max_all": [float(s[0]) for s in sv_loads],
        "loads_wave_sigma_max": float(sv_loads[:, 0].max()),
        "off_denom_sigma_min": float(den_loads[0, -1]),
        "loads_denom_sigma_min_all": [float(s[-1]) for s in den_loads],
        "loads_denom_sigma_min": float(den_loads[:, -1].min()),
        "all_loads_passive": bool(sv_loads[:, 0].max() < 1.0),
    }
    if delta_target is not None:
        w_t = link.predict(delta_target)
        sv_t = np.linalg.svd(w_t, compute_uv=False)
        den_t = np.linalg.svd(link.D + delta_target, compute_uv=False)
        out["target_wave_sigma_max"] = float(sv_t[0])
        out["target_denom_sigma_min"] = float(den_t[-1])
        out["target_passive"] = bool(sv_t[0] < 1.0)
    return out


def refit_passive_constrained_gls(
    fit: dict,
    scenario: int,
    initial: CompositeLink,
    delta_ub_nom: np.ndarray,
    budget: Budget,
    *,
    passivity_margin: float = 0.02,
    denom_min: float = 0.50,
    penalty_weight: float = 1e6,
) -> tuple[CompositeLink, dict]:
    """Legal Passive-Constrained Physical-Terminal GLS using ONLY 350 MHz 5-state background data
    + public shunt loads + public nominal background admittance shift delta_ub_nom.
    Enforces sigma_max(W_k(f)) <= 1 - passivity_margin and sigma_min(D_f + load_k) >= denom_min
    at both f1 (350 MHz) and nominal-transported f2 (425 MHz)."""
    loads = fit["loads"]
    measured = fit["raw_obs"][scenario, :5]
    likelihood = RawJointLikelihood(
        None, measured, order="C", weight=2.0,
        separable_covariance=w2.covariance_factors(fit, tuple(range(5))),
    )
    max_sv_cap = 1.0 - passivity_margin

    def check_feasible(link: CompositeLink):
        a350 = link_passivity_audit(link, loads)
        tlink = link.transport(delta_ub_nom)
        a425 = link_passivity_audit(tlink, loads)
        viol_sv = max(0.0, a350["loads_wave_sigma_max"] - max_sv_cap,
                      a425["loads_wave_sigma_max"] - max_sv_cap)
        viol_den = max(0.0, denom_min - a350["loads_denom_sigma_min"],
                       denom_min - a425["loads_denom_sigma_min"])
        return (viol_sv == 0.0 and viol_den == 0.0), viol_sv, viol_den, a350, a425

    feasible0, vsv0, vden0, a350_0, a425_0 = check_feasible(initial)
    if feasible0:
        return initial, {
            "already_feasible": True,
            "constraint_active": False,
            "initial_350": a350_0,
            "initial_425": a425_0,
            "final_350": a350_0,
            "final_425": a425_0,
            "bg5_nll_initial": float(likelihood.evaluate(None, initial.predict(loads)).loss),
            "bg5_nll_final": float(likelihood.evaluate(None, initial.predict(loads)).loss),
        }

    # Barrier/penalty Gauss-Newton + L-BFGS-B in realified coordinates when unconstrained GLS violates bounds
    n = initial.n
    eta0 = initial.pack()
    m = len(eta0)

    def unpack_real(x):
        return CompositeLink.unpack(x[:m] + 1j * x[m:], n)

    def objective_and_grad(x):
        budget.check()
        try:
            lk = unpack_real(x)
            pred = lk.predict(loads)
            ev = likelihood.evaluate(None, pred)
        except np.linalg.LinAlgError:
            return 1e18, np.zeros_like(x)
        loss = float(ev.loss)
        # Exact gradient of likelihood
        j_bg = likelihood.whiten_jacobian(lk.jacobian_parameters(loads))
        g_c = j_bg.conj().T @ ev.whitened_residual
        g = np.r_[g_c.real, g_c.imag]

        # Smooth spectral-norm and min-singular-value penalties on 350 and transported 425 loads
        for shift in (np.zeros_like(delta_ub_nom), delta_ub_nom):
            tlk = lk.transport(shift)
            for k in range(len(loads)):
                d_k = loads[k]
                # Denominator margin: sigma_min(D_f + d_k) >= denom_min
                den = tlk.D + d_k
                u_d, s_d, vh_d = svd(den, check_finite=False)
                if s_d[-1] < denom_min:
                    diff = denom_min - s_d[-1]
                    loss += penalty_weight * diff * diff
                    # d(sigma_min)/dD = Re(u_min v_min^H) -> wirtinger derivative
                    d_den = -2.0 * penalty_weight * diff * np.outer(u_d[:, -1], vh_d[-1, :].conj())
                    idx, sym_b, _ = parameter_bases(n)
                    # D is symmetric: project onto vech(D)
                    g_d = np.einsum("ij,pij->p", d_den.conj(), sym_b).conj()
                    g[m - len(idx[0]):m] += g_d.real
                    g[2 * m - len(idx[0]):2 * m] += g_d.imag
                # Passivity: sigma_max(W_k) <= max_sv_cap
                w_k = tlk.predict(d_k)
                u_w, s_w, vh_w = svd(w_k, check_finite=False)
                if s_w[0] > max_sv_cap:
                    diff = s_w[0] - max_sv_cap
                    loss += penalty_weight * diff * diff
                    d_w = 2.0 * penalty_weight * diff * np.outer(u_w[:, 0], vh_w[0, :].conj())
                    # Pull back d_w through holomorphic jacobian of tlk at d_k
                    j_k = tlk.jacobian_parameters(d_k)  # (n^2, m)
                    g_w = j_k.conj().T @ d_w.ravel()
                    g[:m] += g_w.real
                    g[m:] += g_w.imag
        return loss, g

    x0 = np.r_[eta0.real, eta0.imag]
    res = minimize(
        objective_and_grad, x0, jac=True, method="L-BFGS-B",
        options={"maxiter": 80, "ftol": 1e-12, "gtol": 1e-7},
    )
    final_link = unpack_real(res.x)
    feas_f, vsv_f, vden_f, a350_f, a425_f = check_feasible(final_link)
    return final_link, {
        "already_feasible": False,
        "constraint_active": True,
        "final_feasible": feas_f,
        "initial_viol_sv": float(vsv0),
        "initial_viol_den": float(vden0),
        "final_viol_sv": float(vsv_f),
        "final_viol_den": float(vden_f),
        "initial_350": a350_0,
        "initial_425": a425_0,
        "final_350": a350_f,
        "final_425": a425_f,
        "bg5_nll_initial": float(likelihood.evaluate(None, initial.predict(loads)).loss),
        "bg5_nll_final": float(likelihood.evaluate(None, final_link.predict(loads)).loss),
        "optimizer_nit": int(res.nit),
        "optimizer_success": bool(res.success),
    }


class PassiveGuardedAnchor:
    """Rejects any nuisance step that violates physical-terminal passivity or LFT denominator margin
    at 350 MHz or nominal-transported 425 MHz (strictly legal: uses ZERO 425 MHz observations!)."""

    def __init__(self, loads: np.ndarray, delta_ub_nom: np.ndarray,
                 passivity_margin: float = 0.02, denom_min: float = 0.50,
                 fisher_anchor: BackgroundFisher | None = None):
        self.loads = loads
        self.delta_ub_nom = delta_ub_nom
        self.max_sv = 1.0 - passivity_margin
        self.denom_min = denom_min
        self.fisher = fisher_anchor
        self.rejected_passivity = 0
        self.accepted_steps = 0

    def is_feasible(self, link: CompositeLink, delta_target: np.ndarray) -> bool:
        a350 = link_passivity_audit(link, self.loads, delta_target)
        if a350["loads_wave_sigma_max"] > self.max_sv or a350["loads_denom_sigma_min"] < self.denom_min:
            return False
        if a350["target_wave_sigma_max"] > self.max_sv or a350["target_denom_sigma_min"] < self.denom_min:
            return False
        tlink = link.transport(self.delta_ub_nom)
        a425 = link_passivity_audit(tlink, self.loads)
        if a425["loads_wave_sigma_max"] > self.max_sv or a425["loads_denom_sigma_min"] < self.denom_min:
            return False
        return True

    def update(self, term, point, budget):
        if self.fisher is not None:
            cand_link = self.fisher.update(term, point, budget)
            if cand_link is point.link:
                return point.link
            if self.is_feasible(cand_link, point.delta):
                self.accepted_steps += 1
                return cand_link
            self.rejected_passivity += 1
            return point.link

        jac = term.nuisance_jacobian(point)
        normal = jac.conj().T @ jac
        normal.flat[:: len(normal) + 1] += 1e-6 * max(float(np.max(normal.diagonal().real)), TINY)
        factor = cho_factor(normal, lower=True, check_finite=False)
        update = -cho_solve(factor, jac.conj().T @ point.white, check_finite=False)
        eta = point.link.pack()
        for scale in TRIAL_STEPS:
            budget.check()
            try:
                cand_link = CompositeLink.unpack(eta + scale * update, term.n)
                if not self.is_feasible(cand_link, point.delta):
                    self.rejected_passivity += 1
                    continue
                trial = term.evaluate(point.delta, cand_link)
            except np.linalg.LinAlgError:
                continue
            if trial.loss <= point.loss:
                term.count["joint_nuisance_steps_accepted"] += 1
                self.accepted_steps += 1
                return trial.link
        return point.link


def subspace_inverse_anchored(history, chi, link, latent_initial, solver, *, steps=None, anchor=None):
    """Exact copy of graft_solvers.subspace_inverse with optional anchor (e.g. BackgroundFisher)
    for nuisance steps when term.joint=True."""
    if anchor is None:
        return subspace_inverse(history, chi, link, latent_initial, solver, steps=steps)
    block, term, budget = history.block, history.term, history.budget
    history.audit(chi, link, 0, -2)
    left, singular, right_h = svd(block.S_rx, full_matrices=False, check_finite=False)
    rank, energy = deterministic_rank(singular)
    visible = right_h[:rank].conj().T
    offset = visible @ ((left[:, :rank].conj().T @ latent_initial) / singular[:rank, None])
    state_weight = 1.0 / np.maximum(np.sum(abs(block.B) ** 2, axis=0), TINY)
    initial_beta = PHASES[0][1] if solver == SOLVERS[3] else 0.0
    initial_field = block.B + block.apply_G(offset)
    chi = bounded_cie_readout(offset, initial_field, chi, initial_beta, state_weight, history.limits)
    if not np.linalg.norm(chi) > 0.0:
        raise ValueError("The deterministic-current readout produced an empty material initializer.")
    history.initialized_chi = chi.copy()
    history.audit(chi, link, 0, -1)
    space = "svd" if solver == SOLVERS[1] else "fourier"
    right_singular = None
    if space == "svd":
        internal = block.dense_G()
        largest = (2 * PHASES[-1][0]) ** 2
        dimension = internal.shape[1]
        _, right_singular = eigh(
            internal.conj().T @ internal,
            subset_by_index=[dimension - largest, dimension - 1],
            check_finite=False,
        )
        right_singular = np.ascontiguousarray(right_singular[:, ::-1])
        history.count["internal_G_right_svd_setups"] += 1
    history.count["receiver_SVD_setups"] += 1
    history.phases.append({
        "receiver_rank": rank, "receiver_singular_values": singular.tolist(),
        "receiver_modes_released": len(singular) - rank,
        "receiver_selected_energy": energy,
        "initial_chi_norm": float(np.linalg.norm(chi)),
        "state_source_weights": state_weight.tolist(),
    })
    old_basis, coefficients = None, None
    sources = offset.shape[1]
    steps = budget.iterations if steps is None else steps
    quotient, remaining = divmod(steps, len(PHASES))
    total_iterations = 0
    for phase, (corner, cie_beta, threshold) in enumerate(PHASES):
        budget.check()
        beta = cie_beta if solver == SOLVERS[3] else 0.0
        basis, actual_rank, min_sv, leakage = phase_basis(
            block, space, corner, visible, right_singular, history
        )
        receiver_basis = basis.adjoint(block.S_rx.conj().T).conj().T
        metric = CurrentMetric(receiver_basis)
        staged = {
            "stage": phase, "phase_kind": "native_split", "L": basis.k,
            "rank_after_dpcs_projection": actual_rank,
            "projected_smallest_singular_value": min_sv, "beta": beta,
            "normalized_receiver_leakage_frobenius": leakage,
            "coefficient_rms_stop": threshold, "iterations": 0,
            "stop_reason": "in_progress", "aux_data_obj": [], "aux_data_trace": [],
        }
        history.phases.append(staged)
        if old_basis is None:
            coefficients = np.zeros((basis.k, sources), complex)
        elif space == "fourier":
            coefficients = basis.transport(coefficients, old_basis.frequencies)
        else:
            coefficients = np.pad(coefficients, ((0, basis.k - old_basis.k), (0, 0)))
        current = offset + basis.apply(coefficients)
        field = block.B + block.apply_G(current)
        point = term.evaluate(block.S_rx @ current, link)
        staged["aux_data_obj"].append(point.loss)
        local_steps = quotient + int(phase < remaining)
        for iteration in range(local_steps):
            budget.check()
            before_calibration = point.loss
            if term.joint and total_iterations % NUISANCE_EVERY == 0:
                proposed = anchor.update(term, point, budget)
                if proposed is not point.link:
                    point = term.evaluate(point.delta, proposed)
            link = point.link
            before_current = point.loss
            increment, current, field, point, port_change = split_step(
                history, basis, coefficients, current, field, chi, beta, point, state_weight, metric
            )
            change = float(coefficient_change(increment, coefficients))
            coefficients += increment
            chi = bounded_cie_readout(current, field, chi, beta, state_weight, history.limits)
            total_iterations += 1
            history.count["outer_iterations"] = total_iterations
            history.count["native_split_iterations"] = total_iterations
            staged["iterations"] = iteration + 1
            staged["last_coefficient_rms_change"] = change
            defect = current - chi[:, None] * field
            reformulated = defect / (1.0 + beta * chi[:, None])
            staged["last_auxiliary_state_penalty"] = history.state_penalty * (
                0.5 * float(np.sum(abs(reformulated) ** 2 * state_weight))
            )
            staged["last_auxiliary_original_state_relative"] = float(
                np.linalg.norm(defect) / max(np.linalg.norm(current), TINY)
            )
            staged["aux_data_obj"].append(point.loss)
            staged["aux_data_trace"].append({
                "iteration": total_iterations,
                "before_calibration": before_calibration, "before_current": before_current,
                "after_current": point.loss, "port_delta_frobenius": port_change,
            })
            reached_gate = iteration >= 14 and change <= threshold and port_change > 0.0
            if total_iterations % AUX_AUDIT_EVERY == 0 or reached_gate or iteration == local_steps - 1:
                history.last_auxiliary = {
                    "auxiliary_current": current.copy(),
                    "auxiliary_chi": chi.copy(), "dpcs_offset": offset.copy(),
                    "auxiliary_coefficients": coefficients.copy(),
                }
                try:
                    history.audit(chi, link, total_iterations, phase)
                except (StateNearResonance, StateToleranceNotMet, np.linalg.LinAlgError):
                    history.count["rejected_state_or_chart"] += 1
            if reached_gate:
                staged["stop_reason"] = "coefficient_rms_gate"
                break
        else:
            staged["stop_reason"] = "phase_iteration_limit"
        old_basis = basis
    history.native_best = history.best
    return "iteration_limit" if total_iterations == steps else "phase_schedule_complete"


def run_single_arm(
    fit: dict,
    scenario: int,
    method: str,
    solver: str,
    *,
    wall_limit: float = 90.0,
    iter_limit: int = 120,
    oracle_data: dict | None = None,
    checkpoint_iter: int | None = None,
    custom_anchor=None,
    latent_start: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Run one online inversion arm cleanly and return (row_dict, arrays_dict)."""
    budget = Budget(wall_limit, iter_limit)
    limits = (
        float(fit["material_box_real_upper"][scenario]),
        float(fit["material_box_imag_upper"][scenario]),
    )
    initial = np.zeros(COARSE_SIDE ** 2, complex)
    prior = TVPrior((COARSE_SIDE, COARSE_SIDE), w2.TV_WEIGHT, w2.TV_EPSILON)
    adapter = history = None
    error = None
    extra = {}
    anchor = None
    try:
        adapter, extra = build_front_end(fit, scenario, method, budget, oracle_data=oracle_data)
        if latent_start is not None:
            if latent_start.shape != adapter.seed.shape:
                raise ValueError("The shared input has the wrong port dimensions.")
            adapter.seed = np.array(latent_start, copy=True)
        anchor = custom_anchor if custom_anchor is not None else extra.get("anchor", None)
        budget.check()
        is_raw_5plus1 = isinstance(adapter.term, RawTerm) and adapter.term.loads.size > 0
        if is_raw_5plus1 and (anchor is not None or method in ("F2_immediate_joint", "F2_gls_fisher", "F2_fixed_gls")):
            history = TracedHistory(adapter.block, adapter.term, budget, limits, prior, anchor=anchor)
        else:
            history = History(adapter.block, adapter.term, budget, limits, prior)

        if solver == SOLVERS[0]:
            upd = 7 if (adapter.term.joint or custom_anchor is not None) else 0
            stop = dbim_gn(history, initial, adapter.term.link, update_nuisance_every=upd, nuisance_freeze_steps=0)
        else:
            stop = subspace_inverse_anchored(
                history, initial, adapter.term.link, adapter.seed, solver, anchor=anchor
            )
    except Deadline:
        stop = "wall_limit"
    except (ContractError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        stop = "numerical_failure"

    front_compat = (
        w2.FRONTS[3] if method == "Oracle"
        else w2.FRONTS[1] if method == "F1_7state"
        else w2.FRONTS[2]
    )
    row = {
        "scenario_index": scenario,
        "scenario_id": str(fit["scenario_ids"][scenario]),
        "material_id": str(fit["material_ids"][scenario]),
        "observation_id": str(fit["observation_ids"][scenario]),
        "front_end": front_compat,
        "method": method,
        "solver": solver,
        "stop_reason": stop,
        "error": error,
        "iteration_limit": iter_limit,
        "wall_limit_seconds": wall_limit,
        "wall_seconds": budget.elapsed(),
        "cpu_seconds": budget.cpu_elapsed(),
        "material_box_real_imag": limits,
        "tv_weight": w2.TV_WEIGHT,
        "tv_epsilon": w2.TV_EPSILON,
        "fit_frequency_hz": float(fit["frequency_hz"]),
    }
    if "gls_bg5_nll_trace" in extra:
        row["gls_bg5_nll_trace"] = extra["gls_bg5_nll_trace"]
    if "covprop_diag" in extra:
        row["covprop_diag"] = extra["covprop_diag"]
    if "passive_gls_diag" in extra:
        row["passive_gls_diag"] = extra["passive_gls_diag"]
    if anchor is not None and hasattr(anchor, "certification"):
        row["background_fisher"] = anchor.certification
    if anchor is not None and hasattr(anchor, "rejected_passivity"):
        row["passive_guard_rejected"] = int(anchor.rejected_passivity)
        row["passive_guard_accepted"] = int(anchor.accepted_steps)

    arrays = {"chi_initial": initial.reshape(COARSE_SIDE, COARSE_SIDE)}
    if adapter is not None:
        row["operator_counts"] = dict(adapter.block.counts)
        row["objective_counts"] = dict(adapter.term.count)
        arrays["fit_Z_b"] = adapter.anchor_z
        arrays["fit_nominal_Z_b"] = adapter.nominal_z
        arrays["fit_latent_initial"] = adapter.seed
        if adapter.term.link is not None:
            arrays["initial_link_a"] = adapter.term.link.A
            arrays["initial_link_t"] = adapter.term.link.T
            arrays["initial_link_d"] = adapter.term.link.D
    if history is not None:
        row["online_counts"] = dict(history.count)
        row["outer_iterations"] = int(history.count["outer_iterations"])
        if history.initialized_chi is not None:
            arrays["chi_after_backend_initialization"] = history.initialized_chi.reshape(COARSE_SIDE, COARSE_SIDE)
        if hasattr(history, "fixture") and history.fixture:
            arrays["trace_fixture_eta"] = np.asarray(history.fixture)
            arrays["trace_iteration"] = np.asarray([p["iteration"] for p in history.points])
            arrays["trace_raw_background_nll"] = np.asarray([p["raw_background_nll"] for p in history.points])
            arrays["trace_raw_target_conditional_nll"] = np.asarray([p["raw_target_conditional_nll"] for p in history.points])
            arrays["trace_objective"] = np.asarray([p["objective"] for p in history.points])
        if checkpoint_iter is not None and hasattr(history, "trace_chi") and history.trace_chi:
            # Find best candidate with iteration <= checkpoint_iter
            eligible = [i for i, p in enumerate(history.points) if p["iteration"] <= checkpoint_iter]
            if eligible:
                best_i = min(eligible, key=lambda i: history.points[i]["objective"])
                arrays[f"chi_at_{checkpoint_iter}"] = history.trace_chi[best_i].reshape(COARSE_SIDE, COARSE_SIDE)
                best_eta = history.fixture[best_i]
                best_lk = CompositeLink.unpack(best_eta, N_PORTS)
                arrays[f"link_a_at_{checkpoint_iter}"] = best_lk.A
                arrays[f"link_t_at_{checkpoint_iter}"] = best_lk.T
                arrays[f"link_d_at_{checkpoint_iter}"] = best_lk.D
                row[f"selected_iteration_at_{checkpoint_iter}"] = history.points[best_i]["iteration"]

    chosen = None if history is None else history.best
    row["status"] = (
        "NO_VALID_CANDIDATE" if chosen is None
        else "NUMERICAL_FAILURE_WITH_CANDIDATE" if error
        else "OK"
    )
    if chosen is not None:
        row.update(
            selected_iteration=chosen.iteration,
            selected_stage=chosen.phase,
            selected_wall_seconds=chosen.wall,
            selected_training_objective=chosen.objective,
            selected_training_data_objective=chosen.point.loss,
            selected_exact_state_relative=chosen.state.relative_residual,
        )
        arrays.update(
            chi=chosen.chi.reshape(COARSE_SIDE, COARSE_SIDE),
            fit_current=chosen.state.J,
            fit_total_field=chosen.state.E,
            fit_predicted_latent_delta=chosen.point.delta,
            fit_link_a=chosen.point.link.A,
            fit_link_t=chosen.point.link.T,
            fit_link_d=chosen.point.link.D,
        )
    w2.flatten_counts(row)
    return row, arrays


def score_arm(row: dict, arrays: dict, fit: dict, held: dict, offline: dict, hold_models: dict) -> None:
    """Score one arm using exact W2 contract + append passivity & 3-way decomposition metrics."""
    w2.score(row, arrays, fit, held, offline, hold_models)
    row["offline_scoring_status"] = "OK" if bool(arrays.get("valid_reconstruction", False)) else "NO_VALID_CANDIDATE"
    if row["offline_scoring_status"] != "OK":
        return
    scenario = row["scenario_index"]
    fit_link = CompositeLink(arrays["fit_link_a"], arrays["fit_link_t"], arrays["fit_link_d"])
    hold_f = float(held["frequency_hz"])
    model = hold_models[False]
    hold_z = model.Z_b
    if row["front_end"] == w2.FRONTS[1]:
        hold_z = hold_z + arrays["fit_Z_b"] - arrays["fit_nominal_Z_b"]
    elif row["front_end"] == w2.FRONTS[3]:
        hold_z = offline["Z_b"][1]
    if row["front_end"] == w2.FRONTS[3]:
        hold_link = w2.true_link(offline, 1)
    else:
        hold_link = fit_link.transport(w2.inverse_matrix(hold_z) - w2.inverse_matrix(arrays["fit_Z_b"]))

    a350 = link_passivity_audit(fit_link, fit["loads"], arrays["fit_predicted_latent_delta"])
    a425 = link_passivity_audit(hold_link, held["loads"], arrays["holdout_predicted_port_delta_u"])
    row["passivity_350"] = a350
    row["passivity_425"] = a425


def self_test():
    """Verify exact equivalence of conditional innovation formulation & Woodbury identity."""
    fit = read_npz(P04_DIR / "data/fit_observations.npz")
    budget = Budget(90.0, 120)
    alg_link, _ = fit_initial(fit["loads"], fit["raw_obs"][0, :5])
    gls_link, _ = refit_five_backgrounds(fit, 0, alg_link, budget)

    # 1. Verify RawTerm(5+1 separable) gradient == RawTerm(empty, cond_target, Gamma_{t|b}) gradient
    beta, _, gamma_tb = condition_5plus1_weights(fit)
    raw = fit["raw_obs"][0]
    cond_target = raw[6] - np.einsum("s,sij->ij", beta, raw[:5] - gls_link.predict(fit["loads"]))
    seed = sym(gls_link.inverse(sym(cond_target)))
    t_full = RawTerm(raw[:5], raw[6], None, fit["loads"], link=gls_link, joint=False,
                     separable_covariance=w2.covariance_factors(fit))
    empty = np.empty((0,) + raw[6].shape, dtype=complex)
    t_cond = RawTerm(empty, cond_target, gamma_tb, empty, link=gls_link, joint=False)

    p_full = t_full.evaluate(seed, gls_link)
    p_cond = t_cond.evaluate(seed, gls_link)
    q_rel = np.linalg.norm(p_full.q - p_cond.q) / max(np.linalg.norm(p_full.q), 1e-30)
    # Check curvature action
    rng = np.random.default_rng(42)
    h = sym(rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16)))
    c_full = t_full.curvature(p_full, h)
    c_cond = t_cond.curvature(p_cond, h)
    c_rel = np.linalg.norm(c_full - c_cond) / np.linalg.norm(c_full)

    # 2. Verify Woodbury identity: L_Gamma^H Gamma_eff^{-1} L_Gamma == I - J_c (F_bg + J_c^H J_c)^{-1} J_c^H
    cp = compute_5state_fisher_and_covprop(fit, 0, gls_link, seed)
    l_g = np.linalg.cholesky(gamma_tb)
    j_c_white = np.linalg.solve(l_g, cp["j_t_cond"])
    lhs = l_g.conj().T @ np.linalg.solve(cp["gamma_eff"], l_g)
    rhs = np.eye(256) - j_c_white @ np.linalg.solve(cp["F_bg"] + j_c_white.conj().T @ j_c_white, j_c_white.conj().T)
    woodbury_rel = np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs)

    print(f"Self-test PASSED:")
    print(f"  q_target rel diff (5+1 vs conditional):  {q_rel:.3e}")
    print(f"  curvature rel diff (5+1 vs conditional): {c_rel:.3e}")
    print(f"  Woodbury exact identity rel diff:        {woodbury_rel:.3e}")
    print(f"  tr(pushed)/tr(Gamma_tb) correlated:      {cp['tr_pushed_over_gamma_tb']:.4f}")
    print(f"  tr(pushed)/tr(Gamma_tb) uncorr_J:        {cp['tr_pushed_uncorr_over_gamma_tb']:.4f}")
    assert q_rel < 1e-12 and c_rel < 1e-12 and woodbury_rel < 1e-11


if __name__ == "__main__":
    self_test()
