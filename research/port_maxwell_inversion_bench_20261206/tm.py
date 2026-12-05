"""Fit frozen raw-wave TM data, seal original-VIE candidates, then score."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

from engine import meter, reciprocal_tangent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / ".artifacts" / HERE.name / "tm"
V3 = ROOT / ".artifacts/port_maxwell_20261203/report_v3"
W2 = V3.parent / "w2_classical_graft"
WS1 = V3 / "ws1_gls_confounding_passivity"
WS2 = V3 / "ws2_port_vs_point"
for source in (W2, WS1, WS2):
    sys.path.insert(0, str(source))

import compact_models as cm
import graft_solvers as gs
import run_classical_graft as w2
import ws1_common as ws1
from active_state import active_state
from graft_data import atomic_npz, make_coarse
from graft_instrument import CompositeLink, fit_initial, physical_error_box, sym
from graft_refinement import TVPrior, dbim_gn
from port_maxwell_block import ContractError
from run_dbim_fixture_ablation import refit_five_backgrounds

DATA = {"compact": WS2 / "compact_data", "w2": W2 / "data_v2",
        "ind": WS1 / "independent_data"}
ERRORS = (ContractError, ValueError, FloatingPointError, np.linalg.LinAlgError)


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


@lru_cache(maxsize=3)
def training(family):
    data = read(DATA[family] / "fit_observations.npz")
    if family != "compact":
        w2.validate_observations(data, 0)
    return data


class MeteredHistory(gs.History):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.snapshots = []
        self.snapshot_cost = []

    def audit(self, *args, **kwargs):
        previous = self.best
        candidate = super().audit(*args, **kwargs)
        if self.best is candidate and self.best is not previous:
            self.snapshots.append(candidate.chi.copy())
            self.snapshot_cost.append({
                "iteration": int(candidate.iteration), "wall_seconds": float(candidate.wall),
                "training_objective": float(candidate.objective),
                "original_state_residual": float(candidate.state.relative_residual),
                **cost(self.block),
            })
        return candidate


def cost(block):
    c = block.counts
    return {key: c.get(key, 0) for key in (
        "state_calls", "state_factorizations", "forward_rhs", "adjoint_rhs",
        "green_forward_rhs", "green_adjoint_rhs", "receiver_adjoint_rhs_reused",
        "green_forward_seconds", "green_adjoint_seconds", "active_unknowns_sum",
    )}


class MaskedTarget(gs.RawTerm):
    """Apply the software port mask after full fixture mixing."""
    def __init__(self, y, k, covariance, link):
        self.keep = np.ix_(k, k)
        self.full_shape = y.shape
        state, rx, tx = covariance
        super().__init__(None, y[self.keep], None, np.empty((0,) + y[self.keep].shape),
                         link=link, separable_covariance=(state, rx[self.keep], tx[self.keep]))

    def embed(self, measured):
        full = np.zeros(self.full_shape, complex)
        full[self.keep] = measured
        return full

    def evaluate(self, delta, link):
        factors = link.factors(delta)
        result = self.likelihood.evaluate(None, link.predict(delta)[self.keep])
        self.count["raw_masked_likelihood_calls"] += 1
        return gs.Point(delta, link, result.loss, self.pull_target(
            factors, self.embed(result.q_target)), result.whitened_residual, factors)

    def curvature(self, point, h):
        left, right = point.factors
        sent = (-left @ h @ right)[self.keep]
        return self.pull_target(point.factors, self.embed(self.likelihood.target_curvature(sent)))

    def data_jacobian(self, point, h):
        left, right = point.factors
        directions = -np.einsum("ij,jkp,kl->ilp", left, h, right, optimize=True)
        restricted = directions[self.keep]
        return self.likelihood.whiten_jacobian(None, restricted)


def compact_front(fit, case, model, mask, budget):
    family_id = str(fit["scenario_ids"][case])
    boundary = family_id.split("__")[-1]
    frequency = float(fit["frequency_hz"])
    raw = fit["raw_obs"][case]
    started = perf_counter()
    initial, _ = fit_initial(fit["loads"], raw[:5])
    link, gls_trace = refit_five_backgrounds(fit, case, initial, budget)
    calibration = perf_counter() - started
    block = cm.from_background(frequency, boundary, model)
    cov = w2.covariance_factors(fit, (5,))
    if mask:
        term = MaskedTarget(raw[5], np.arange(4, len(raw[5])), cov, link)
        latent = None
    else:
        term = gs.RawTerm(raw[:0], raw[5], None, fit["loads"][:0], link=link,
                          separable_covariance=cov)
        latent = sym(link.inverse(sym(raw[5])))
    base = cm.compact_background(frequency, boundary)
    return block, term, latent, base.Z, base.Z, calibration, len(gls_trace)


def calibration_front(fit, case, model, budget):
    begin = perf_counter()
    if model == "legacy":
        adapter = w2.training_front(w2.FRONTS[0], fit, case)
        steps = 0
    elif model == "algebra":
        adapter = w2.training_front(w2.FRONTS[2], fit, case)
        adapter.term.joint = False
        steps = 0
    elif model in ("nominal_same_physics", "active_same_physics"):
        if model == "active_same_physics":
            adapter, extra = ws1.build_front_end(fit, case, "F2_fixed_gls", budget)
            link = adapter.term.link
            steps = len(extra.get("gls_bg5_nll_trace", []))
        else:
            frequency = float(fit["frequency_hz"])
            nominal = make_coarse(frequency)
            n = len(nominal.Z_b)
            ports = np.eye(n, dtype=complex)
            # Declared ideal upstream thru at the nominal empty admittance.
            link = CompositeLink(-ports, np.sqrt(2) * ports, ports + w2.inverse_matrix(nominal.Z_b))
            adapter = w2.FrontEnd(w2.make_block(nominal, frequency, nominal.Z_b), None,
                                  None, nominal.Z_b, nominal.Z_b, nominal.operator.count, {})
            steps = 0
        raw = fit["raw_obs"][case]
        adapter.term = gs.RawTerm(raw[:0], raw[6], None, fit["loads"][:0], link=link,
                                  separable_covariance=w2.covariance_factors(fit, (6,)))
    else:
        method = "F2_fixed_gls_covprop" if model == "cov" else "F2_fixed_gls"
        adapter, extra = ws1.build_front_end(fit, case, method, budget)
        steps = len(extra.get("gls_bg5_nll_trace", []))
    elapsed = perf_counter() - begin
    return (active_state(adapter.block), adapter.term, adapter.seed,
            adapter.anchor_z, adapter.nominal_z, elapsed, steps)


def dpcs_initial(history, initial, link, latent, cost_offset=-2):
    history.audit(initial, link, 0, cost_offset)
    block = history.block
    left, singular, right = svd(block.S_rx, full_matrices=False, check_finite=False)
    rank, _ = gs.deterministic_rank(singular)
    bright = right[:rank].conj().T @ ((left[:, :rank].conj().T @ latent) / singular[:rank, None])
    weight = 1. / np.maximum(np.sum(abs(block.B)**2, axis=0), gs.TINY)
    history.count["receiver_SVD_setups"] += 1
    return gs.bounded_cie_readout(bright, block.B + block.apply_G(bright), initial,
                                  gs.PHASES[0][1], weight, history.limits)


def job_name(family, case, model, backend, mask, opt):
    return f"{family}__{case:02d}__{model}__{backend}__{int(mask)}__{opt}"


def fit_job(work):
    family, case, model, backend, mask, opt, iterations, seconds, destination = work
    destination = Path(destination)
    name = job_name(family, case, model, backend, mask, opt)
    meta, statefile = destination / (name + ".json"), destination / (name + ".npz")
    if meta.is_file() and statefile.is_file():
        return json.loads(meta.read_text())
    fit = training(family)
    budget = gs.Budget(seconds, iterations)
    history = None
    diagnosis = {}
    error = None
    config = {"backend": backend, "model": model, "engine": opt, "family": family,
              "software_mask": mask, "case_index": case, "run": name,
              "scenario_id": str(fit["scenario_ids"][case]),
              "observation_id": str(fit["observation_ids"][case]),
              "input_shape": [w2.COARSE_SIDE, w2.COARSE_SIDE], "iteration_limit": iterations,
              "wall_limit": seconds}
    try:
        if family == "compact":
            setup = compact_front(fit, case, model, mask, budget)
            limits = cm.LIMITS
        else:
            setup = calibration_front(fit, case, model, budget)
            limits = (float(fit["material_box_real_upper"][case]),
                      float(fit["material_box_imag_upper"][case]))
        block, term, latent, z_anchor, z_nominal, calibration_time, cal_steps = setup
        config["setup_including_calibration_seconds"] = calibration_time
        config["calibration_trace_length"] = cal_steps
        meter(block)
        if opt == "reciprocal":
            diagnosis = reciprocal_tangent(block)
        prior = TVPrior(tuple(config["input_shape"]), w2.TV_WEIGHT, w2.TV_EPSILON)
        history = MeteredHistory(block, term, budget, limits, prior)
        initial = np.zeros(w2.COARSE_SIDE**2, complex)
        if backend == "cie":
            stop = gs.subspace_inverse(history, initial, term.link, latent, gs.SOLVERS[3])
        else:
            if backend == "gn_dpcs":
                initial = dpcs_initial(history, initial, term.link, latent)
                history.initialized_chi = initial.copy()
            stop = dbim_gn(history, initial, term.link, update_nuisance_every=0)
    except gs.Deadline:
        stop = "wall_limit"
    except ERRORS as exc:
        stop, error = "failed", f"{type(exc).__name__}: {exc}"

    config.update(
        wall_seconds=budget.elapsed(), cpu_seconds=budget.cpu_elapsed(),
        stop_reason=stop, error=error, reuse_audit=diagnosis,
    )
    saved = {}
    if history is not None:
        config.update(snapshot_cost=history.snapshot_cost, costs=cost(history.block),
                      solver_counts=dict(history.count), term_counts=dict(history.term.count))
        if history.initialized_chi is not None:
            saved["dpcs_initial"] = history.initialized_chi
        if history.best is not None:
            best = history.best
            saved.update(chi=best.chi, trace_chi=np.asarray(history.snapshots),
                         fit_Z_b=z_anchor, fit_nominal_Z_b=z_nominal,
                         fitted_delta=best.point.delta)
            if best.point.link is not None:
                saved.update(link_a=best.point.link.A, link_t=best.point.link.T, link_d=best.point.link.D)
    atomic_npz(statefile, saved)
    w2.dump_json(meta, config)
    return config


def cases(family):
    if family == "ind":
        return (0, 3)
    return range(len(training(family)["scenario_ids"]))


def arms(family, phase, case):
    if phase == "screen":
        return ([("point", "gn", False, "direct"), ("full_port", "gn", False, "direct"),
                 ("full_port", "gn", False, "reciprocal"),
                 ("full_port", "gn_dpcs", False, "direct"), ("full_port", "cie", False, "direct")]
                if family == "compact" else
                [("legacy", "gn", False, "direct"), ("fixed", "gn", False, "direct")])
    if family == "compact":
        main = [("point", "gn", False, "direct"), ("without_feedback", "gn", False, "direct"),
                ("full_port", "gn", False, "direct"), ("full_port", "gn", False, "reciprocal"),
                ("full_port", "gn_dpcs", False, "direct"), ("full_port", "cie", False, "direct")]
        if case in (0, 1):
            main += [(m, "gn", True, "direct") for m in ("point", "full_port")]
        if case % 2:
            main += [("without_pec_propagation", "gn", False, "direct")]
        return main
    main = [(m, "gn", False, "direct") for m in ("legacy", "algebra", "fixed", "cov")]
    if family == "ind" or case in (1, 2):
        main += [("fixed", m, False, "direct") for m in ("gn_dpcs", "cie")]
    return main


def run_fit(args):
    target = Path(args.out) / "sealed"
    target.mkdir(parents=True, exist_ok=True)
    tasks = []
    for family in args.family:
        for case in cases(family):
            configs = arms(family, args.stage, case)
            if args.only_mask:
                configs = [config for config in configs if config[2]]
            if args.calibration_isolation:
                scenario = str(training(family)["scenario_ids"][case])
                selected = family == "ind" or (family == "w2" and "pm2_002" in scenario)
                configs = ([(model, "gn", False, "direct")
                            for model in ("nominal_same_physics", "active_same_physics")]
                           if selected else [])
            if not configs:
                continue
            rotation = case % len(configs)
            for config in configs[rotation:] + configs[:rotation]:
                tasks.append((family, case, *config, args.steps, args.seconds, target))
    if args.workers == 1:
        with threadpool_limits(limits=1):
            for task in tasks:
                row = fit_job(task)
                print(row["run"], row["stop_reason"], f'{row["wall_seconds"]:.3f}',
                      row.get("error") or "", flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            for row in pool.map(fit_job, tasks, chunksize=1):
                print(row["run"], row["stop_reason"], f'{row["wall_seconds"]:.3f}',
                      row.get("error") or "", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score"))
    parser.add_argument("--family", nargs="+", choices=tuple(DATA), default=list(DATA))
    parser.add_argument("--stage", choices=("screen", "main"), default="main")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seconds", type=float, default=90.)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only-mask", action="store_true")
    parser.add_argument("--calibration-isolation", action="store_true")
    args = parser.parse_args()
    if args.action == "fit":
        run_fit(args)
    else:
        from tm_score import run_score
        if Path(args.out / "sealed").is_dir():
            run_score(args)
        else:
            parser.error("Fit and seal the requested arms before scoring.")


if __name__ == "__main__":
    main()
