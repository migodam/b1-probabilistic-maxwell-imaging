"""Matched CPU scans using the archived analytic observations and Green blocks."""

import argparse
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from phaseflow_metric import PhaseFlowMetric, build_edges, consecutive_links


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parents[1] / "operator_fixedpoint_isp_20261202" / "basin"
sys.path.insert(0, str(PRIOR))
from methods import Green, as_real_jac, real_vector, run as run_dbim


BUDGETS = {"200ms": (.20, 200), "900ms": (.90, 2400)}
ARMS = ("dbim", "rytov", "phase_flow")
ETA = .05
ENVELOPE = .08
RYTOV_FLOOR = 1e-12
STAGE = ("phase", "anneal", "original")
PURE_STEPS = 8
ANNEAL_STEPS = 8
LINE_LENGTHS = .5 ** np.arange(12)
EARLY_STOP = 9e-8


def load_observation(label):
    folder = PRIOR / label
    receipt = json.loads((folder / "qualification.json").read_text())
    if not receipt["upper_bound_qualified"]:
        raise RuntimeError(f"The archived {label} has no recoverability witness.")
    with np.load(folder / "observation.npz", allow_pickle=False) as data:
        return (Green(data["G"], data["R"], data["incident"], data["labels"],
                      data["degrees"]), data["data"])


class PortView:
    """Known scattered-to-total map on each existing acquisition."""

    def __init__(self, label, data):
        self.label = label
        if label == "slab":
            # For the same incident mode observe the two sides at x=0 and x=L.
            kz = 2 * np.pi * np.sqrt(1 - np.asarray([0., .40, .68])**2)
            right = np.exp(1j * kz * 1.21)
            self.scattered_factor = np.stack((np.ones_like(right), right), axis=1)[..., None]
            self.incident = np.stack((np.ones((3, 2)),
                                      np.stack((right, right.conj()), axis=1)), axis=1)
            receivers = 2
        else:
            mode = np.arange(data.shape[0])
            receivers = 2 * mode.size - 1
            theta = 2 * np.pi * np.arange(receivers) / receivers
            # Explicit inverse of the archived sqrt(2) weighting of +/- m.
            weights = np.sqrt(np.where(mode == 0, 1., 2.))
            self.to_ring = np.cos(theta[:, None] * mode) * (1j ** mode * weights)
            np.testing.assert_allclose(self.to_ring.conj().T @ self.to_ring,
                                       receivers * np.eye(mode.size), atol=4e-13, rtol=0)
            self.incident = np.exp(1j * (2 * np.pi * 1.42) * np.cos(theta))[None, :, None]
            self.theta = theta
        self.total_data = self.total(data)
        self.scale = np.median(np.abs(self.total_data), axis=1, keepdims=True)
        if np.any(self.scale <= 0):
            raise ValueError("Every active source must have a positive observed median.")
        self.mask = np.ones(self.total_data.shape, dtype=bool)
        self.edges = build_edges(
            self.mask,
            receiver_links=consecutive_links(range(receivers), periodic=(label == "cylinder")),
            frequency_links=(),
        )

    def scattered(self, array):
        if self.label == "slab":
            return self.scattered_factor * array
        return (self.to_ring @ array[:, 0, 0])[None, :, None]

    def total(self, array):
        return self.incident + self.scattered(array)


class DirectRytov:
    """Unwrapped per-source complex log, with a fixed first-receiver reference."""

    def __init__(self, view):
        self.incident = view.incident
        self.reference, self.observed_floor_count = self.feature(view.total_data)
        self.scale = np.sqrt(view.total_data.size)

    def feature(self, total):
        ratio = total / self.incident
        amplitude = np.abs(ratio)
        feature = np.log(np.maximum(amplitude, RYTOV_FLOOR))
        feature = feature + 1j * np.unwrap(np.angle(ratio), axis=1)
        return feature, int(np.count_nonzero(amplitude <= RYTOV_FLOOR))

    def residual(self, total):
        feature, floor_count = self.feature(total)
        if floor_count:
            return np.full(2 * total.size, np.inf), floor_count
        return real_vector(feature - self.reference) / self.scale, 0

    def residual_jvp(self, total, direction):
        return real_vector(direction / total) / self.scale


def phase_metric(view, eta=ETA):
    return PhaseFlowMetric(view.total_data / view.scale, view.mask, view.edges,
                           eta, envelope_weight=ENVELOPE)


def component(view, metric, arm, prediction, jac=None):
    total = view.total(prediction)
    if arm == "phase_flow":
        z = total / view.scale
        residual = metric.residual(z)
        floor_count = 0
        columns = ([metric.residual_jvp(z, view.scattered(d) / view.scale)
                    for d in np.moveaxis(jac, -1, 0)] if jac is not None else None)
    else:
        residual, floor_count = metric.residual(total)
        columns = ([metric.residual_jvp(total, view.scattered(d))
                    for d in np.moveaxis(jac, -1, 0)]
                   if jac is not None and not floor_count else None)
    return residual, (np.column_stack(columns) if columns is not None else None), floor_count


def weighted_residual(opdata, prediction, norm, weight, residual):
    if weight == 1.:
        return real_vector(prediction - opdata) / norm
    if weight == 0.:
        return residual
    return np.concatenate((np.sqrt(1 - weight) * residual,
                           np.sqrt(weight) * real_vector(prediction - opdata) / norm))


def weighted_tangent(jac, norm, weight, transformed):
    if weight == 1.:
        return as_real_jac(jac) / norm
    if weight == 0.:
        return transformed
    return np.vstack((np.sqrt(1 - weight) * transformed,
                      np.sqrt(weight) * as_real_jac(jac) / norm))


def run_transformed(op, data, view, seed, arm, cap, step_cap, eta=ETA):
    started, cpu0 = perf_counter(), process_time()
    q = seed.copy()
    norm = np.linalg.norm(data)
    prediction, _ = op.forward(q)
    fit = float(np.linalg.norm(prediction - data) / norm)
    trace = [(perf_counter() - started, process_time() - cpu0, fit, *q, 0)]
    stage_accepted = dict.fromkeys(STAGE, 0)
    stage_tried = dict.fromkeys(STAGE, 0)
    counts = dict(forward_solves=1, tangent_solves=0, line_trials=0, floor_hits=0)
    stop = "iteration_cap"
    best = fit if trace[0][0] <= cap else np.inf
    anneal = 0
    metric = phase_metric(view, eta) if arm == "phase_flow" else DirectRytov(view)
    if arm == "rytov" and metric.observed_floor_count:
        stop = "rytov_invalid_observation"
        counts["floor_hits"] += metric.observed_floor_count
    else:
        for _ in range(step_cap):
            if best <= EARLY_STOP or perf_counter() - started >= cap:
                break
            if arm == "rytov" or anneal < PURE_STEPS:
                weight, stage = 0., "phase"
            elif anneal < PURE_STEPS + ANNEAL_STEPS:
                fraction = (anneal - PURE_STEPS + 1) / ANNEAL_STEPS
                weight, stage = .5 * (1 - np.cos(np.pi * fraction)), "anneal"
            else:
                weight, stage = 1., "original"
            stage_tried[stage] += 1
            stage_index = STAGE.index(stage) + 1
            prediction, _, jac = op.forward(q, tangent=True)
            counts["forward_solves"] += 1
            counts["tangent_solves"] += 1
            residual, rows = None, None
            if weight < 1.:
                residual, rows, floors = component(view, metric, arm, prediction, jac)
                counts["floor_hits"] += floors
                if floors:
                    stop = "rytov_invalid_current_point"
                    break
            vector = weighted_residual(data, prediction, norm, weight, residual)
            tangent = weighted_tangent(jac, norm, weight, rows)
            # Keep the unweighted exact DBIM update in the final stage.
            if weight == 1.:
                step = np.linalg.lstsq(as_real_jac(jac), real_vector(data - prediction),
                                       rcond=1e-12)[0]
            else:
                step = np.linalg.lstsq(tangent, -vector, rcond=1e-12)[0]
            base = np.linalg.norm(vector)
            accepted = False
            for length in LINE_LENGTHS:
                if perf_counter() - started >= cap:
                    break
                trial = np.clip(q + length * step, 0., op.upper)
                if np.array_equal(q, trial):
                    continue
                predicted, _ = op.forward(trial)
                counts["forward_solves"] += 1
                counts["line_trials"] += 1
                original = float(np.linalg.norm(predicted - data) / norm)
                completed = perf_counter() - started
                trace.append((completed, process_time() - cpu0, original, *trial, stage_index))
                if completed <= cap:
                    best = min(best, original)
                if weight == 1.:
                    value = original
                else:
                    changed, _, floors = component(view, metric, arm, predicted)
                    counts["floor_hits"] += floors
                    value = np.linalg.norm(weighted_residual(data, predicted, norm, weight, changed))
                if value < base:
                    q = trial
                    stage_accepted[stage] += 1
                    accepted = True
                    break
            if not accepted:
                if arm == "rytov" or stage == "original":
                    stop = "rytov_line_stalled" if arm == "rytov" else "dbim_line_stalled"
                    break
                if stage == "phase":
                    anneal = PURE_STEPS
                    continue
            anneal += 1
    elapsed = perf_counter() - started
    if best <= EARLY_STOP:
        stop = "physical_residual"
    elif elapsed >= cap:
        stop = "wall_cap"
    return np.asarray(trace), dict(wall=elapsed, cpu=process_time() - cpu0, stop=stop,
                                  terminal=q.tolist(), stage_tried=stage_tried,
                                  stage_accepted=stage_accepted, **counts)


def scan(label, budget, output, eta=ETA):
    start, cpu_start = perf_counter(), process_time()
    op, data = load_observation(label)
    view = PortView(label, data)
    setup = dict(wall=perf_counter() - start, cpu=process_time() - cpu_start)
    traces, rows = {}, []
    cap, step_cap = BUDGETS[budget]
    rng = Random(f"{label}/{budget}/20261203")
    for i, x in enumerate(np.linspace(0., op.upper[0], 13)):
        for j, y in enumerate(np.linspace(0., op.upper[1], 13)):
            methods = list(ARMS)
            rng.shuffle(methods)
            q = np.array([x, y])
            for arm in methods:
                if arm == "dbim":
                    raw, counts = run_dbim(op, data, q, "dbim", wall_cap=cap,
                                           max_steps=step_cap, data_tolerance=EARLY_STOP)
                    trace = np.array([(*r[:3], *r[-1], 3) for r in raw])
                else:
                    trace, counts = run_transformed(op, data, view, q, arm, cap, step_cap, eta=eta)
                key = f"{arm}_{i}_{j}"
                traces[key] = trace
                rows.append(dict(key=key, method=arm, i=i, j=j, seed=q.tolist(), **counts))
        print(f"{label} {budget} row {i + 1}/13", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "audits.npz", **traces)
    (output / "costs.json").write_text(json.dumps(dict(
        label=label, budget=budget, cap=cap, step_cap=step_cap, eta=eta,
        angular_edges=len(view.edges.angular), setup=setup, rows=rows), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "basin")
    parser.add_argument("--case", choices=("slab", "cylinder", "all"), default="all")
    parser.add_argument("--budget", choices=(*BUDGETS, "all"), default="all")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for budget in BUDGETS:
            if args.budget not in ("all", budget):
                continue
            for label in ("slab", "cylinder"):
                if args.case in ("all", label):
                    scan(label, budget, args.out / label / budget)


if __name__ == "__main__":
    main()
