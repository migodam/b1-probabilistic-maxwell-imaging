"""Paid reconstruction jobs. This entry opens training packs only."""

import os
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import platform
import random
import socket
import traceback

from common import (ARMS, BETAS, COEFFICIENT_CAP, HERE, LAYOUTS, LIGHT_CAP, MODES,
                    PREFIX_CAP, RANK, RAW_CAP, json_write, legacy_la, load, np,
                    receiver_operator, save)
from masked_soft_visible import soft_visible
from scipy.optimize import minimize
from threadpoolctl import threadpool_info


class CPUClock(legacy_la.Clock):
    def check(self):
        if self.cpu() >= self.limit or self.wall() >= 4*self.limit+5:
            raise legacy_la.TimeLimit()

    def costs(self):
        return dict(cpu=self.cpu(), wall=self.wall(), counts=dict(self.counts))


class CachedMaskedPorts(legacy_la.Ports):
    """Cache the source-specific blocks without changing gather/adjoint maps."""

    def __init__(self, system, rx_ids, valid, counts):
        super().__init__(system, rx_ids, valid)
        self.computed = [(v, self.S[ids[v]], self.S[ids[v]].conj().T.copy())
                         for ids, v in zip(rx_ids, valid.T, strict=True)]
        self.counts = counts

    def receive(self, current):
        output = np.zeros_like(self.valid_mask, dtype=complex)
        for s, (mask, direct, _) in enumerate(self.computed):
            output[mask, s] = direct @ current[:, s]
        self.counts["receiver_forward_RHS"] += len(self.computed)
        return output

    def adjoint(self, residual):
        output = np.empty((self.S.shape[1], len(self.computed)), dtype=complex)
        for s, (mask, _, adjoint) in enumerate(self.computed):
            output[:, s] = adjoint @ residual[mask, s]
        self.counts["receiver_adjoint_RHS"] += len(self.computed)
        return output


def make_model(public, case, clock):
    system = receiver_operator(public)
    clock.counts["receiver_operator_build"] += 1
    model = legacy_la.PaperModel(dict(public, S=system), case, clock)
    model.ports = CachedMaskedPorts(system, public["rx_ids"], public["valid_mask"], clock.counts)
    return model


def som(model, y, initial):
    """Single-fold SOM with the full orthogonal complement of each rank-five SVD.

    Coefficients are represented by their projected currents as in Eq. (30).
    In Eq. (34), the two terms use scattered and incident energies per source.
    Alternate exact fixed-current bounded real readout with safeguarded PR.
    """
    deterministic, visible = legacy_la.dpcs(model, y, RANK)
    material = initial.copy()
    current = deterministic.copy()
    field = model.E + model.green.apply(current)
    wd = 1/np.maximum(np.sum(abs(y)**2, axis=0), 1e-300)
    ws = 1/np.maximum(np.sum(abs(model.E)**2, axis=0), 1e-300)
    last_grad = last_dir = None

    for step in range(1, COEFFICIENT_CAP+1):
        model.clock.check()
        residual = model.ports.receive(current) - y
        internal = (current - material[:, None]*field)*ws
        gradient = model.ports.adjoint(residual*wd) + internal
        gradient -= model.green.adjoint(material[:, None]*internal)
        for columns, basis in visible:
            gradient[:, columns] -= basis @ (basis.conj().T @ gradient[:, columns])
        direction = -gradient
        if last_grad is not None:
            ratio = np.sum((gradient.conj()*(gradient-last_grad)).real, axis=0)
            ratio /= np.maximum(np.sum(abs(last_grad)**2, axis=0), 1e-300)
            direction += last_dir*np.maximum(ratio, 0)
            restart = np.sum((gradient.conj()*direction).real, axis=0) >= 0
            direction[:, restart] = -gradient[:, restart]
        d_field = model.green.apply(direction)
        d_data = model.ports.receive(direction)
        d_state = direction - material[:, None]*d_field
        curvature = np.sum(abs(d_data)**2, axis=0)*wd + np.sum(abs(d_state)**2, axis=0)*ws
        length = -np.sum((gradient.conj()*direction).real, axis=0)/np.maximum(curvature, 1e-300)
        move = direction*length
        relative = np.mean(np.sum(abs(move)**2, axis=0)/
                           np.maximum(np.sum(abs(current-deterministic)**2, axis=0), 1e-300))
        current += move
        field += d_field*length
        numerator = np.sum((field.conj()*current).real*ws, axis=1)
        denominator = np.maximum(np.sum(abs(field)**2*ws, axis=1), 1e-300)
        material = np.clip(numerator/denominator, 0, 20)
        model.clock.counts["PR_CG_steps"] += 1
        last_grad, last_dir = gradient, direction
        end = step == COEFFICIENT_CAP or (step > 1 and relative < 1e-6)
        yield material, step, 0, end
        if end:
            break


def iterator(arm, model, y, case, initial, telemetry):
    if arm == "soft_cie":
        return soft_visible(model, y, initial, modes=MODES, betas=BETAS, rank=RANK,
                            max_per_stage=COEFFICIENT_CAP, telemetry=telemetry)
    if arm == "som":
        return som(model, y, initial)
    method = "cie_dual" if arm == "hard_cie" else "paper_nie"
    return legacy_la.run_cie_arm(model, y, case, method, initial, 0.)


def audit(model, material, data, step, stage):
    objective, residual, prediction = model.objective(material, data)
    if not np.isfinite(objective) or not np.isfinite(prediction).all():
        raise FloatingPointError("nonfinite physical objective or its prediction")
    return legacy_la.snapshot(model.clock, material, prediction, objective, residual, step, stage)


def best_before(points, cap):
    eligible = [p for p in points if p["available_CPU"] <= cap]
    return min(eligible, key=lambda p: p["phi"]) if eligible else None


def light(public, case, seed):
    if seed is None:
        return None, [], dict(status="NO_AUDITED_PREFIX")
    clock = CPUClock(LIGHT_CAP)
    points = []
    y = public["Y"]
    calls = 0
    status = "TIME_LIMIT"
    error = None
    try:
        model = make_model(public, case, clock)

        def capture(material):
            nonlocal calls
            calls += 1
            points.append(audit(model, material, y, calls, seed["stage"]))
            clock.check()

        result = minimize(lambda m: model.data_value_gradient(m, y), seed["m"], jac=True,
                          method="L-BFGS-B", callback=capture, bounds=[(0.,20.)]*model.n,
                          options=dict(maxiter=20, maxfun=80, maxls=20, ftol=1e-12, gtol=1e-8))
        status = str(result.message)
    except legacy_la.TimeLimit:
        pass
    except Exception:
        status = "FAILED"
        error = traceback.format_exc()
    corrected = best_before(points, LIGHT_CAP)
    accept = corrected is not None and corrected["phi"] < seed["phi"]
    return corrected if accept else seed, points, dict(status=status, calls=calls,
                                                        spent=clock.costs(), error=error,
                                                        selected_correction=accept)


def describe(point):
    return None if point is None else {k: v for k, v in point.items() if k not in ("m", "pred")}


def run_one(out, case, layout, arm, raw_cap, raw_only):
    key = f"{case['case']}__{layout}__{arm}"
    destination = out/"runs"/f"{key}.npz"
    if destination.exists():
        return f"{key} cached"
    loader = CPUClock(float("inf"))
    public = load(out/"online"/f"{case['case']}__{layout}.npz")
    loading = loader.costs()
    assert set(public) == {"Y", "E", "centers", "receiver_pos", "side", "width", "radius",
                           "k", "valid_mask", "rx_ids", "source_ids", "receiver_ids"}
    y = public["Y"]
    clock = CPUClock(raw_cap)
    traces = []
    telemetry = {}
    step, stage, error = 0, -1, None
    status = "SCHEDULE_COMPLETE"
    try:
        model = make_model(public, case, clock)
        zero = np.zeros(model.n)
        traces.append(audit(model, zero, y, step, stage))
        for m, step, stage, end in iterator(arm, model, y, case, zero, telemetry):
            if step in (1, 4, 8) or step % 16 == 0 or end:
                traces.append(audit(model, m, y, step, stage))
            clock.check()
    except legacy_la.TimeLimit:
        status = "TIME_LIMIT"
    except Exception:
        status = "FAILED"
        error = traceback.format_exc()
    raw_cost = clock.costs()
    raw = best_before(traces, raw_cap)
    views = {"raw": raw}
    if raw_only:
        seed = corrected = None
        corrections = []
        light_cost = dict(status="NOT_APPLICABLE")
        views["raw10_prefix"] = best_before(traces, RAW_CAP)
    else:
        seed = best_before(traces, PREFIX_CAP)
        corrected, corrections, light_cost = light(public, case, seed)
        views.update(prefix=seed, light=corrected)
    info = dict(case=case["case"], layout=layout, arm=arm, raw_status=status, raw_exception=error,
                host=socket.gethostname(), platform=platform.platform(), blas=threadpool_info(),
                affinity=os.environ.get("FRESNEL_AFFINITY", "host-scheduler"),
                raw_limit_seconds=raw_cap, raw_only=raw_only,
                raw_cost=raw_cost, input_loading=loading, last_step=step, last_stage=stage, light_cost=light_cost,
                **{k+"_endpoint":describe(v) for k,v in views.items()},
                audit_trace=list(map(describe, traces)), correction_trace=list(map(describe, corrections)),
                algorithm_telemetry=telemetry)
    arrays = dict(receipt=json.dumps(info, allow_nan=False))
    for name, point in views.items():
        if point is not None:
            arrays[f"m_{name}"] = point["m"]
            arrays[f"train_{name}"] = point["pred"]
    save(destination, **arrays)
    new = corrected is not None and corrected is not seed
    return f"{key} {status} {raw_cost['cpu']:.2f}s up to step {step}/{stage+1}, correction={new}"


def main():
    cli = ArgumentParser()
    cli.add_argument("--out", type=type(HERE), default=HERE)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--cases", nargs="+")
    cli.add_argument("--given-order", action="store_true")
    cli.add_argument("--raw-cap", type=float, default=RAW_CAP)
    cli.add_argument("--raw-only", action="store_true")
    args = cli.parse_args()
    if args.raw_cap != RAW_CAP and (not args.raw_only or args.raw_cap < RAW_CAP):
        cli.error("raw-cap is supported for a raw-only 10-second or longer contract")
    out = args.out
    (out/"runs").mkdir(exist_ok=True)
    cases = json.loads((out/"CASES_AND_MASKS.json").read_text())
    complete_case_list = not args.cases
    if args.cases:
        cases = [case for case in cases if case["case"] in args.cases]
        assert {case["case"] for case in cases} == set(args.cases)
    order = random.Random(20261130)
    if args.given_order:
        cases.sort(key=lambda case: args.cases.index(case["case"]))
    else:
        order.shuffle(cases)
    arm_layout = [(a, l) for a in ARMS for l in LAYOUTS]
    jobs = []
    for case in cases:
        order.shuffle(arm_layout)
        jobs.extend((case, layout, arm) for arm, layout in arm_layout)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(run_one, out, case, layout, arm, args.raw_cap, args.raw_only) for case, layout, arm in jobs]
        for done in as_completed(pending):
            print(done.result(), flush=True)
    if complete_case_list:
        entries = {}
        for case, layout, arm in jobs:
            name = f"{case['case']}__{layout}__{arm}.npz"
            data = load(out/"runs"/name)
            info = json.loads(str(data["receipt"]))
            entries[name] = dict(bytes=(out/"runs"/name).stat().st_size,
                                 raw_status=info["raw_status"], raw="m_raw" in data, light="m_light" in data)
        json_write(out/"RUN_SEAL.json", dict(host=socket.gethostname(), platform=platform.platform(),
                                             numpy=np.__version__, blas=threadpool_info(),
                                             workers=args.workers, entries=entries, completed=len(entries),
                                             endpoint_labels=["raw","raw10_prefix"] if args.raw_only else ["raw","light"]))


if __name__ == "__main__":
    main()
