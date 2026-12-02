"""Same-wall online comparisons using only the frozen training views."""
from __future__ import annotations

import argparse
import json
import random
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from prepare import DATA, DIR3, HERE, load
from exact import Ports, norm2
from cayley import run_cie, run_rrr
sys.path.insert(0, str(DIR3))
from engine import (_Physical, _PhysicalFailure, _State, _Timer, _WallLimit,
                    _Audit, _run_current, EngineSettings, TrainingObservation)

ARMS = ("dbim_tv", "soft_cie", "hard_cie", "cayley_cie", "cayley_rrr")
SETTINGS = EngineSettings()
TV_WEIGHT = 1e-4


def training_problem(port):
    a = port.arrays
    return TrainingObservation(port.S, port.B, port.Y, port.mask,
                               port.volume.apply, port.volume.adjoint, port.shape,
                               (float(a["lower"]), float(a["upper"])), port.loss,
                               noise_radius=port.delta)


class Monitor:
    def __init__(self, ports, timer):
        self.ports = ports
        self.timer = timer
        self.physical = [_Physical(training_problem(p), SETTINGS, timer) for p in ports]
        self.paid = []
        self.last_raw = np.zeros_like(ports[0].upper)

    def save(self, material, step, label, values, residuals):
        wall = self.timer.wall()
        if wall > self.timer.budget or max(residuals) > SETTINGS.solve_rtol:
            self.timer.counts["late_or_uncertified_audits"] += 1
            return False
        fit = float(np.mean(values))
        if not np.isfinite(fit):
            return False
        self.paid.append((wall, step, fit, material.copy()))
        self.timer.log(event="native_accepted_audit", label=label, step=step, fit=fit,
                       per_band_normalized_sse=values, per_band_state_residual=residuals)
        return True

    def audit(self, material, step, label):
        self.last_raw = material.copy()
        values, residuals = [], []
        try:
            for port, physical in zip(self.ports, self.physical, strict=True):
                state = physical.state(material)
                values.append(norm2(state.data-port.Y)/port.scale)
                residuals.append(state.error)
        except _PhysicalFailure as error:
            self.timer.counts["failed_native_audit_calls"] += 1
            self.timer.log(event="native_failed_audit", label=label, step=step, failure=str(error))
            return False
        return self.save(material, step, label, values, residuals)


def tv(m, shape, scale):
    image = m.reshape(shape)/scale
    h, v = np.diff(image, axis=1), np.diff(image, axis=0)
    a, b = np.hypot(h, 1e-4), np.hypot(v, 1e-4)
    pa, pb = h/a, v/b
    gradient = np.zeros(shape)
    gradient[:, :-1] -= pa
    gradient[:, 1:] += pa
    gradient[:-1] -= pb
    gradient[1:] += pb
    num = h.size + v.size
    value = (a.sum()+b.sum())/num - 1e-4
    return float(value), gradient.ravel()/(num*scale)


def dbim_tv(ports, timer, monitor):
    material = np.zeros_like(ports[0].upper)
    upper = ports[0].upper
    shape, scale = ports[0].shape, upper.max()
    dense = len(material) <= 3600
    for step in range(1, 33):
        timer.check()
        knots = []
        values, residuals, diag = [], [], []
        for op, phys in zip(ports, monitor.physical, strict=True):
            if dense:
                j, e, effective, err = op.forward(material, tangent=True)
                timer.counts["dbim_dense_state_calls"] += 1
                rhs = op.z * e
                receive = lambda d, rhs=rhs, effective=effective, op=op: np.where(
                    op.mask, effective @ (rhs*d[:, None]), 0)
                back = lambda u, rhs=rhs, effective=effective, op=op: np.sum(
                    (rhs * (effective.conj().T @ np.where(op.mask, u, 0)).conj()).real, axis=1)
                tangent_weight = abs(effective)**2
                res = op.receive(j)-op.Y
            else:
                state = phys.state(material)
                res = state.data-op.Y
                err = state.error
                receive = lambda d, p=phys, s=state: p.jvp(material, s, d)
                back = lambda u, p=phys, s=state: p.jtp(material, s, u)
                rhs = op.z*state.total
                tangent_weight = abs(op.S)**2
            diag.append(float(np.mean(np.sum((tangent_weight.T @ op.mask)*abs(rhs)**2, axis=1))/op.scale))
            values.append(norm2(res)/op.scale)
            residuals.append(err)
            knots.append((op.scale, res, receive, back))
        if max(residuals) > SETTINGS.solve_rtol:
            raise ArithmeticError("DBIM original audit residual")
        damping = .02*max(np.mean(diag), 1e-20)

        def linear(delta):
            timer.check()
            value, grad = tv(material+delta, shape, scale)
            value *= TV_WEIGHT
            grad *= TV_WEIGHT
            for y2, res, receive, back in knots:
                r = res + receive(delta)
                value += .5 * norm2(r)/(len(knots)*y2)
                grad += back(r)/(len(knots)*y2)
            return float(value+.5*damping*norm2(delta)), np.asarray(grad+damping*delta, dtype=float)

        sol = minimize(linear, np.zeros_like(material), jac=True, method="L-BFGS-B",
                       bounds=list(zip(-material, upper-material, strict=True)),
                       options=dict(maxiter=14, maxfun=42, ftol=1e-12, gtol=1e-10))
        base = .5*float(np.mean(values)) + TV_WEIGHT*tv(material, shape, scale)[0]
        for length in (1., .5, .25, .125, .0625, .03125):
            timer.check()
            candidate = np.clip(material+length*sol.x, 0, upper)
            monitor.last_raw = candidate.copy()
            old_len = len(monitor.paid)
            if not monitor.audit(candidate, step, "DBIM_TV_line_search"):
                continue
            new_loss = .5*monitor.paid[-1][2] + TV_WEIGHT*tv(candidate, shape, scale)[0]
            if new_loss < base - 1e-12:
                material = candidate
                timer.counts["inverse_updates"] += 1
                break
            # The original-frequency audit is paid regardless of acceptance.
            assert len(monitor.paid) == old_len+1
        else:
            return "DBIM_no_original_descent"
    return "DBIM_step_cap"


def inherited_cie(ports, timer, monitor, method):
    material = np.zeros_like(ports[0].upper)
    for band, (op, phys) in enumerate(zip(ports, monitor.physical, strict=True)):
        timer.check()
        auditor = _Audit(phys, timer)
        if len(ports) > 1:
            share = (band+1)*.72*timer.budget/len(ports)
            timer.local_deadline = timer.start+share
        try:
            st = phys.state(material)
            m, _, _, stop, updates = _run_current(method, material, st, auditor, phys,
                SETTINGS, timer, reset=False, routed=False, diagnostic=False)
            monitor.last_raw = m
            timer.counts["inverse_updates"] += updates
        except _WallLimit:
            stop = "wall_budget"
        finally:
            timer.local_deadline = timer.deadline
        material = np.clip(auditor.best.material, 0, op.upper)
        if len(ports) == 1:
            monitor.paid.extend((x.wall, x.step, x.relative_sse, x.material.copy())
                                for x in auditor.candidates[1:])
        else:
            monitor.audit(material, band+1, f"{method}_all_band_transfer")
        timer.log(event="native_cie_stage", band=band, reason=stop,
                  native_paid_candidates=len(auditor.candidates))
    return stop


def run_arm(case, arm, directory):
    start, cpu = perf_counter(), process_time()
    budget = case["wall_cap_s"]
    timer = _Timer(budget, start)
    arrays = [load(DATA/"online"/f"{case['id']}--{band}.npz") for band in case["bands"]]
    ports = [Ports(a) for a in arrays]
    monitor = Monitor(ports, timer)
    error = None
    try:
        monitor.audit(monitor.last_raw, 0, "shared_air")
        if arm == "cayley_cie":
            run_cie(ports, timer, monitor, .5)
            stop = "Cayley_step_cap"
        elif arm == "cayley_rrr":
            run_rrr(ports, timer, monitor, .5)
            stop = "RRR_step_cap"
        elif arm == "dbim_tv":
            stop = dbim_tv(ports, timer, monitor)
        else:
            stop = inherited_cie(ports, timer, monitor, arm)
    except _WallLimit:
        stop = "wall_budget"
    except (_PhysicalFailure, ArithmeticError, np.linalg.LinAlgError) as issue:
        error, stop = str(issue), "numerical_stop"
    elapsed, elapsed_cpu = timer.wall(), process_time()-cpu
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / arm
    paid = monitor.paid
    selected = min(range(len(paid)), key=lambda i: paid[i][2]) if paid else None
    chosen = paid[selected] if selected is not None else None
    np.savez_compressed(path.with_suffix(".npz"), raw_m=monitor.last_raw,
                        selected_m=chosen[3] if chosen else monitor.last_raw,
                        paid_m=np.array([x[3] for x in paid]), paid_wall=np.array([x[0] for x in paid]),
                        paid_step=np.array([x[1] for x in paid]), paid_fit=np.array([x[2] for x in paid]))
    cost = dict(id=case["id"], arm=arm, status="qualified" if paid else "no_paid_candidate",
                stop=stop, error=error, elapsed_wall_s=elapsed, elapsed_cpu_s=elapsed_cpu,
                budget_s=budget, counts=dict(timer.counts), paid_candidates=len(paid),
                selected_index=selected, selected_fit=chosen[2] if chosen else None,
                selected_wall_s=chosen[0] if chosen else None, history=timer.history)
    path.with_suffix(".json").write_text(json.dumps(cost, indent=2)+"\n")
    print(case["id"], arm, stop, len(paid), f"{chosen[2]:.6f}" if paid else "-",
          f"{elapsed:.3f}s", error or "", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--case", action="append")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--run-dir", default="runs")
    parser.add_argument("--upper", nargs="+", default=["upper.json", "upper_multiring.json"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    infos = [HERE/name for name in args.upper if (HERE/name).exists()]
    if not infos:
        raise SystemExit("No sealed preflight upper-bound ledger")
    bounds = {}
    for path in infos:
        for row in json.loads(path.read_text())["rows"]:
            bounds[row["case"], row["band"]] = row["qualified"]
    cases = json.loads((DATA/"manifest.json").read_text())["cases"]

    def deny_scoring_reads(event, params):
        if event == "open" and isinstance(params[0], (str, bytes)):
            name = str(params[0])
            if "/data/offline/" in name or "/upper_material/" in name:
                raise PermissionError("Label or unpublished side channels are offline")

    sys.addaudithook(deny_scoring_reads)
    with threadpool_limits(limits=1, user_api="blas"):
        for case in cases:
            if args.groups and case["group"] not in args.groups:
                continue
            if args.case and case["id"] not in args.case:
                continue
            if not all(bounds.get((case["id"], f), False) for f in case["bands"]):
                print(case["id"], "not_eligible_under_upper_contract", flush=True)
                continue
            arms = list(args.arms)
            random.Random("20261202-" + case["id"]).shuffle(arms)
            directory = HERE/args.run_dir/case["id"]
            for arm in arms:
                if args.overwrite or not (directory/(arm+".json")).exists():
                    run_arm(case, arm, directory)


if __name__ == "__main__":
    main()
