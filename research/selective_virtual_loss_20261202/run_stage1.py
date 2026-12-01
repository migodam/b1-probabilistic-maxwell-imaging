"""Run Stage 1 from manifested public NPZ files and audit paid real candidates."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter, process_time

for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import LinAlgError
from threadpoolctl import threadpool_limits

from stage_model import build_operator, effective_contrast
from stage_updates import CIE, DBIM, CurrentSpace


RUNNER_VERSION = 1
ARMS = ("no_loss", "full_space", "free_complex", "selective", "multistart")
METHODS = ("cie_hard", "cie_soft", "dbim")
AUDIT_STOPS = frozenset((0.25, 0.5, 0.75, 1.0))
PUBLIC_KEYS = frozenset(("observation_id", "Y", "n", "width", "k", "tx_angles", "rx_xy",
                         "noise_relative", "noise_sigma", "noise_family", "incident_scale", "upper"))


@dataclass
class PublicCase:
    identifier: str
    data: np.ndarray
    n: int
    width: float
    k: float
    tx_angles: np.ndarray
    rx_xy: np.ndarray
    noise_relative: float
    incident_scale: float
    upper: float

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as values:
            extras = set(values.files) - PUBLIC_KEYS
            if extras:
                raise ValueError(f"Unexpected public keys in {path}: {sorted(extras)}")
            record = cls(str(values["observation_id"]), np.asarray(values["Y"], complex),
                         int(values["n"]), float(values["width"]), float(values["k"]),
                         values["tx_angles"], values["rx_xy"], float(values["noise_relative"]),
                         float(values.get("incident_scale", 1.0)), float(values.get("upper", 6.0)))
        if record.data.shape != (len(record.rx_xy), len(record.tx_angles)):
            raise ValueError(f"Inconsistent training data and geometry shapes in {path}")
        if not np.isfinite(record.data).all() or not np.linalg.norm(record.data):
            raise ValueError(f"Invalid training data in {path}")
        return record

    def operator(self, alpha_rel=0):
        return build_operator(self.n, self.width, self.k, self.tx_angles, self.rx_xy,
                              self.incident_scale, alpha_rel)


@dataclass(frozen=True)
class Segment:
    left: float
    right: float
    dose: float
    corner: int
    beta: float
    restart: int
    audit: bool


def timeline(arm, method, doses):
    restart_mode = arm == "multistart"
    bounds = set(AUDIT_STOPS) | {0.0}
    if method.startswith("cie"):
        if restart_mode:
            bounds |= {(restart + local) / 4 for restart in range(4) for local in (0.25, 0.625)}
        else:
            bounds.add(0.625)
    bounds = sorted(bounds)
    for left, right in zip(bounds, bounds[1:]):
        restart = int(left * 4) if restart_mode else 0
        local = 4 * left - restart if restart_mode else left
        if local < 0.25:
            corner, beta = 5, 8.0
        elif local < 0.625:
            corner, beta = 8, 2.0
        else:
            corner, beta = 10, 0.5
        dose = 0.0
        if arm in ("selective", "full_space", "free_complex"):
            dose = doses[0] if left < 0.25 else doses[1] if left < 0.5 else 0.0
        yield Segment(left, right, dose, corner, beta, restart, right in AUDIT_STOPS)


def seed(centers, width, restart):
    if restart == 0:
        return np.zeros(len(centers))
    if restart == 1:
        return np.full(len(centers), 0.6)
    center = np.array([width / 6 if restart == 2 else -width / 6, 0.0])
    return 1.2 * np.exp(-np.sum((centers - center)**2, axis=1) / (2 * (0.22 * width)**2))


def alpha_for(dose):
    return float(np.sqrt(7 + 6j * dose).imag / np.sqrt(7))


def metrics(model):
    return dict(forward=model.forward_calls, jacobian=model.jacobian_calls,
                state_lu=model.state_factorizations, state_rhs=model.state_rhs,
                fft_green=model.G_calls, fft_adjoint=model.GH_calls,
                state_lu_sizes=list(model.factor_sizes))


class Trial:
    def __init__(self, case, method, arm, cap, reserve, doses, start_cpu, start_wall):
        self.case, self.arm, self.method, self.cap = case, arm, method, cap
        self.reserve, self.doses = reserve, doses
        self.start_cpu, self.start_wall = start_cpu, start_wall
        self.energy = np.linalg.norm(case.data)
        self.events, self.trace, self.audits, self.models = [], [], [], {}
        self.audit_cache = {}
        original = self.assemble(0.0)
        started = self.cpu()
        self.original_audit = case.operator()
        self.event("assembly_audit", cpu_cost=self.cpu() - started, alpha_rel=0.0)
        if method == "dbim":
            self.engine = DBIM(case.data, case.upper, arm)
        else:
            started = self.cpu()
            space = CurrentSpace(original, case.data, case.noise_relative, method == "cie_soft")
            self.engine = CIE(case.data, case.upper, arm, space, original.incident)
            self.event("current_space", cpu_cost=self.cpu() - started, rank=space.rank,
                       singular=space.singular.tolist())
        self.original = original

    def cpu(self):
        return process_time() - self.start_cpu

    def wall(self):
        return perf_counter() - self.start_wall

    def event(self, name, **metadata):
        self.events.append(dict(event=name, cpu_s=self.cpu(), wall_s=self.wall(), **metadata))

    def assemble(self, alpha_rel):
        if alpha_rel not in self.models:
            started = self.cpu()
            self.models[alpha_rel] = self.case.operator(alpha_rel)
            self.event("assembly_native", cpu_cost=self.cpu() - started, alpha_rel=alpha_rel)
        return self.models[alpha_rel]

    def save(self, step_kind, accepted, segment):
        e = self.engine
        coordinate = np.asarray(e.coordinate, complex)
        record = dict(chi=coordinate.copy(), dose=segment.dose, restart=segment.restart,
                      kind=step_kind, accepted=accepted, objective=e.objective,
                      native_Y=e.prediction.copy(), beta=segment.beta, corner=segment.corner,
                      alpha_rel=e.model.alpha_rel, native_forward_calls=e.model.forward_calls,
                      native_jacobian_calls=e.model.jacobian_calls,
                      native_state_lu=e.model.state_factorizations, native_state_rhs=e.model.state_rhs,
                      native_fft_green=e.model.G_calls, native_fft_adjoint=e.model.GH_calls,
                      cpu_s=self.cpu(), wall_s=self.wall())
        if self.method == "dbim":
            record.update(trials=e.trials, damping=e.damping, coefficient_gate=np.nan)
        else:
            record.update(trials=0, damping=np.nan, coefficient_gate=getattr(e, "coefficient_gate", np.nan))
        self.trace.append(record)

    def audit(self, slot):
        index = len(self.trace) - 1
        started = self.cpu()
        e = self.engine
        x = np.asarray(e.coordinate.real, dtype=float).copy()
        token = sha256(x.view(np.uint8)).digest()
        cached_index = self.audit_cache.get(token)
        if cached_index is not None:
            old = self.audits[cached_index]
            prediction, error, defect = old["Y"], old["misfit"], old["state_defect"]
        else:
            try:
                prediction, current, field = self.original_audit.forward(x)
                gap = current - x[:, None] * (self.original_audit.incident + self.original_audit.G(current))
                denom = np.linalg.norm(current) + np.linalg.norm(x[:, None] * self.original_audit.incident)
                defect = np.linalg.norm(gap) / max(denom, np.finfo(float).tiny)
                error = np.linalg.norm(prediction - self.case.data) / self.energy
            except (LinAlgError, RuntimeError):
                prediction, error, defect = np.full_like(self.case.data, np.nan + 1j * np.nan), np.inf, np.inf
            if np.isfinite(error) and defect <= 1e-8:
                self.audit_cache[token] = len(self.audits)
        record = dict(index=index, chi=x, Y=prediction, misfit=error, state_defect=defect, slot=slot,
                      cache_index=-1 if cached_index is None else cached_index,
                      native_J=e.current.copy(), native_U=e.field.copy())
        completion = self.cpu()
        record.update(cpu_s=completion, wall_s=self.wall(), admissible=bool(
            completion <= self.cap and np.isfinite(error) and defect <= 1e-8
        ))
        self.audits.append(record)
        cost = self.cpu() - started
        self.event("audit", slot=slot, trace_index=index, cache_index=record["cache_index"],
                   cpu_cost=cost, admissible=record["admissible"])
        return cost

    def run(self):
        previous_restart = previous_model = None
        stalled = False
        reserve = self.reserve
        # The fixed quota for each optimization slice is inclusive of its model
        # and current-space transfer, work, trace, and scheduled audit. An arm
        # may finish a slice early once DBIM is stuck.
        available = max(0.0, self.cap - self.cpu() - reserve)
        for segment in timeline(self.arm, self.method, self.doses):
            begin = self.cpu()
            stage_stop = min(self.cap, begin + available * (segment.right - segment.left))
            restart = segment.restart != previous_restart
            if restart:
                self.engine.start(seed(self.original.centers, self.case.width, segment.restart))
                previous_restart = segment.restart
                stalled = False
            alpha = alpha_for(segment.dose) if self.arm == "full_space" else 0.0
            model = self.assemble(alpha)
            model_key = (alpha, segment.dose)
            if model_key != previous_model:
                stalled = False
            previous_model = model_key
            self.engine.stage(model, segment.dose, segment.corner, segment.beta)
            self.save("seed" if restart else "transfer", True, segment)
            self.event("segment_start", begin_cpu_s=begin, quota_deadline_cpu_s=stage_stop,
                       slot=(segment.left, segment.right), dose=segment.dose,
                       corner=segment.corner, beta=segment.beta, restart=segment.restart)
            if len(self.trace) == 1:
                reserve = max(reserve, 1.5 * self.audit("initial"))
            last_step_cpu = 0.0
            failures = 0
            step_stop = stage_stop - (reserve if segment.audit else 0.0)
            while not stalled and self.cpu() + last_step_cpu < step_stop:
                started = self.cpu()
                accepted = self.engine.step()
                self.save("step", accepted, segment)
                last_step_cpu = self.cpu() - started
                failures = 0 if accepted else failures + 1
                if self.method == "dbim":
                    at_kkt = self.engine.kkt
                    if not accepted and (at_kkt or failures >= 6):
                        stalled = True
                        self.event("dbim_stall", stalled_at_kkt=at_kkt, consecutive_failures=failures,
                                   trace_index=len(self.trace) - 1)
            if segment.audit:
                reserve = max(reserve, 1.5 * self.audit(f"{segment.right:.2f}"))
            if self.cpu() >= self.cap:
                self.event("capacity_cutoff", trace_index=len(self.trace) - 1)
                break
        if not self.trace:
            raise RuntimeError("No trajectory")
        options = [i for i, record in enumerate(self.audits) if record["admissible"]]
        if not options:
            raise RuntimeError("No audited original candidate within CPU cap")
        return min(options, key=lambda i: (self.audits[i]["misfit"], i))

    def save_result(self, output, selected, public_hash):
        stop_cpu, stop_wall = self.cpu(), self.wall()
        e = self.engine
        traces = {key: np.stack([row[key] for row in self.trace]) for key in self.trace[0]}
        audit_keys = [key for key in self.audits[0] if key not in ("native_J", "native_U")]
        audits = {f"audit_{key}": np.stack([row[key] for row in self.audits]) for key in audit_keys}
        values = dict(**traces, **audits, observation_id=self.case.identifier,
                      chi_effective=np.stack([effective_contrast(row["chi"], self.arm, row["dose"])
                                              for row in self.trace]),
                      raw_index=len(self.trace)-1, selected_audit_index=selected,
                      audited_chi=audits["audit_chi"], audited_Y=audits["audit_Y"],
                      checkpoint_native_J=np.stack([a["native_J"] for a in self.audits]),
                      checkpoint_native_U=np.stack([a["native_U"] for a in self.audits]),
                      raw_J=e.current, raw_U=e.field)
        if self.method.startswith("cie"):
            values.update(profile_visible=e.space.visible, profile_offset=e.space.offset,
                          raw_coefficients=e.coefficients, raw_corner_rows=e.basis.rows,
                          raw_corner_columns=e.basis.columns,
                          profile_data_weight=e.data_weight, profile_state_weight=e.state_weight,
                          raw_beta=e.beta)
        solver = {}
        if self.method == "dbim":
            solver = {key: getattr(e, key) for key in (
                "linear_factors", "trials", "rejected", "failed", "fallbacks", "accepted")}
        ledger = dict(runner_version=RUNNER_VERSION,
                      observation_id=self.case.identifier, arm=self.arm, method=self.method,
                      public_sha256=public_hash, cap_cpu_s=self.cap, actual_cpu_s=stop_cpu,
                      actual_wall_s=stop_wall, doses=self.doses, audit_reserve_cpu_s=self.reserve,
                      selected_audit_index=selected,
                      raw_index=len(self.trace)-1, events=self.events, original_audit=metrics(self.original_audit),
                      native_operators={str(a): metrics(model) for a, model in self.models.items()},
                      solver=solver, trace_points=len(self.trace), final_dose=float(traces["dose"][-1]),
                      stop_reason=("capacity_cutoff" if stop_cpu >= self.cap else
                                   "all_allocated_slices_finished"))
        output.mkdir(parents=True, exist_ok=True)
        stem = f"{self.case.identifier}__{self.method}__{self.arm}"
        array_stage = output / f"{stem}.tmp.npz"
        receipt_stage = output / f"{stem}.tmp.json"
        serialization = process_time()
        np.savez_compressed(array_stage, **values)
        ledger["array_serialization_cpu_s"] = process_time() - serialization
        receipt_stage.write_text(json.dumps(ledger, indent=2, allow_nan=False) + "\n")
        array_stage.replace(output / f"{stem}.npz")
        receipt_stage.replace(output / f"{stem}.json")
        return stem, stop_cpu, self.audits[selected]["misfit"]


def execute(job):
    path, output, method, arm, cap, reserve, doses = job
    with threadpool_limits(limits=1):
        started, wall = process_time(), perf_counter()
        public_hash = sha256(path.read_bytes()).hexdigest()
        case = PublicCase.read(path)
        experiment = Trial(case, method, arm, cap, reserve, doses, started, wall)
        selected = experiment.run()
        return experiment.save_result(output, selected, public_hash)


def dispatch(paths, output, methods, arms, cap, reserve, doses, workers, resume):
    jobs = []
    for path in paths:
        case = PublicCase.read(path)
        for method in methods:
            for arm in arms:
                prefix = f"{case.identifier}__{method}__{arm}"
                if resume and all((output / f"{prefix}.{ext}").is_file() for ext in ("json", "npz")):
                    receipt = json.loads((output / f"{prefix}.json").read_text())
                    if (receipt["public_sha256"] != sha256(path.read_bytes()).hexdigest()
                            or receipt["cap_cpu_s"] != cap or receipt["doses"] != list(doses)
                            or receipt["runner_version"] != RUNNER_VERSION
                            or receipt["audit_reserve_cpu_s"] != reserve):
                        raise ValueError(f"Incompatible existing result: {prefix}")
                    continue
                jobs.append((path, output, method, arm, cap, reserve, doses))
    print(f"Dispatching {len(jobs)} online trajectories to {workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, job) for job in jobs]
        from concurrent.futures import as_completed
        for future in as_completed(futures):
            stem, cpu, score = future.result()
            print(f"{stem} CPU={cpu:.3f}s paid_error={score:.7f}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--cap", type=float, default=10.0)
    parser.add_argument("--audit-reserve", type=float, default=0.07)
    parser.add_argument("--doses", type=float, nargs=2, default=(0.60, 0.15))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.public.glob("*.npz")) if args.public.is_dir() else [args.public]
    if not paths or args.cap <= 4 * args.audit_reserve or min(args.doses) < 0:
        parser.error("At least one public input and a positive budget sufficient for audits are required.")
    dispatch(paths, args.output, args.methods, args.arms, args.cap, args.audit_reserve,
             tuple(args.doses), args.workers, args.resume)


if __name__ == "__main__":
    main()
