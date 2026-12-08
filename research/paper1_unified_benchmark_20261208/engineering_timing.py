"""Time independently solved loaded fields and exact reuse on fixed sealed candidates."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from engineering_cases import CASES, OUTPUT, ROOT, SIGMA, SOURCE, reserve_workstation
from acquisition import make_fixture
from blind_models import Chart, PAULI, ANISOTROPY, MAX_ISO, LOSS_TANGENT, make_array, rf_terms
from blind_models import shunt_states
from pec_vie import batch_krylov
from raw_reference import fixed_background
from rig import FIT, loading
from vie import Electric, solve_batch


EXTRA_SHUNTS = (0., .12, .28, .50, .90, 1.40)
STATE_TOL = 2e-8


@dataclass
class MaterialState:
    field: np.ndarray
    residual: float
    iterations: int


@dataclass
class Rig:
    physics: str
    coefficients: np.ndarray
    candidate_path: Path
    environment: object
    drive: np.ndarray
    receive: np.ndarray
    background: np.ndarray
    model: object
    reference: float
    rf: tuple
    shunt: np.ndarray
    active: np.ndarray

    @property
    def count(self):
        return len(self.background)

    @property
    def select(self):
        return np.eye(self.count)[:, self.active]

    def ground(self, extra):
        d = self.shunt + extra*np.eye(self.count)
        d[self.active, self.active] += 1./self.reference
        return d

    def contrast(self, coefficients):
        if self.physics == "te":
            return self.environment.dispersion * (self.environment.modes @ coefficients)
        return self.model.evaluate(coefficients, self.environment.frequency)*(-1j * self.environment.omega)

    def current(self, contrast, e):
        if self.physics == "te":
            return np.tile(contrast, self.environment.components)[:, None]*e
        return self.multiply_local(contrast, e)

    def green(self, current):
        if self.physics == "te":
            return self.environment.internal(current.T).T
        fields = current.T.reshape(current.shape[1], -1, 3)
        return self.environment.kernel.apply(fields).reshape(current.shape[1], -1).T

    @staticmethod
    def multiply_local(matrix, e):
        layout = e.reshape(-1, 3, e.shape[1])
        return np.einsum("vij,vjp->vip", matrix, layout).reshape(e.shape)

    def material_solve(self, contrast, rhs, port_feedback=None):
        """Keep the native TE and PEC Krylov discretizations on both paths."""

        def op(e):
            current = self.current(contrast, e)
            state = e-self.green(current)
            if port_feedback is None:
                return state
            return state + self.drive @ (port_feedback @ (self.receive @ current))

        if self.physics == "te":
            values, residual, iterations = solve_batch(lambda rays: op(rays.T).T, rhs.T, rtol=STATE_TOL)
            return MaterialState(values.T, residual, iterations)

        num_cells = len(contrast)
        local = self.environment.kernel.diagonal
        if port_feedback is not None:
            influence = (self.drive @ port_feedback).reshape(num_cells, 3, self.count)
            receiver = self.receive.reshape(self.count, num_cells, 3)
            local = local-np.einsum("vip,pvj->vij", influence, receiver)
        preconditioner = np.linalg.inv(np.eye(3)-local @ contrast)

        def grouped_op(batch):
            return op(batch.reshape(len(batch), -1).T).T.reshape(batch.shape)

        def precondition(batch):
            return np.einsum("vij,pvj->pvi", preconditioner, batch)

        def preconditioned(batch):
            return precondition(grouped_op(batch))

        drives = rhs.T.reshape(rhs.shape[1], num_cells, 3)
        solution = np.empty_like(drives)
        iterations = 0
        for start in range(0, len(drives), 4):
            group = slice(start, start+4)
            verified_initial = drives[group]
            solution[group], _, count = batch_krylov(preconditioned, precondition(verified_initial),
                                                     verified_initial, STATE_TOL/4, 160)
            iterations = max(iterations, count)
        field = solution.reshape(len(drives), -1).T
        norm = np.linalg.norm(rhs, axis=0)
        residuals = np.linalg.norm(op(field)-rhs, axis=0)/norm
        residuals[~np.isfinite(residuals)] = np.inf
        if np.any(residuals > STATE_TOL):
            dimension = rhs.shape[0]
            pre = LinearOperator((dimension, dimension), dtype=complex,
                                 matvec=lambda v: precondition(v.reshape(1, -1, 3)).ravel())
            operator = LinearOperator(pre.shape, dtype=complex, matvec=lambda v: op(v[:, None])[:, 0])
            for source in np.flatnonzero(residuals > STATE_TOL):
                count = 0

                def mark_iteration(_):
                    nonlocal count
                    count += 1

                solved, flag = gmres(operator, rhs[:, source], M=pre, restart=36,
                                     maxiter=15, rtol=STATE_TOL/2, callback=mark_iteration, callback_type="pr_norm")
                if flag:
                    raise ArithmeticError(f"3D state GMRES returned {flag}")
                field[:, source] = solved
                iterations = max(iterations, count)
            residuals = np.linalg.norm(op(field)-rhs, axis=0)/norm
        if not np.all(np.isfinite(residuals)) or np.max(residuals)>1.08*STATE_TOL:
            raise ArithmeticError(f"3D state missed requested tolerance: {residuals}")
        return MaterialState(field, float(np.max(residuals)), iterations)

    def raw(self, voltage):
        d, t, m = self.rf
        eye = np.eye(len(self.active))
        s = 2*voltage[self.active]-eye
        return d+t @ np.linalg.solve(eye-s @ m, s) @ t.T

    def open_state(self, contrast):
        return self.material_solve(contrast, self.drive)

    def impedance(self, contrast, state):
        return self.background+self.receive @ self.current(contrast, state.field)

    def closed_voltage(self, z, extra):
        d = self.ground(extra)
        q = self.select/self.reference
        return np.linalg.solve(np.eye(self.count)+z @ d, z @ q)

    def closed_state(self, contrast, extra):
        d = self.ground(extra)
        q = self.select/self.reference
        denominator = np.eye(self.count)+d @ self.background
        loaded = np.linalg.solve(denominator, np.c_[q, d])
        current_background = loaded[:, :len(self.active)]
        reaction = loaded[:, len(self.active):]
        state = self.material_solve(contrast, self.drive @ current_background, reaction)
        signal = self.receive @ self.current(contrast, state.field)
        voltage = self.background @ (current_background-reaction @ signal)+signal
        return state, voltage

    def measured_fields(self, z, state):
        d = self.ground(0.)
        current = np.linalg.solve(np.eye(self.count)+d @ z, self.select/self.reference)
        voltage = z @ current
        s = 2*voltage[self.active]-np.eye(len(self.active))
        _, tracking, match = self.rf
        active_power_map = np.linalg.solve(np.eye(len(s))-match @ s, tracking.T)
        return state.field @ (current @ active_power_map)

    def jacobian(self, coefficients, source, receiver):
        n = len(self.active)
        first, second = np.triu_indices(n)
        if self.physics == "te":
            e = self.environment
            left, right = (v.T.reshape(n, e.components, -1) for v in (receiver, source))
            products = np.einsum("ics,ics->is", left[first], right[second])
            return (2j*self.reference*e.k*e.h**2*e.dispersion*products) @ e.modes

        f, chart = self.environment, self.model
        a, tensor = chart.components(coefficients)
        source = source.reshape(-1, 3, n)
        receiver = receiver.reshape(-1, 3, n)
        left, right = receiver[:, :, first], source[:, :, second]
        grad_iso = np.eye(3)+(1-2*a/MAX_ISO)[:, None, None]*tensor
        scalar_field = np.einsum("vip,vij,vjp->vp", left, grad_iso, right)
        scalar = chart.iso.T @ scalar_field
        scale = ANISOTROPY*a*(1-a/MAX_ISO)
        products = np.einsum("vip,kij,vjp->vkp", left, PAULI, right, optimize=True)
        tensor_slope = np.einsum("vt,v,vkp->tkp", chart.aniso, scale, products, optimize=True)
        amplitude = 2j*self.reference*f.omega*f.h**3*(1+1j*LOSS_TANGENT/f.frequency)
        return amplitude*np.concatenate((scalar, tensor_slope.reshape(chart.n_tensor*len(PAULI),-1)), axis=0).T


def load_rig(physics, case):
    if physics == "te":
        directory = SOURCE/"te"
        candidate = directory/"sealed"/f"{case}_te.npz"
        meta = json.loads(candidate.with_suffix(".json").read_text())
        with np.load(candidate, allow_pickle=False) as packet, np.load(directory/"legal/te_reference.npz") as ref:
            coefficients = packet["coefficients"][-1].ravel()
            background = ref["empty"][1]
        electric = Electric(int(meta["inverse_n"]), 1., "te")
        n = len(FIT)
        rf = (np.zeros((n,n)), np.eye(n), np.zeros((n,n)))
        return Rig(physics, coefficients, candidate, electric, electric.b.T, 1j*electric.k*electric.h**2*electric.b,
                   (background+background.T)/2, None, 1., rf, loading(False), FIT)

    directory = SOURCE/"em"
    candidate = directory/"predictions"/f"{case}__full.npz"
    with np.load(candidate, allow_pickle=False) as packet:
        coefficients = packet["material"]
        layout = str(packet["chart"])
        n = int(packet["stage_grids"][-1])
    with np.load(directory/"qualified/legal"/f"{case}.npz", allow_pickle=False) as raw:
        array = make_array(gap=float(raw["gap"]), loss=float(raw["loss"]), reference=float(raw["reference"]))
        fixture = make_fixture(n, array, "T100", "pulse", 1, fixed_tuner=bool(raw["fixed_tuner"]))
        sigma = float(raw["standard_sigma"]) if "standard_sigma" in raw.files else None
        background = fixed_background(raw["T100_standards"], fixture.array, "T100", sigma=sigma)
    layout = Chart(fixture.points, layout)
    ports = fixture.array.nport
    rf = rf_terms(fixture.array, "T100")
    return Rig(physics, coefficients, candidate, fixture, fixture.drive.reshape(-1,ports), fixture.rx,
               (background+background.T)/2, layout, fixture.array.reference, rf,
               shunt_states(fixture.array, "T100")[0], np.arange(ports))


def time_workflow(rig, contrast, method):
    wall, cpu = perf_counter(), process_time()
    if method == "reuse":
        state = rig.open_state(contrast)
        z = rig.impedance(contrast, state)
    waves, times, residuals, iterations = [], [], [], []
    for load in EXTRA_SHUNTS:
        if method == "direct":
            state, voltage = rig.closed_state(contrast, load)
        else:
            voltage = rig.closed_voltage(z, load)
        waves.append(rig.raw(voltage))
        times.append((perf_counter()-wall, process_time()-cpu))
        residuals.append(state.residual)
        iterations.append(state.iterations)
    return {"times": np.array(times), "relative_state_residual": max(residuals), "max_linear_iterations": max(iterations),
            "waves": np.stack(waves), "open_state": state if method=="reuse" else None}


def tangent_workflow(rig, contrast, open_state, method):
    wall, cpu = perf_counter(), process_time()
    source_impedance = rig.impedance(contrast, open_state)
    source = rig.measured_fields(source_impedance, open_state)
    if method == "independent":
        rhs = rig.receive.T
        test = rig.material_solve(contrast, rhs)
        factor = np.vdot(rig.drive, rhs)/np.vdot(rig.drive, rig.drive)
        normalized = MaterialState(test.field/factor, test.residual, test.iterations)
        receiver = rig.measured_fields(source_impedance, normalized)
    else:
        receiver = source
        test = open_state
    derivative = rig.jacobian(rig.coefficients, source, receiver)
    return {"times": np.array([perf_counter()-wall, process_time()-cpu]),
            "state_residual": test.residual, "max_linear_iterations": test.iterations, "tangent": derivative}


def check_transpose(rig):
    rng = np.random.default_rng(1551)
    x, y = (rng.standard_normal((len(rig.drive),2)) + 1j*rng.standard_normal((len(rig.drive),2)) for _ in range(2))
    left = x.T @ rig.green(y)
    right = rig.green(x).T @ y
    error = np.linalg.norm(left-right)/np.linalg.norm(left)
    factor = np.vdot(rig.drive, rig.receive.T)/np.vdot(rig.drive, rig.drive)
    ports_error = np.linalg.norm(rig.receive.T-factor*rig.drive)/np.linalg.norm(rig.receive)
    if max(error, ports_error)>1e-10:
        raise ArithmeticError(f"material and receiver reciprocity errors {error:.2e}, {ports_error:.2e}")
    return float(error), float(ports_error)


def check_derivative(rig, jac):
    direction = np.random.default_rng(8821).standard_normal(len(rig.coefficients))
    direction /= np.linalg.norm(direction)
    step = .004
    plus, minus = [rig.contrast(rig.coefficients+s*step*direction) for s in (1., -1.)]
    waves = [rig.raw(rig.closed_voltage(rig.impedance(x, rig.open_state(x)), 0.)) for x in (plus, minus)]
    difference = ((waves[0]-waves[1])/(2*step))[np.triu_indices(len(rig.active))]
    tangent = jac @ direction
    error = np.linalg.norm(difference-tangent)/np.linalg.norm(tangent)
    if error > 5e-4:
        raise ArithmeticError(f"centered material differential mismatch {error:.3e}")
    return float(error)


def case_record(physics, case, repetitions, index):
    wall, cpu = perf_counter(), process_time()
    rig = load_rig(physics,case)
    contrast = rig.contrast(rig.coefficients)
    setup = (perf_counter()-wall, process_time()-cpu)
    green_error, port_error = check_transpose(rig)
    trials = []
    raw_waves = None
    direction_error = None
    for repeat in range(repetitions):
        order = ("direct", "reuse") if (repeat+index)%2 == 0 else ("reuse", "direct")
        loaded = {name: time_workflow(rig,contrast,name) for name in order}
        state = loaded["reuse"]["open_state"]
        derivative_order = ("independent","reuse") if (repeat+index)%2 == 0 else ("reuse","independent")
        derivatives = {name: tangent_workflow(rig, contrast, state, name) for name in derivative_order}
        error = np.linalg.norm(loaded["direct"]["waves"]-loaded["reuse"]["waves"], axis=(1,2))
        error /= len(rig.active)*SIGMA
        tangent_error = np.linalg.norm(derivatives["independent"]["tangent"]-derivatives["reuse"]["tangent"])
        tangent_error /= np.linalg.norm(derivatives["independent"]["tangent"])
        cap = max(float(np.linalg.norm(w,2)) for w in loaded["reuse"]["waves"])
        if error.max()>5e-4 or tangent_error>1e-6 or cap>1+1e-8:
            raise ArithmeticError(f"{case}, loaded error {error.max():.4e} sigma, tangent {tangent_error:.4e}, passivity {cap:.8f}")
        if repeat == 0:
            raw_waves = {name: value["waves"] for name, value in loaded.items()}
            if index == 0:
                direction_error = check_derivative(rig, derivatives["reuse"]["tangent"])
        rows = {name: value["times"].tolist() for name, value in loaded.items()}
        details = {name: {key: value[key] for key in ("relative_state_residual", "max_linear_iterations")}
                   for name, value in loaded.items()}
        tangent_rows = {name: v["times"].tolist() for name,v in derivatives.items()}
        trials.append({"repetition":repeat, "load_order":order, "tangent_order":derivative_order,
                       "direct_schur_times_wall_cpu":rows, "state_diagnostics":details,
                       "tangent_times_wall_cpu":tangent_rows, "loaded_wave_error_sigma":error.tolist(),
                       "tangent_relative_difference":float(tangent_error), "max_wave_sigma_max":cap})
        print(f"{physics} {case} repeat {repeat+1}/{repetitions}: "
              f"six-load {rows['direct'][-1][0]:.3f}/{rows['reuse'][-1][0]:.3f} s, "
              f"wave gap {max(error):.3g} sigma", flush=True)
    info = {"material_id":case,"physics":physics,"material_file":str(rig.candidate_path.relative_to(ROOT)),
            "frequency_f0":1.,"grid":rig.environment.n,"ports":rig.count,"read_ports":len(rig.active),
            "setup_wall_cpu_s":setup,"covered_state_tolerance":STATE_TOL,
            "transpose_relative_error": green_error,"transmit_receive_relative_error":port_error,
            "material_direction_central_relative_error":direction_error,"times":trials}
    return info, raw_waves


def aggregate(records):
    output = []
    for case in records:
        timing = case["times"]
        for n in range(len(EXTRA_SHUNTS)):
            summary = {name:np.median([r["direct_schur_times_wall_cpu"][name][n] for r in timing],axis=0)
                       for name in ("direct", "reuse")}
            output.append({"physics":case["physics"],"material_id":case["material_id"], "grid":case["grid"],
                           "loads":n+1,"read_ports":case["read_ports"],"open_ports":case["ports"],
                           "direct_material_rhs":case["read_ports"]*(n+1),"reused_material_rhs":case["ports"],
                           "direct_wall_s":summary["direct"][0], "schur_wall_s":summary["reuse"][0],
                           "direct_cpu_s":summary["direct"][1], "schur_cpu_s":summary["reuse"][1],
                           "wall_speedup_direct_over_schur":summary["direct"][0]/summary["reuse"][0],
                           "wave_difference_sigma":max(r["loaded_wave_error_sigma"][n] for r in timing)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--physics", choices=tuple(CASES), nargs="+", default=tuple(CASES))
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("at least one repeat is required")
    reserve_workstation()
    args.output.mkdir(parents=True, exist_ok=True)
    trials = []
    for physics in args.physics:
        for index, case in enumerate(CASES[physics]):
            if args.case and case not in args.case:
                continue
            record, raw = case_record(physics,case,args.repetitions,index)
            (args.output/f"timing_{case}.json").write_text(json.dumps(record,indent=2)+"\n")
            np.savez_compressed(args.output/f"timing_waves_{case}.npz",**raw)
            trials.append(record)
    rows = aggregate(trials)
    stem = "timing" if not args.case else "timing_provisional"
    with (args.output/f"{stem}_loads.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    (args.output/f"{stem}_contract.json").write_text(json.dumps({
        "machine":platform.platform(),"cpu":platform.processor(),"thread_count":1,"repetitions":args.repetitions,
        "extra_normalized_shunts":EXTRA_SHUNTS,"tolerances": {"state":STATE_TOL,"noise_sigma":SIGMA},
        "per_case":trials,
    },indent=2)+"\n")


if __name__ == "__main__":
    main()
