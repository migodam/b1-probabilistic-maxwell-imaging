"""Budget-prefix blind DBIM and CIE-I using only the legal training archive."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import json
import os
import platform
import re
import sys
import time

import numpy as np
import scipy
from scipy import linalg, optimize, sparse
from scipy.sparse.linalg import LinearOperator, cg

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.base_polarization_20261202.coarse import Coarse
from research.base_polarization_20261202.inverse import (
    CURRENT_AUDITS, STATE_RESIDUAL_LIMIT, _Joint, _data_norm, _quadratic_subproblem,
    _real_matrix, _real_vector,
)
from research.base_polarization_20261202.materials import Material
from research.subcell_interface_inversion_20261202.pulse_fft import DeadlineExceeded, PulseFFT


CHI_MAX = 6.5
PREFIXES = (5.0, 15.0, 45.0)
DBIM_STEPS = 24
CIE_STEPS = 64
AMPLITUDE_N = 4
INITIAL_STYLES = ("constant", "born")
ARMS = {
    "pulse32_cie_i": ("pulse", 32, "cie_i"),
    "pulse32_dbim": ("pulse", 32, "dbim"),
    "rt032_cie_i": ("rt0", 32, "cie_i"),
    "rt032_dbim": ("rt0", 32, "dbim"),
    "pulse64_dbim": ("pulse_fft", 64, "dbim"),
    "subcell32_aniso_dbim": ("subcell_aniso", 32, "dbim"),
    "subcell32_iso_dbim": ("subcell_iso", 32, "dbim"),
}
PUBLIC_FIELDS = frozenset({
    "id", "pol", "y", "theta", "rx_xy", "rx_pol", "rx_train", "tx_train",
    "k", "side", "eps_box", "relative_noise",
})


def read_observation(path, encoded=None):
    """Read a masked archive whose schema excludes full/clean ports and labels."""
    stream = BytesIO(encoded if encoded is not None else path.read_bytes())
    with np.load(stream, allow_pickle=False) as source:
        if set(source.files) != PUBLIC_FIELDS:
            raise ValueError(f"Unexpected fields in legal observation {path.name}")
        data = {key: source[key] for key in PUBLIC_FIELDS}
    ident, pol = str(data["id"]), str(data["pol"])
    if not re.fullmatch(r"in_[A-Za-z0-9_-]+", ident) or ident != path.stem:
        raise ValueError("Expected blinded observation identifier matching its file name")
    if pol not in {"TM", "TE"}:
        raise ValueError("Expected TM or TE")
    if np.shape(data["y"]) != (24, 12) or np.shape(data["theta"]) != (12,):
        raise ValueError("Expected frozen 24 receiver by 12 source training ports")
    if np.shape(data["rx_xy"]) != (24, 2) or np.shape(data["rx_pol"]) != (24, 2):
        raise ValueError("Invalid receiver geometry")
    if not all(np.isfinite(data[key]).all() for key in PUBLIC_FIELDS - {"id", "pol"}):
        raise ValueError("Nonfinite training data or geometry")
    if not np.array_equal(data["eps_box"], [1.0, 1.0 + CHI_MAX]):
        raise ValueError("Training archive material box differs from frozen box")
    if float(data["relative_noise"]) != 0.05:
        raise ValueError("Training archive has a different nominal noise level")
    return data


def model_configuration(config, pol):
    effective = {**config}
    effective.update(config.get("by_polarization", {}).get(pol, {}))
    return effective


class Clock:
    def __init__(self, prefixes):
        self.prefixes = tuple(float(value) for value in prefixes)
        self.cpu, self.wall = time.process_time(), time.perf_counter()
        self.limit = self.prefixes[-1]

    def elapsed(self):
        return {"cpu_s": time.process_time() - self.cpu, "wall_s": time.perf_counter() - self.wall}

    def check(self):
        if time.perf_counter() - self.wall > self.limit:
            raise DeadlineExceeded("wall_limit")


class DenseDerivative:
    def __init__(self, jac):
        self.shape = jac.shape[:2]
        self.a = np.vstack((jac.real.reshape(-1, jac.shape[-1]),
                            jac.imag.reshape(-1, jac.shape[-1])))

    def matvec(self, direction):
        value = self.a @ direction
        return (value[:value.size // 2] + 1j * value[value.size // 2:]).reshape(self.shape)

    def rmatvec(self, weight):
        return self.a.T @ _real_vector(weight)

    def column_norm_squared(self):
        return np.einsum("ri,ri->i", self.a, self.a)


class CellBackend:
    def __init__(self, kind, n, method, data, clock):
        self.kind, self.n, self.method, self.clock = kind, n, method, clock
        args = (str(data["pol"]), n, float(data["side"]), float(data["k"]),
                data["theta"], data["rx_xy"], data["rx_pol"])
        if kind == "pulse_fft":
            self.model = PulseFFT(*args, check_budget=clock.check)
        else:
            self.model = Coarse(*args, method=kind)
        self.lo = np.zeros(n**2)
        self.hi = np.full(n**2, CHI_MAX)
        self.last_p = None
        self.stats = getattr(self.model, "stats", {})

    def start(self, m32):
        grid = np.asarray(m32).reshape(32, 32)
        factor = self.n // 32
        return np.repeat(np.repeat(grid, factor, axis=0), factor, axis=1).ravel()

    def solve(self, q):
        if self.kind == "pulse_fft":
            state = self.model.solve(q, warm=self.last_p)
            if np.isfinite(state.residual) and state.residual <= STATE_RESIDUAL_LIMIT:
                self.last_p = state.p
            return state
        return self.model.forward(q, jac=self.method == "dbim")

    def tangent(self, state):
        if self.kind == "pulse_fft":
            return self.model.tangent(state)
        return DenseDerivative(state.jac)

    def material(self, q):
        return {"mean_chi": q.reshape(self.n, self.n)}


def amplitude_interpolant(n, nodes):
    """Bilinear convex interpolation on the closed square of coarse cells."""
    t = np.linspace(0.0, nodes - 1, n)
    low = np.minimum(t.astype(int), nodes - 2)
    fractional = t - low
    rows = np.repeat(np.arange(n), 2)
    cols = np.column_stack((low, low + 1)).ravel()
    weights = np.column_stack((1.0 - fractional, fractional)).ravel()
    one = sparse.csr_matrix((weights, (rows, cols)), shape=(n, nodes))
    return sparse.kron(one, one, format="csr")


@dataclass
class InterfaceState:
    y: np.ndarray
    residual: float
    state: object
    cache: object
    scalars: np.ndarray | None


class InterfaceBackend:
    def __init__(self, kind, n, data, config):
        from research.subcell_interface_inversion_20261202.forward import WaveSolver
        from research.subcell_interface_inversion_20261202.interface import Interface

        pol = str(data["pol"])
        self.kind, self.n, self.pol = kind, n, pol
        self.stats = {}
        self.amp_n = int(config.get("amplitude_nodes_per_axis", AMPLITUDE_N))
        self.amp_map = amplitude_interpolant(n, self.amp_n)
        wave_refine = int(config["refine"])
        wave_options = config.get("wave_options", {})
        coefficient_refine = wave_refine * int(wave_options.get("moments", 1))
        self.interface = Interface(n=n, refine=coefficient_refine, side=float(data["side"]),
                                   **config.get("interface_options", {}))
        self.wave = WaveSolver(
            pol, data["theta"], data["rx_xy"], data["rx_pol"], n=n,
            refine=wave_refine, order=int(config["order"]),
            k=float(data["k"]), side=float(data["side"]), **wave_options,
        )
        self.lo = np.zeros(n**2 + self.amp_n**2)
        self.hi = np.full_like(self.lo, CHI_MAX)
        phase_scaling = sparse.eye(n**2, format="csr") / CHI_MAX
        self.decoder = sparse.block_diag((phase_scaling, self.amp_map), format="csr")

    def start(self, m32):
        m32 = np.asarray(m32).reshape(-1)
        amplitude = max(CHI_MAX / 2.0, float(np.max(m32)))
        return np.r_[CHI_MAX * (m32 / amplitude), np.full(self.amp_n**2, amplitude)]

    def _decode(self, q):
        cell_count = self.n**2
        phi = q[:cell_count].reshape(self.n, self.n) / CHI_MAX
        nodes = q[cell_count:].reshape(self.amp_n, self.amp_n)
        amplitude = (self.amp_map @ nodes.ravel()).reshape(self.n, self.n)
        return phi, amplitude, nodes

    def solve(self, q):
        phi, amp, _ = self._decode(q)
        iso = self.kind == "subcell_iso" and self.pol == "TE"
        coefficients, cache = self.interface.coefficients(phi, amp, "TM" if iso else self.pol)
        scalars = coefficients if iso else None
        if iso:
            inv = 1.0 / scalars
            coefficients = np.stack((inv, inv, np.zeros_like(inv)), axis=-1)
        wave_state = self.wave.solve(coefficients)
        return InterfaceState(wave_state.y, wave_state.residual, wave_state, cache, scalars)

    def tangent(self, state):
        derivative = self.wave.jacobian(state.state)
        if state.scalars is not None:
            derivative = -(derivative[..., 0] + derivative[..., 1]) / state.scalars**2
        coeff_tangent = self.interface.jacobian(state.cache) @ self.decoder
        rows = derivative.reshape(derivative.shape[0] * derivative.shape[1], -1)
        jac = (coeff_tangent.T @ rows.T).T.reshape(*derivative.shape[:2], self.lo.size)
        return DenseDerivative(jac)

    def material(self, q):
        phi, amplitude, nodes = self._decode(q)
        return {"phi": phi, "amplitude": amplitude, "amplitude_nodes": nodes,
                "mean_chi": phi * amplitude}


def common_start(data, style, backend, stats, clock):
    if style == "constant":
        return np.full(32**2, 0.35)
    if style != "born":
        raise ValueError(f"Unknown initialization {style!r}")
    y = data["y"]
    ynorm = _data_norm(y)
    vacuum = np.zeros(32**2)
    if isinstance(backend, CellBackend) and backend.kind == "pulse" and backend.n == 32:
        jac = backend.model.forward(vacuum, jac=True).jac
    else:
        reference = PulseFFT(
            str(data["pol"]), 32, float(data["side"]), float(data["k"]),
            data["theta"], data["rx_xy"], data["rx_pol"], check_budget=clock.check,
        )
        jac = reference.vacuum_tangent().dense()
    basis = Material(32, "pulse")
    matrix = _real_matrix(jac / ynorm, basis)
    q, scale, nit = _quadratic_subproblem(
        matrix, -_real_vector(y / ynorm), vacuum, basis, 0.10, 12, stats,
        "born_subproblem_evaluations",
    )
    stats.update(born_damping=float(scale), born_material_iterations=nit)
    return q


def distorted_direction(derivative, delta, q, lo, hi, ynorm, clock):
    """Bounded damped distorted-Born step; thin exact or matrix-free seed."""
    inv_norm = 1.0 / ynorm
    norm_diag = derivative.column_norm_squared() * inv_norm**2
    damping = 1e-3 * max(float(np.mean(norm_diag)), 1e-15)
    gradient = derivative.rmatvec(delta) * inv_norm
    values = {"distortion_damping": damping, "subproblem_evaluations": 0}

    def matvec(direction):
        return derivative.matvec(direction) * inv_norm

    def normal(direction):
        clock.check()
        return derivative.rmatvec(matvec(direction)) * inv_norm + damping * direction

    if isinstance(derivative, DenseDerivative):
        a = derivative.a * inv_norm
        gram = a @ a.T
        gram.flat[::gram.shape[0] + 1] += damping
        dual = linalg.solve(gram, -_real_vector(delta), assume_a="pos", check_finite=False)
        seed_step = a.T @ dual
        values.update(seed_solver="exact_damped_port_gram")
    else:
        op = LinearOperator((q.size, q.size), matvec=normal, dtype=np.float64)
        preconditioner = LinearOperator((q.size, q.size),
                                        matvec=lambda v: v / (norm_diag + damping),
                                        dtype=np.float64)
        seed_step, info = cg(op, -gradient, rtol=1e-3, atol=0.0,
                             maxiter=24, M=preconditioner)
        values.update(seed_solver="matrix_free_cg_24", seed_cg_info=int(info))
    clock.check()

    def objective(x):
        values["subproblem_evaluations"] += 1
        step = x - q
        hstep = normal(step)
        return float(step @ (gradient + 0.5 * hstep)), gradient + hstep

    seed = np.clip(q + seed_step, lo, hi)
    useful = objective(seed)[0] < 0.0
    opt = optimize.minimize(
        objective, seed if useful else q, method="L-BFGS-B", jac=True,
        bounds=optimize.Bounds(lo, hi),
        options={"maxiter": 11 if useful else 12, "maxls": 14, "gtol": 1e-11, "ftol": 1e-13},
    )
    direction = opt.x - q
    slope = float(gradient @ direction)
    values["material_iterations"] = int(opt.nit)
    if slope >= -1e-14:
        lipschitz = max(float(np.max(norm_diag)), 1e-15)
        direction = np.clip(q - gradient / lipschitz, lo, hi) - q
        slope = float(gradient @ direction)
    return direction, slope, values


def finite_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def choose_prefixes(audits, prefixes):
    """Choose by noisy relative training error among all completed physical audits."""
    scores = {}
    for rule in ("wall", "cpu", "wall_and_cpu"):
        values = {}
        for cut in prefixes:
            candidates = [(i, a) for i, a in enumerate(audits) if a["physical_qualified"]]
            if rule != "cpu":
                candidates = [(i, a) for i, a in candidates if a["wall_s"] <= cut]
            if rule != "wall":
                candidates = [(i, a) for i, a in candidates if a["cpu_s"] <= cut]
            values[str(float(cut))] = min(candidates, key=lambda pair: pair[1]["train_rel"])[0] if candidates else None
        scores[rule] = values
    return scores


def run_lane(data, arm, style, config, *, prefixes=PREFIXES, max_steps=None):
    """Run one cold lane, output only native materials and fit predictions."""
    kind, n, method = ARMS[arm]
    if str(data["pol"]) == "TM" and kind in {"rt0", "subcell_iso"}:
        raise ValueError("The arm is defined only for TE")
    if max_steps is None:
        max_steps = CIE_STEPS if method == "cie_i" else DBIM_STEPS
    config = model_configuration(config, str(data["pol"]))
    clock = Clock(prefixes)
    ynorm = _data_norm(data["y"])
    audits, parameters, predictions, iterations = [], [], [], []
    stats = {"original_solves": 0, "exact_tangents": 0}
    times = {}
    q = state = initial = backend = joint = None
    in_progress = {"stage": "geometry_setup", "iteration": 0}
    stop = "iteration_limit"
    raw_prediction_index = None
    completed_iteration = 0
    last_audit_iteration = None

    def physical(q_candidate, phase, iteration, alpha=None):
        clock.check()
        in_progress.update(stage=phase, iteration=iteration, alpha=alpha)
        stats["original_solves"] += 1
        prediction = backend.solve(q_candidate)
        delta = (prediction.y - data["y"]) / ynorm
        entry = dict(
            iteration=iteration, role=phase, alpha=alpha,
            train_rel=finite_float(np.linalg.norm(delta)),
            solution_residual=finite_float(prediction.residual),
        )
        if isinstance(prediction, InterfaceState):
            entry["forward_stats"] = prediction.state.stats
        entry["physical_qualified"] = (entry["train_rel"] is not None and
                                       entry["solution_residual"] is not None and
                                       entry["solution_residual"] <= STATE_RESIDUAL_LIMIT and
                                       bool(np.all(q_candidate >= backend.lo)) and
                                       bool(np.all(q_candidate <= backend.hi)))
        parameters.append(q_candidate.copy())
        predictions.append(prediction.y.copy())
        audits.append(entry)
        entry.update(clock.elapsed())
        return prediction, len(audits) - 1

    try:
        if kind.startswith("subcell"):
            backend = InterfaceBackend(kind, n, data, config)
        else:
            backend = CellBackend(kind, n, method, data, clock)
        times["geometry_setup"] = clock.elapsed()
        clock.check()
        in_progress.update(stage="legal_initialization")
        common = common_start(data, style, backend, stats, clock)
        q = initial = backend.start(common)
        times["initialization_complete"] = clock.elapsed()
        state, raw_prediction_index = physical(q, "initial_audit", 0)
        last_audit_iteration = 0
        clock.check()
        if method == "cie_i":
            in_progress.update(stage="cie_i_setup")
            basis = Material(n, "pulse")
            joint = _Joint(backend.model, data["y"], method, float(data["relative_noise"]), stats)
            knots = set(CURRENT_AUDITS) | {max_steps}
            times["cie_i_setup_complete"] = clock.elapsed()
            for iteration in range(1, max_steps + 1):
                clock.check()
                in_progress.update(stage="cie_i_step", iteration=iteration)
                q, detail = joint.step(q, basis, iteration, max_steps)
                completed_iteration = iteration
                raw_prediction_index = None
                iterations.append({**detail, "iteration": iteration, **clock.elapsed()})
                if iteration in knots:
                    _, raw_prediction_index = physical(q, "cie_i_audit", iteration)
                    last_audit_iteration = iteration
        else:
            for iteration in range(1, max_steps + 1):
                clock.check()
                if not audits[raw_prediction_index]["physical_qualified"]:
                    stop = "native_state_unqualified"
                    break
                in_progress.update(stage="distorted_tangent", iteration=iteration)
                stats["exact_tangents"] += 1
                derivative = backend.tangent(state)
                clock.check()
                in_progress.update(stage="distorted_subproblem", iteration=iteration)
                delta = (state.y - data["y"]) / ynorm
                direction, slope, detail = distorted_direction(
                    derivative, delta, q, backend.lo, backend.hi, ynorm, clock
                )
                detail["iteration"] = iteration
                if slope >= -1e-14:
                    stop = "no_descent_in_tested_directions"
                    iterations.append({**detail, "stop": stop, **clock.elapsed()})
                    break
                before = 0.5 * float(np.vdot(delta, delta).real)
                for attempt in range(12):
                    alpha = 0.5**attempt
                    proposal = np.clip(q + alpha * direction, backend.lo, backend.hi)
                    proposed, audit_index = physical(proposal, "dbim_trial", iteration, alpha)
                    entry = audits[audit_index]
                    native_accept = (entry["physical_qualified"] and
                                     0.5 * entry["train_rel"]**2 <= before + 1e-4 * alpha * slope)
                    entry["native_accepted"] = bool(native_accept)
                    if native_accept:
                        completed_iteration = iteration
                        q, state, raw_prediction_index = proposal, proposed, audit_index
                    clock.check()
                    if native_accept:
                        detail.update(alpha=alpha, accepted_audit=audit_index, trial_evaluations=attempt+1)
                        break
                    del proposed
                else:
                    stop = "original_line_search_exhausted"
                    iterations.append({**detail, "stop": stop, "trial_evaluations": 12, **clock.elapsed()})
                    break
                iterations.append({**detail, **clock.elapsed()})
        clock.check()
    except DeadlineExceeded as exc:
        stop = str(exc)
    except np.linalg.LinAlgError as exc:
        stop = "native_linear_solve_failure"
        stats["numeric_error"] = str(exc)

    choices = choose_prefixes(audits, prefixes)
    final = clock.elapsed()
    audit_parameters = np.stack(parameters) if parameters else np.empty((0, 0))
    audit_predictions = np.stack(predictions) if predictions else np.empty((0, *data["y"].shape), dtype=complex)
    arrays = {"audit_parameters": audit_parameters, "audit_predictions": audit_predictions,
              "training_y": data["y"]}
    if initial is not None:
        arrays.update(initial_parameters=initial, raw_parameters=q)
        arrays.update({"initial_" + key: value for key, value in backend.material(initial).items()})
        arrays.update({"raw_" + key: value for key, value in backend.material(q).items()})
    if raw_prediction_index is not None:
        arrays["raw_training_prediction"] = audit_predictions[raw_prediction_index]
    if joint is not None:
        arrays["raw_auxiliary_current"] = joint.p
        arrays["raw_auxiliary_state"] = joint.u
    for rule, cutoffs in choices.items():
        for budget, index in cutoffs.items():
            if index is None:
                continue
            label = f"selected_{rule}_{float(budget):g}s_"
            arrays[label + "parameters"] = audit_parameters[index]
            arrays[label + "training_prediction"] = audit_predictions[index]
            arrays.update({label + key: value
                           for key, value in backend.material(audit_parameters[index]).items()})
    metadata = {
        "id": str(data["id"]), "polarization": str(data["pol"]), "arm": arm,
        "physical_kind": kind, "n": n, "method": method, "start": style,
        "stop": stop, "requested_iterations": max_steps,
        "completed_iterations": completed_iteration, "last_cie_audit_iteration": last_audit_iteration,
        "raw_prediction_index": raw_prediction_index, "prefixes_s": list(prefixes),
        "choices": choices, "limits": {"wall_s": clock.limit, "cpu_s": None},
        "audits": audits, "iterations": iterations,
        "last_operation": in_progress, "stages": times, "total": final, "stats": stats,
        "backend_stats": {} if backend is None else backend.stats,
    }
    if kind.startswith("subcell"):
        metadata["subcell_config"] = config
        if backend is not None:
            metadata["coefficient_refine"] = backend.interface.refine
        metadata["parameter_layout"] = [f"{n*n} cell area fractions multiplied by 6.5",
                                        f"{int(config.get('amplitude_nodes_per_axis', AMPLITUDE_N))**2} contrast amplitudes at interpolation nodes"]
    return metadata, arrays


def atomic_dump(path, metadata, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    npz = path.with_suffix(".npz")
    temp_npz = path.with_suffix(".tmp.npz")
    temp_json = path.with_suffix(".tmp.json")
    np.savez_compressed(temp_npz, **arrays)
    metadata["arrays_sha256"] = sha256(temp_npz.read_bytes()).hexdigest()
    temp_json.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    os.replace(temp_npz, npz)
    os.replace(temp_json, path)


def check_existing(path, expected):
    record = json.loads(path.read_text())
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Existing lane differs in {key}: {path}")
    digest = sha256(path.with_suffix(".npz").read_bytes()).hexdigest()
    if digest != record.get("arrays_sha256"):
        raise ValueError(f"Existing lane archive digest mismatch: {path}")


def synthetic_inputs():
    """Independent synthetic smoke, deliberately unrelated to study objects."""
    theta = np.array([0.49, 2.02, 3.92])
    angle = np.array([0.4, 1.75, 3.2, 5.4])
    xy = 2.3 * np.column_stack((np.cos(angle), np.sin(angle)))
    polar = np.column_stack((-np.sin(angle), np.cos(angle)))
    n = 13
    grid = (np.arange(n) + .5 - n / 2) * 2.0 / n
    m = (1.1 * np.exp(-((grid[None, :] - .132)**2 + (grid[:, None] + .243)**2) / .077)).ravel()
    rng = np.random.default_rng(270512)
    for pol in ("TM", "TE"):
        source = Coarse(pol, n, 2.0, 2 * np.pi, theta, xy, polar)
        clean = source.forward(m).y
        noise = rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
        y = clean + 0.05 * noise * np.linalg.norm(clean) / np.linalg.norm(noise)
        yield dict(id=f"synthetic_{pol}", pol=pol, y=y, theta=theta, rx_xy=xy, rx_pol=polar,
                   side=2.0, k=2 * np.pi, relative_noise=0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gate", type=Path, help="JSON release with stage1b_authorized=true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip already sealed matching lanes")
    parser.add_argument("--arm", choices=ARMS, action="append", help="Run only the supplied arms")
    parser.add_argument("--arm-rotation", type=int, default=0, help="First observation's arm-order offset")
    args = parser.parse_args()
    config_bytes = None if args.config is None else args.config.read_bytes()
    config_hash = None if config_bytes is None else sha256(config_bytes).hexdigest()
    if args.synthetic:
        if args.input or args.gate:
            parser.error("The synthetic smoke cannot consume study archives")
        gate_hash = None
        config = {"refine": 1, "order": 1} if config_bytes is None else json.loads(config_bytes)
        records = [(data, None) for data in synthetic_inputs()]
    else:
        if not args.input or args.gate is None or args.config is None:
            parser.error("The study requires blinded input, frozen configuration and explicit Stage 1A release")
        gate_bytes = args.gate.read_bytes()
        gate = json.loads(gate_bytes)
        if gate.get("stage1b_authorized") is not True:
            parser.error("Stage 1B gate has not authorized study inversion")
        config = json.loads(config_bytes)
        if gate.get("configuration_sha256") != config_hash:
            parser.error("Gate receipt does not match the frozen configuration bytes")
        gate_hash = sha256(gate_bytes).hexdigest()
        records = []
        for path in args.input:
            encoded = path.read_bytes()
            records.append((read_observation(path, encoded), sha256(encoded).hexdigest()))
    if len({str(data["id"]) for data, _ in records}) != len(records):
        parser.error("Observation identifiers must be unique within the invocation")
    runtime = {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "thread_environment": {key: os.environ.get(key) for key in
                               ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
    }
    if any(runtime["thread_environment"][key] != "1" for key in runtime["thread_environment"]):
        parser.error("Initialize with VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1")
    for object_index, (data, observation_hash) in enumerate(records):
        allowed = [arm for arm, (kind, _, _) in ARMS.items()
                   if (str(data["pol"]) == "TE" or kind not in {"rt0", "subcell_iso"})
                   and (args.arm is None or arm in args.arm)]
        if not allowed:
            parser.error(f"No allowed arms for polarization {data['pol']}")
        # Round-robin order reduces monotone temperature/scheduling imbalance.
        offset = (object_index + args.arm_rotation) % len(allowed)
        arms = allowed[offset:] + allowed[:offset]
        for style in INITIAL_STYLES:
            for arm in arms:
                filename = args.output / str(data["id"]) / f"{arm}__{style}.json"
                expected = dict(id=str(data["id"]), arm=arm, start=style,
                                observation_sha256=observation_hash, gate_sha256=gate_hash,
                                configuration_sha256=config_hash, synthetic=bool(args.synthetic))
                receipt_exists, array_exists = filename.exists(), filename.with_suffix(".npz").exists()
                if receipt_exists != array_exists:
                    raise ValueError(f"Incomplete lane archive and receipt pair: {filename}")
                if receipt_exists:
                    if args.resume:
                        check_existing(filename, expected)
                        continue
                    raise FileExistsError(f"Immutable lane already exists: {filename}")
                record, arrays = run_lane(data, arm, style, config, max_steps=2 if args.synthetic else None)
                record.update(runtime=runtime, arm_rotation=offset, **expected)
                atomic_dump(filename, record, arrays)
                print(f'{data["id"]} {arm} {style} {record["stop"]} '
                      f'{record["total"]["wall_s"]:.3f} s', flush=True)


if __name__ == "__main__":
    main()
