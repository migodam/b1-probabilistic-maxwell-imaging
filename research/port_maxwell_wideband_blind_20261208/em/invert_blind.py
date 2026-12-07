"""Fit four arms using legal raw training waves only."""

import argparse
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from acquisition import make_fixture
from blind_models import Chart, OBS_BLOCKS, apply_load, make_array, upper_indices, regularization_matrix
from raw_reference import fixed_background


ARMS = ("full", "drop_feedback", "drop_cross", "co_only")
TRAIN = OBS_BLOCKS[:3]
TV_EPSILON = .18
TV_WEIGHT = 2.
RIDGE = .08
ANIS_RIDGE = .7


class Problem:
    def __init__(self, fixtures, packet, arm, chart_variant="clamped"):
        self.arm = arm
        self.sigma = float(packet["sigma"])
        self.entries = []
        for name, fixture in fixtures.items():
            array = fixture.array
            mask = upper_indices(array, name, arm=arm)
            standards = packet.get(f"{name}_standards")
            background = fixture.background if standards is None else fixed_background(
                standards, array, name, sigma=packet.get("standard_sigma"))
            self.entries.append((name, fixture, background, Chart(fixture.points, chart_variant), mask, packet[name]))
        layout = self.entries[0][3]
        self.n_iso, self.dim = layout.n_iso, layout.dim
        self.differences = regularization_matrix(layout.nodes)
        self.ridge = np.r_[np.full(self.n_iso, RIDGE), np.full(self.dim-self.n_iso, ANIS_RIDGE)]
        self.low, self.high = layout.bounds()

    def raw_state(self, material, earlier=None):
        all_data = []
        for j, (name, physical, background, chart, mask, measured) in enumerate(self.entries):
            start = None if earlier is None else earlier[j]["field"]
            x = chart.evaluate(material, physical.frequency)
            dz, fields, error, steps = physical.state(x, tolerance=2e-7, start=start)
            waves, _ = apply_load(background, dz, physical.array, name, self.arm)
            wave = waves[:, mask[0], mask[1]]
            residual = ((wave - measured) / self.sigma).ravel()
            all_data.append(dict(field=fields, dz=dz, wave=wave, residual=residual, error=error, krylov=steps))
        return all_data

    def regularizer(self, material):
        iso = material[:self.n_iso]
        diff = self.differences @ iso
        scale = np.sqrt(diff**2 + TV_EPSILON**2)
        phi = 0.5 * np.dot(self.ridge, material**2) + TV_WEIGHT * np.sum(scale - TV_EPSILON)
        gradient = self.ridge * material
        gradient[:self.n_iso] += self.differences.T @ (TV_WEIGHT * diff / scale)
        laplacian = np.diag(self.ridge)
        laplacian[:self.n_iso, :self.n_iso] += self.differences.T @ ((TV_WEIGHT / scale)[:, None] * self.differences)
        return phi, gradient, laplacian

    def value(self, material, data):
        error = sum(float(np.vdot(row["residual"], row["residual"]).real) for row in data)
        return 0.5 * error + self.regularizer(material)[0], error / sum(len(row["residual"]) for row in data)

    def tangent(self, material, data):
        jacobian, residual = [], []
        for row, (name, fixture, background, chart, mask, _) in zip(data, self.entries):
            tangent = chart.jacobian(material, row["field"], fixture.h, fixture.frequency)
            _, tensor = apply_load(background, row["dz"], fixture.array, name, self.arm, tangent)
            d = np.moveaxis(tensor[:, :, mask[0], mask[1]], 1, -1).reshape(-1, self.dim) / self.sigma
            jacobian.extend([d.real, d.imag])
            residual.extend([row["residual"].real, row["residual"].imag])
        return np.concatenate(jacobian), np.concatenate(residual)

    def fit(self, initial, max_trials, seconds, log_start):
        start = perf_counter()
        state = self.raw_state(initial)
        best = initial.copy()
        value, train_ms = self.value(best, state)
        record = [{"trial": 0, "value": value, "train_sigma": train_ms**.5,
                   "wall_seconds": perf_counter() - log_start, "accepted": True,
                   "max_state_residual": float(max(row["error"] for row in state))}]
        damping = .035
        changed = True
        stop = "trial_limit"
        for trial in range(1, max_trials + 1):
            if perf_counter() - start >= seconds:
                stop = "wall_limit"
                break
            if changed:
                j, r = self.tangent(best, state)
                _, reg_gradient, reg_hessian = self.regularizer(best)
                gradient = j.T @ r + reg_gradient
                gram = j.T @ j + reg_hessian
                diag = np.maximum(np.diag(gram), .45)
                fixed = ((best <= self.low + 1e-12) & (gradient > 0)) | ((best >= self.high - 1e-12) & (gradient < 0))
                free = np.flatnonzero(~fixed)
                gram_free = gram[np.ix_(free, free)]
            step = np.zeros_like(best)
            step[free] = solve(gram_free + damping * np.diag(diag[free]), -gradient[free], assume_a="pos",
                               check_finite=False)
            candidate = np.clip(best + step, self.low, self.high)
            if np.linalg.norm(candidate-best) < 1e-7:
                stop = "stationary_projected_step"
                break
            fresh = self.raw_state(candidate, state)
            updated, updated_train = self.value(candidate, fresh)
            changed = updated < value
            row = {"trial": trial, "value": updated, "train_sigma": updated_train**.5,
                   "wall_seconds": perf_counter() - log_start, "accepted": bool(changed),
                   "damping": damping, "max_state_residual": float(max(item["error"] for item in fresh))}
            record.append(row)
            if changed:
                best, state, value, train_ms = candidate, fresh, updated, updated_train
                damping = max(damping / 2.2, 2e-5)
            else:
                damping = min(damping * 8., 1e4)
        return best, float(train_ms**.5), stop, record, state


def load_packet(directory, identifier, arm, allow_unqualified):
    storage = "co_only" if arm == "co_only" else "legal"
    with np.load(directory / storage / f"{identifier}.npz", allow_pickle=False) as packet:
        usable = {name: packet[name] for name in (*TRAIN, "observation_id", "sigma",
                  "gap", "loss", "reference", "fixed_tuner", "qualified")}
        for block in TRAIN:
            key = f"{block}_standards"
            if key in packet:
                usable[key] = packet[key]
        if "standard_sigma" in packet:
            usable["standard_sigma"] = float(packet["standard_sigma"])
    if not bool(usable["qualified"]) and not allow_unqualified:
        raise ValueError(f"{identifier}: forward refinement gate is incomplete")
    return usable


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.identifiers or sorted(path.stem for path in (args.data / "legal").glob("*.npz"))
    if not names:
        raise ValueError("No legal training packets")
    bank = {}
    for case, name in enumerate(names):
        # Round-robin arm order over independent cases.
        suffix = name.rsplit("_", 1)[-1]
        order = int(suffix) if suffix.isdigit() else case
        arms = np.roll(args.arms, order % len(args.arms))
        for arm in arms:
            stored = args.out / f"{name}__{arm}.npz"
            if stored.exists():
                continue
            packet = load_packet(args.data, name, arm, args.allow_unqualified)
            material = np.zeros(Chart.dimension_for(args.chart))
            records, timings = [], []
            case_start = perf_counter()
            for n, trials in args.stages:
                key = (n, float(packet["gap"]), float(packet["loss"]), float(packet["reference"]), bool(packet["fixed_tuner"]))
                if key not in bank:
                    array = make_array(gap=key[1], loss=key[2], reference=key[3])
                    now = perf_counter()
                    bank[key] = {block: make_fixture(n, array, block, "pulse", args.workers, fixed_tuner=key[-1])
                                 for block in TRAIN}
                    print(f"common setup n{n}: {perf_counter()-now:.2f}s", flush=True)
                problem = Problem(bank[key], packet, arm, args.chart)
                start = perf_counter()
                material, train, stop, history, last = problem.fit(material, trials, args.seconds, case_start)
                timings.append(perf_counter() - start)
                records.append({"grid": n, "stop": stop, "trace": history})
                print(f"{name} {arm} n{n}: {train:.4f}sigma in {timings[-1]:.2f}s ({stop})", flush=True)
            predicted = {f"{block}_fit": row["wave"] for block, row in zip(TRAIN, last)}
            partial = stored.with_suffix(".partial.npz")
            np.savez_compressed(partial, material=material, observation_id=name, arm=arm,
                                chart=args.chart,
                                training_rms_sigma=train, qualified=packet["qualified"], seconds=np.array(timings),
                                elapsed_seconds=perf_counter()-case_start,
                                peak_rss=getrusage(RUSAGE_SELF).ru_maxrss,
                                stage_grids=[n for n, _ in args.stages], **predicted)
            stored.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n")
            partial.replace(stored)


if __name__ == "__main__":
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("--data", type=Path, required=True)
    par.add_argument("--out", type=Path, required=True)
    par.add_argument("--identifiers", nargs="+")
    par.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    par.add_argument("--stages", type=lambda text: tuple(map(int, text.split(":"))), nargs="+", default=[(9, 10), (13, 6)])
    par.add_argument("--seconds", type=float, default=220)
    par.add_argument("--workers", type=int, default=1)
    par.add_argument("--chart", choices=["centered", "clamped", "normalized"], default="centered")
    par.add_argument("--allow-unqualified", action="store_true")
    run(par.parse_args())
