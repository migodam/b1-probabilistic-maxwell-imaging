"""Run one sealed observation and one method under an original-physics clock."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
from time import perf_counter, process_time

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from cie import CIEStep, CurrentSpace, receiver_basis, sqnorm, stabilized_weights, tiles, weak_prior
from focus import focus_statistics, tile_sources
from inputs import load_public
from physical import BackgroundSolver, GreenFFT, UnqualifiedSolve


PRIMARY = ("soft", "vl", "fbe", "b1", "b2")
METHODS = (*PRIMARY, "vl03", "b1zero", "b2zero", "b2random", "b1exact", "b2exact",
           "b1ret", "b2ret", "b1shared", "b2shared")


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_npz(path, **arrays):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, **arrays)
    temp.replace(path)


@dataclass
class State:
    material: np.ndarray
    current: np.ndarray
    field: np.ndarray
    predicted: np.ndarray
    engine: BackgroundSolver


class Deadline(Exception):
    pass


class CampaignCase:
    def __init__(self, path, method, config, seconds):
        self.wall = perf_counter()
        self.cpu = process_time()
        self.deadline = self.wall + seconds
        data, self.meta = load_public(path)
        self.s = np.ascontiguousarray(data["S"])
        self.b = np.asfortranarray(data["B"])
        self.y = np.asfortranarray(data["Y"])
        if not np.all(data["mask"]):
            raise ValueError("An observation must expose a common receiver panel")
        self.noise_radius = float(data["delta"])
        self.y2 = sqnorm(self.y)
        self.radius, self.k = float(data["radius"]), float(data["k0"])
        self.centers, self.angles = data["centers"], data["tx_angles"]
        self.electrical = self.k / (2 * np.pi)
        self.side = int(round(len(self.b)**.5))
        self.method, self.config, self.seconds = method, config, seconds
        self.upper = float(config["chi_upper"])
        self.counts = Counter()
        self.green = GreenFFT(self.side, 1., self.k, self.radius, self.counts)
        self.history, self.candidates = [], []
        self.best = None
        self.updates = 0
        self.stage = "start"
        self.diagnostics = {}

    def check(self):
        if perf_counter() >= self.deadline:
            raise Deadline

    def now(self):
        return perf_counter() - self.wall

    def engine(self, m):
        options = dict(self.config.get("physical", {}))
        return BackgroundSolver(self.green, m, **options)

    def audit(self, material, label, previous=None):
        self.check()
        wall = self.now()
        self.counts["original_audits_attempted"] += 1
        engine = self.engine(material)
        result = engine.forward(self.b, self.s, initial=previous, require_qualified=False,
                                deadline=self.deadline)
        eligible = bool(result.solve.qualified and self.now() <= self.seconds)
        row = dict(kind="original_audit", stage=self.stage, label=label, update=self.updates,
                   started_wall_s=wall, wall_s=self.now(), cpu_s=process_time() - self.cpu,
                   qualified=eligible, solve=result.solve.receipt(), solver_setup=engine.setup)
        self.history.append(row)
        if not eligible:
            return None
        norm = sqnorm(result.prediction - self.y) / self.y2
        phi = .5 * norm + weak_prior(material, self.side)
        row.update(phi=phi, train_res=float(np.sqrt(norm)), candidate=len(self.candidates))
        self.counts["original_audits_qualified"] += 1
        self.counts["raw_receiver_forward_RHS"] += self.b.shape[1]
        self.candidates.append((material.copy(), row))
        if self.best is None or phi < self.best[1]["phi"]:
            self.best = material.copy(), row, result.prediction.copy()
        return State(material.copy(), result.current, result.total_field, result.prediction, engine)

    def global_fit(self, initial):
        j, v = receiver_basis(self.s, self.y, self.counts, self.config["receiver_relative_cut"])
        self.diagnostics["initial_receiver_rank"] = v.shape[1]
        m = initial.material
        power = self.config["global_loss_depth"] if self.method == "vl" else .3
        attenuation = [power, .25 * power, 0.] if self.method in ("vl", "vl03") else [0.] * 3
        wavelengths = self.electrical
        if self.method == "fbe":
            bands = np.ceil(wavelengths * np.asarray(self.config["fbe_bands_per_lambda"])).astype(int)
            basis = v[:, :0]
        else:
            bands = np.maximum([5, 8, 10], np.ceil(wavelengths * np.array([1., 1.5, 2.])).astype(int))
            basis = v
        self.diagnostics.update(spatial_band=bands.tolist(), alpha_per_unit_roi=attenuation)
        beta = self.config["beta_material"]
        caps = self.config["global_stage_steps"]
        sparse_audits = self.config.get("global_audit_mode") == "stage_edges"
        dw = stabilized_weights(self.y)
        last_state = initial
        for stage, (band, alpha, cap) in enumerate(zip(bands, attenuation, caps, strict=True)):
            self.stage = f"global_{stage + 1}"
            space = CurrentSpace(self.side, band, basis, self.counts, circular=self.method == "fbe")
            k = self.green.with_attenuation(alpha)
            zero = np.zeros_like(m)
            inner = CIEStep(k, self.s, self.y, self.b, zero, j, m, space, dw, self.counts)
            for step in range(1, cap + 1):
                self.check()
                inner.step(beta[0], beta[stage], self.upper)
                self.updates += 1
                early = step == 4 and (not sparse_audits or stage == 2)
                periodic = step % self.config["global_audit_stride"] == 0 and (not sparse_audits or stage == 2)
                if step == cap or early or periodic:
                    state = self.audit(inner.m, self.stage, last_state.current)
                    if state is not None:
                        last_state = state
            j, m = inner.j, inner.m

    def make_source_panels(self, windows):
        if not self.method.startswith("b2"):
            return [None] * len(windows)
        cfg = self.config
        radius = cfg["focus_radius_lambda"] / self.electrical
        count = cfg["focus_rank"]
        panels, focus_metrics = [], []
        rng = np.random.default_rng(202611302)
        for window in windows:
            self.check()
            if self.method == "b2random":
                z = rng.standard_normal((self.b.shape[1], count))
                z = z + 1j * rng.standard_normal(z.shape)
                panel = linalg.qr(z, mode="economic", check_finite=False)[0]
            else:
                panel = tile_sources(self.b, self.centers, self.k, self.angles, window.center,
                                     radius, cfg["focus_ridge"], count)
            panels.append(panel)
            distances = np.linalg.norm(self.centers - window.center, axis=1) * self.electrical
            energies = [focus_statistics(z, distances, cfg["focus_radius_lambda"])
                        for z in (self.b @ panel).T]
            pooled = np.sqrt(np.sum(np.abs(self.b @ panel)**2, axis=1))
            focus_metrics.append(dict(center=window.center.tolist(), individual=energies,
                                      pooled=focus_statistics(pooled, distances, cfg["focus_radius_lambda"]),
                                      orthogonality_defect=float(np.linalg.norm(
                                          panel.conj().T @ panel - np.eye(count)))))
            self.counts["virtual_source_panels"] += 1
        self.diagnostics["beam_panels"] = focus_metrics
        return panels

    def block_fit(self, state):
        size, windows = tiles(self.side, self.electrical, self.centers)
        panels = self.make_source_panels(windows)
        cfg = self.config
        beta = cfg["beta_material"]
        projected = self.method.endswith(("exact", "ret"))
        shared = self.method.endswith("shared") or bool(cfg.get("shared_port_residual", False))
        dx = size / self.side
        block_green = GreenFFT(size, dx, self.k, self.radius, self.counts)
        depth = 0. if self.method.endswith("zero") else cfg["local_loss_depth"]
        alpha = [depth / dx, .25 * depth / dx, 0.]
        kernels = [block_green.with_attenuation(a) for a in alpha]
        self.diagnostics.update(tiles=len(windows), tile_side=size, tile_width_lambda=dx * self.electrical,
                                local_alpha_unit_roi=alpha, shared_port_residual=shared)
        for iteration in range(cfg["max_sweeps"]):
            self.check()
            self.stage = f"block_sweep_{iteration + 1}"
            stage = min(iteration, 2)
            wall = self.now()
            try:
                dressed, receipt = state.engine.effective_receivers(self.s, deadline=self.deadline)
            except UnqualifiedSolve as error:
                self.history.append(dict(kind="background_ports", stage=self.stage,
                                         started_wall_s=wall, wall_s=self.now(),
                                         solve=error.result.receipt()))
                return "background_ports_" + error.result.stop_reason
            self.history.append(dict(kind="background_ports", stage=self.stage, started_wall_s=wall,
                                     wall_s=self.now(), solve=receipt.receipt()))
            residual = self.y - state.predicted
            m = state.material
            delta = np.zeros_like(m)
            for tile, panel in zip(windows, panels, strict=True):
                self.check()
                ids = tile.indices
                s, physical_e, mbase = np.ascontiguousarray(dressed[:, ids]), state.field[ids], m[ids]
                e = physical_e
                data, normalize = residual, self.y
                if panel is not None:
                    data, normalize, e = data @ panel, normalize @ panel, e @ panel
                if projected and not state.engine.zero:
                    if self.method.endswith("exact"):
                        k = ExactWindow(state.engine, ids, kernels[stage], block_green, self.deadline)
                    else:
                        k = ReturnSketch(state.engine, ids, kernels[stage], block_green,
                                         cfg["return_rank"], self.deadline)
                else:
                    k = kernels[stage]
                j, v = receiver_basis(s, data, self.counts, cfg["receiver_relative_cut"])
                space = CurrentSpace(size, cfg["local_fourier_band"][stage], v, self.counts)
                inner = CIEStep(k, s, data, e, mbase, j, mbase, space, stabilized_weights(normalize),
                                self.counts)
                for _ in range(cfg["local_steps"]):
                    self.check()
                    inner.step(beta[0], beta[stage], self.upper)
                    self.updates += 1
                update = tile.weight * (inner.m - mbase)
                delta[ids] += update
                if shared:
                    # Charge the material update to the same frozen physical port
                    # residual before handing it to the next window in this sweep.
                    residual -= s @ ((cfg["overlap_relaxation"] * update)[:, None] * physical_e)
                    self.counts["local_shared_tangent_RHS"] += physical_e.shape[1]
                self.counts["local_tiles_processed"] += 1
            trial = np.clip(m + cfg["overlap_relaxation"] * delta, 0., self.upper)
            next_state = self.audit(trial, self.stage, state.current)
            if next_state is None:
                return "swept_material_unqualified"
            tangent = dressed @ ((trial - m)[:, None] * state.field)
            self.counts["local_fused_tangent_RHS"] += state.field.shape[1]
            actual = next_state.predicted - state.predicted
            raw_residual = self.y - state.predicted
            tangent_norm = sqnorm(tangent)**.5
            self.history[-1].update(
                tangent_cosine=float(np.vdot(tangent, raw_residual).real /
                                     max(tangent_norm * sqnorm(raw_residual)**.5, 1e-300)),
                finite_step_minus_tangent=float(sqnorm(actual - tangent)**.5 /
                                                max(sqnorm(actual)**.5, 1e-300)),
                finite_step_norm=float(sqnorm(actual)**.5),
            )
            state = next_state
        return "sweep_limit"

    def run(self):
        initial = self.audit(np.zeros(self.side**2), "zero")
        stop = "step_limit"
        try:
            if self.method.startswith(("b1", "b2")):
                stop = self.block_fit(initial)
            else:
                self.global_fit(initial)
        except Deadline:
            stop = "deadline"
        except UnqualifiedSolve as error:
            stop = "window_" + error.result.stop_reason
            self.history.append(dict(kind="window_return", stage=self.stage, wall_s=self.now(),
                                     solve=error.result.receipt()))
        m, selected, prediction = self.best
        wall, cpu = self.now(), process_time() - self.cpu
        counts = {k: int(v) for k, v in self.counts.items()}
        ffts = sum(n for label, n in counts.items()
                   if label.endswith("_2D_transforms") or label == "Green_kernel_FFT_setup")
        receipt = dict(observation=self.meta, method=self.method, host=platform.node(),
                       cap_wall_s=self.seconds, wall_s=wall, cpu_s=cpu, stop=stop, updates=self.updates,
                       physical_train_res=selected["train_res"], phi=selected["phi"],
                       selected_candidate=selected["candidate"], selected_update=selected["update"],
                       eligible_candidates=len(self.candidates), physical_fft_2d=ffts,
                       counts=counts, history=self.history, geometry=self.diagnostics)
        return receipt, dict(material=m, prediction=prediction,
                             candidates=np.asarray([p[0] for p in self.candidates]))


class ExactWindow:
    """Pilot replay of the exact distorted return, with optional free-leg loss."""

    def __init__(self, engine, ids, lossy, free, deadline):
        self.engine, self.ids, self.lossy, self.free, self.deadline = engine, ids, lossy, free, deadline

    def apply(self, z, adjoint=False):
        n, count = self.engine.green.n, z.shape[1]
        full = np.zeros((n, count), dtype=complex, order="F")
        full[self.ids] = z
        if adjoint:
            rhs = self.engine.green.adjoint(full)
            response = self.engine.solve(rhs, adjoint=True, deadline=self.deadline)
            value = response.solution[self.ids]
        else:
            response = self.engine.solve(full, deadline=self.deadline)
            value = None
        if not response.qualified:
            raise UnqualifiedSolve(response)
        if value is None:
            value = self.engine.green.apply(response.solution)[self.ids]
        return value + self.lossy.apply(z, adjoint=adjoint) - self.free.apply(z, adjoint=adjoint)

    def adjoint(self, z):
        return self.apply(z, adjoint=True)


class ReturnSketch:
    """Low-rank distorted return built on a fixed local plane-wave subspace."""

    def __init__(self, engine, ids, lossy, free, rank, deadline):
        self.lossy = lossy
        side = lossy.shape[0]
        axis = np.arange(side) + .5
        theta = np.arange(rank) * (2 * np.pi / rank)
        field = np.exp(1j * lossy.k0 * ((axis[None, :, None] - side/2) * lossy.hx * np.cos(theta)
                                       + (axis[:, None, None] - side/2) * lossy.hy * np.sin(theta)))
        self.q = linalg.qr(field.reshape(side**2, rank), mode="economic", check_finite=False)[0]
        exact = ExactWindow(engine, ids, free, free, deadline)
        self.u = exact.apply(self.q) - free.apply(self.q)

    def apply(self, z):
        return self.lossy.apply(z) + self.u @ (self.q.conj().T @ z)

    def adjoint(self, z):
        return self.lossy.adjoint(z) + self.q @ (self.u.conj().T @ z)


def solve_to(path, method, config, seconds, destination):
    with threadpool_limits(limits=1):
        case = CampaignCase(path, method, config, seconds)
        receipt, arrays = case.run()
    write_npz(destination.with_suffix(".npz"), **arrays)
    write_json(destination.with_suffix(".json"), receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    r = solve_to(args.observation, args.method, json.loads(args.config.read_text()),
                 args.seconds, args.output)
    print(json.dumps({k: r[k] for k in ("method", "phi", "physical_train_res", "wall_s", "cpu_s",
                                        "updates", "stop", "eligible_candidates")}), flush=True)


if __name__ == "__main__":
    main()
