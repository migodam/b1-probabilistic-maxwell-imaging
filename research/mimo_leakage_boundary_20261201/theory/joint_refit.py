"""Bounded shared-parameter nonlinear refits against two complete raw-wave blocks."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path[:0] = [str(STUDY), str(STUDY / "simulation")]
from diagnostic.design import (BANDS, GRADES, PORTS, WAVE_AMPLITUDE, annulus_fraction,
                               holdout_gamma, impedance, specimen, target_cells)
from loaded_vie import LoadedVIE, offdiag
from measurement import CHAINS, exposed_gamma, load_protocol, predict

ZREF = 50.0
SCALE_LC = 140.0     # L*omega0 and 1/(C*omega0), in ohms
MASK3 = np.eye(PORTS)[:, :3]


def norm(arrays):
    return np.sqrt(sum(np.vdot(a, a).real for a in arrays))


class FitGeometry:
    """Cache the exact native active-support Green block for a fixed geometry."""
    def __init__(self, wave, core, limits):
        self.wave = wave
        self.count = wave.size
        self.ids = np.flatnonzero((core != 0) | (limits > 0))
        self.ext_ids = np.flatnonzero(limits > 0)
        self.ext = np.searchsorted(self.ids, self.ext_ids)
        self.core = core[self.ids]
        self.cap = limits[self.ext_ids]
        self.g = wave.green(self.ids)
        self.b = wave.b[self.ids]
        self.f = wave.band / BANDS[0]
        self.law = np.stack([np.r_[np.full(PORTS, 50.), np.full(self.count - PORTS, 25.)],
                             np.full(self.count, -1j * SCALE_LC * self.f),
                             np.full(self.count, 1j * SCALE_LC / self.f)])
        self.gamma = holdout_gamma(wave.band)

    def unpack(self, y):
        chi = self.core.copy()
        chi[self.ext] += self.cap * y[:len(self.ext)]
        zload = np.sum(self.law * y[len(self.ext):].reshape(3, self.count), axis=0)
        return chi, zload

    def forward(self, y):
        x, loads = self.unpack(y)
        wave = self.wave
        if len(x):
            a = -x[:, None] * self.g
            a.ravel()[::1 + len(x)] += 1
            lu = lu_factor(a, overwrite_a=True, check_finite=False)
            j = lu_solve(lu, x[:, None] * self.b, check_finite=False)
            z = wave.z0 - 1j * (wave.disk.pulse * self.b.T) @ j
            fields = self.b + self.g @ j
        else:
            z = wave.z0.copy()
            fields = self.b
        z.ravel()[::1 + self.count] += loads
        current_transfer = np.eye(self.count, PORTS, dtype=complex)
        if self.count > PORTS:
            current_transfer[PORTS:] = -np.linalg.solve(z[PORTS:, PORTS:], z[PORTS:, :PORTS])
        effective_z = z[:PORTS] @ current_transfer
        inverse = np.linalg.solve(effective_z + ZREF * np.eye(PORTS), np.eye(PORTS))
        scattering = np.eye(PORTS) - 2 * ZREF * inverse
        loaded_incident = np.linalg.solve(np.eye(PORTS) - self.gamma @ scattering, MASK3)
        w = WAVE_AMPLITUDE
        readings = (w * scattering, w * MASK3.T @ scattering @ loaded_incident)
        return dict(z=effective_z, s=scattering, fields=fields[self.ext] @ current_transfer,
                    currents=current_transfer, matched_inverse=inverse,
                    loaded_inverse=inverse @ loaded_incident, raw=readings)

    def jacobian_dual(self, state, grad_z):
        def diagonal_congruence(rows):
            return np.sum((rows @ grad_z) * rows, axis=1)
        shell = (-1j * self.wave.disk.pulse * self.cap
                 * diagonal_congruence(state["fields"])).real
        circuit = (self.law * diagonal_congruence(state["currents"])).real
        return np.r_[shell, circuit.ravel()]

    def native(self, y):
        """Reconstruct physical cells and replay every original boundary condition."""
        x_active, loads = self.unpack(y)
        material = np.zeros(self.wave.side ** 2)
        material[self.ids] = x_active
        series = np.r_[loads[:PORTS], np.zeros(self.count - PORTS, complex)]
        natural = np.diag((loads[PORTS:] - ZREF) / (loads[PORTS:] + ZREF))
        state = self.wave.setup(material, series)
        direct = exposed_gamma(np.zeros((PORTS, PORTS)), self.count, natural)
        coupled = exposed_gamma(self.gamma, self.count, natural)
        b, matched_report = self.wave.acquire(state, direct, WAVE_AMPLITUDE * np.eye(self.count, PORTS))
        held, coupled_report = self.wave.acquire(
            state, coupled, WAVE_AMPLITUDE * np.eye(self.count, 3), independent=True)
        extra = []
        for action in load_protocol()[0]:
            gamma = exposed_gamma(action.gamma, self.count, natural)
            drive = WAVE_AMPLITUDE * np.eye(self.count)[:, CHAINS]
            extra.append(self.wave.acquire(state, gamma, drive, audit=False)[list(CHAINS)])
        return dict(cells=material, series=series, hidden_z=loads[PORTS:],
                    matched=b[:PORTS], held=held[:3], extra=np.asarray(extra),
                    native_block_error=coupled_report["independent_block_wave_max_abs"],
                    power_error=max(matched_report["power_balance_max_W"],
                                    coupled_report["power_balance_max_W"]),
                    min_ohm=matched_report["min_impedance_real_eig_ohm"])


class JointFit:
    def __init__(self, side, grade):
        self.grade = grade
        obj = specimen(0)
        nh = grade.count
        self.waves = [LoadedVIE(side, f, PORTS, obj.positions[:nh]) for f in BANDS]
        self.core = target_cells(self.waves[0].disk, obj)
        self.cap = (grade.contrast * annulus_fraction(side, grade.thickness)
                    if grade.kind == "shell" else np.zeros(side**2))
        self.geom = [[FitGeometry(w, v, self.cap) for w in self.waves]
                     for v in (self.core, np.zeros_like(self.core))]
        n = np.count_nonzero(self.cap)
        start = np.r_[np.full(n, .5), obj.local_r / 50., obj.hidden_r[:nh] / 25.,
                      obj.local_l / SCALE_LC, obj.hidden_l[:nh] / SCALE_LC,
                      obj.local_c / SCALE_LC, obj.hidden_c[:nh] / SCALE_LC]
        self.n = len(start)
        self.start = np.concatenate([start, start])
        self.cache = {}
        self.best = {}
        self.history = []
        self.calls = 0
        self.baseline = self._clean(side, obj)

    def _clean(self, side, obj):
        """Signal scale from the two public interiors at the same clean local feeds."""
        z_diff, raw = [], []
        for band in BANDS:
            w = LoadedVIE(side, band)
            v = impedance(band, obj.local_r, obj.local_l, obj.local_c)
            za, zb = (w.setup(x, v).z for x in (self.core, np.zeros(side**2)))
            z_diff.append(offdiag(za - zb))
            ss = [np.eye(PORTS) - 2 * ZREF * np.linalg.inv(z + ZREF * np.eye(PORTS))
                  for z in (za, zb)]
            raw.append(WAVE_AMPLITUDE * (ss[0] - ss[1]))
            raw.append(WAVE_AMPLITUDE * (predict(ss[0], holdout_gamma(band), (0, 1, 2))
                                         - predict(ss[1], holdout_gamma(band), (0, 1, 2))))
        return {"raw": norm(raw), "reaction": norm(z_diff)}

    def evaluate(self, y):
        if self.cache and np.array_equal(self.cache["y"], y):
            return self.cache
        both = [[g.forward(block) for g in geometries] for geometries, block in
                zip(self.geom, np.split(y, 2))]
        diffs = [[a["raw"][i] - b["raw"][i] for i in range(2)] for a, b in zip(*both)]
        zdiffs = [offdiag(a["z"] - b["z"]) for a, b in zip(*both)]
        scores = {"raw": norm([v for f in diffs for v in f]),
                  "reaction": norm(zdiffs)}
        self.calls += 1
        self.cache = dict(both=both, diffs=diffs, zdiffs=zdiffs, scores=scores, y=y.copy())
        for name, value in scores.items():
            if name not in self.best or value < self.best[name][0]:
                self.best[name] = (value, y.copy())
        return self.cache

    def cost(self, y, mode):
        record = self.evaluate(y)
        val = record["scores"][mode] ** 2 / self.baseline[mode] ** 2
        gradients = []
        for sign, states, geometry in zip((1, -1), record["both"], self.geom):
            grads = []
            for st, g, diff, zd in zip(states, geometry, record["diffs"], record["zdiffs"]):
                if mode == "raw":
                    m, a = st["matched_inverse"], st["loaded_inverse"]
                    dual = 2 * ZREF * WAVE_AMPLITUDE * (
                        m @ diff[0].conj() @ m.T + a @ diff[1].conj() @ a.T)
                else:
                    dual = zd.conj()
                grads.append(g.jacobian_dual(st, dual))
            gradients.append(sign * 2 * np.sum(grads, axis=0) / self.baseline[mode] ** 2)
        return val, np.concatenate(gradients)

    def optimize(self, initial, mode, maxiter):
        start, cpu, previous = perf_counter(), process_time(), self.calls
        v0, _ = self.cost(initial, mode)
        opt = minimize(self.cost, initial, args=(mode,), jac=True, method="L-BFGS-B",
                       bounds=[(0., 1.)] * len(initial),
                       options=dict(maxiter=maxiter, maxfun=maxiter * 3 + 10,
                                    maxcor=16, ftol=1e-13, gtol=2e-9, maxls=25))
        self.history.append(dict(mode=mode, requested_iterations=maxiter, iterations=int(opt.nit),
                                 nfev=int(opt.nfev), new_pair_evaluations=self.calls - previous,
                                 start_relative=float(np.sqrt(v0)), end_relative=float(np.sqrt(opt.fun)),
                                 stop=str(opt.message), success=bool(opt.success),
                                 wall_s=perf_counter()-start, process_cpu_s=process_time()-cpu))

    def gradient_check(self):
        rng = np.random.default_rng(98271)
        y = self.start.copy()
        y = .8 * y + .1 + rng.uniform(-.02, .02, len(y))
        v = rng.normal(size=len(y))
        v /= np.linalg.norm(v)
        out = {}
        for mode in ("raw", "reaction"):
            _, grad = self.cost(y, mode)
            h = 1e-5
            fd = (self.cost(y + h * v, mode)[0] - self.cost(y - h * v, mode)[0]) / (2 * h)
            expected = grad @ v
            out[mode] = dict(finite_difference=float(fd), analytic=float(expected),
                             absolute_error=float(abs(fd - expected)))
            if abs(fd - expected) > 5e-6 * (1 + abs(fd)):
                raise ArithmeticError((self.grade.name, mode, fd, expected))
        self.best = {}
        return out

    def replay(self, y, label):
        d = self.evaluate(y)
        receipt, arrays = [], {}
        raw, z = [], []
        total_extra, max_extra = [], 0.
        full = [[], []]
        for idx, (gs, states, block) in enumerate(zip(self.geom, d["both"], np.split(y, 2))):
            for f, (g, st) in enumerate(zip(gs, states)):
                native = g.native(block)
                full[idx].append(native)
                err = max(np.max(abs(v - target)) for v, target in zip(
                    (native["matched"], native["held"]), st["raw"]))
                receipt.append((float(err), native["native_block_error"], native["power_error"],
                                native["min_ohm"]))
                prefix = f"{label}_side{idx}_f{BANDS[f]}"
                for key in ("cells", "series", "hidden_z", "matched", "held", "extra"):
                    arrays[f"{prefix}_{key}"] = native[key]
                arrays[f"{prefix}_Z"] = st["z"]
        for a, b in zip(*full):
            raw += [a["matched"] - b["matched"], a["held"] - b["held"]]
            extra = a["extra"] - b["extra"]
            total_extra.append(extra)
            max_extra = max(max_extra, max(np.linalg.norm(v) for v in extra))
        all_r = np.array(receipt)
        return dict(raw_norm_sqrt_W=float(norm(raw)), reaction_norm_ohm=float(d["scores"]["reaction"]),
                    relative_raw=float(norm(raw) / self.baseline["raw"]),
                    relative_reaction=float(d["scores"]["reaction"] / self.baseline["reaction"]),
                    extra_52_states_both_bands_norm_sqrt_W=float(norm(total_extra)),
                    max_extra_single_state_fro_sqrt_W=float(max_extra),
                    exposed_vs_native_max_component_sqrt_W=float(np.max(all_r[:, 0])),
                    max_full_block_audit_sqrt_W=float(np.max(all_r[:, 1])),
                    max_power_balance_W=float(np.max(all_r[:, 2])),
                    min_full_hermitian_Z_ohm=float(np.min(all_r[:, 3])),
                    coordinates_at_bounds=int(np.sum((y < 1e-7) | (y > 1-1e-7)))), arrays


def run(grade, steps, outdir, side, seedfile=None):
    start, cpu = perf_counter(), process_time()
    fit = JointFit(side, grade)
    checks = fit.gradient_check()
    before = fit.evaluate(fit.start)["scores"].copy()
    reused = []
    if grade.kind == "shell":
        shell_index = np.flatnonzero(fit.cap)
        empty_shell = fit.start.reshape(2, -1).copy()
        empty_shell[:, :len(shell_index)] = 0
        fit.evaluate(empty_shell.ravel())
        for other in GRADES:
            path = outdir / f"{other.name}.npz"
            if other.name == grade.name or not path.exists():
                continue
            if other.kind == "hidden" and other.count:
                continue
            with np.load(path) as archive:
                old_cap = archive["cap"]
                if len(old_cap) != len(fit.cap) or np.any(old_cap > fit.cap + 1e-13):
                    continue
                old_ids = np.flatnonzero(old_cap)
                for mode in ("raw", "reaction"):
                    old = archive[f"best_{mode}"].reshape(2, -1)
                    start2 = empty_shell.copy()
                    shell = np.zeros((2, len(fit.cap)))
                    shell[:, old_ids] = old[:, :len(old_ids)] * old_cap[old_ids]
                    start2[:, :len(shell_index)] = shell[:, shell_index] / fit.cap[shell_index]
                    start2[:, len(shell_index):] = old[:, len(old_ids):]
                    fit.evaluate(start2.ravel())
                reused.append(other.name)
    rng = np.random.default_rng(7000 + GRADES.index(grade))
    restart = np.clip(fit.start + rng.uniform(-.13, .13, len(fit.start)), .04, .96)
    if seedfile is not None:
        with np.load(seedfile) as seeds:
            for label in ("raw", "reaction"):
                fit.evaluate(seeds[f"best_{label}"])
    fit.optimize(fit.best["reaction"][1], "reaction", steps)
    fit.optimize(fit.best["raw"][1], "raw", steps)
    fit.optimize(restart, "reaction", steps)
    fit.optimize(fit.best["raw"][1], "raw", steps)
    best = {k:v[1].copy() for k,v in fit.best.items()}
    res, arrays = {}, {"initial":fit.start, "cap":fit.cap, "public_core":fit.core,
                       "positions":fit.waves[0].positions}
    for mode in ("raw", "reaction"):
        r, add = fit.replay(best[mode], mode)
        arrays[f"best_{mode}"] = best[mode]
        arrays.update(add)
        res[mode] = r
    output = dict(name=grade.name, side=side, public_specimen_id=0, bands_MHz=BANDS,
                  n_shell_each=int(np.count_nonzero(fit.cap)), n_RLC_each=fit.waves[0].size,
                  free_real_coords_each=fit.n, nodes=fit.waves[0].positions.tolist(),
                  core_peak=float(fit.core.max()), core_integral_m2=float(np.sum(fit.core) * (2 / side)**2),
                  before=before, clean_signal=fit.baseline, differentiation_check=checks,
                  passes=fit.history, best=res, nested_feasible_witnesses=reused,
                  total_joint_state_evaluations=fit.calls,
                  total_wall_s=perf_counter()-start, total_cpu_s=process_time()-cpu)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f"{grade.name}.npz", **arrays)
    (outdir / f"{grade.name}.json").write_text(json.dumps(output, indent=2) + "\n")
    print(grade.name, fit.n, *(round(res[m]["relative_" + m], 7) for m in ("raw","reaction")),
          round(output["total_wall_s"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("grades", nargs="*", help="names from diagnostic.design.GRADES, default all")
    p.add_argument("--steps", type=int, default=70)
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--outdir", type=Path, default=HERE / "refits")
    p.add_argument("--warmdir", type=Path)
    args = p.parse_args()
    with threadpool_limits(1):
        for grade in GRADES:
            if not args.grades or grade.name in args.grades:
                src = args.warmdir / f"{grade.name}.npz" if args.warmdir else None
                run(grade, args.steps, args.outdir, args.side, src)
