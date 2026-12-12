"""Fit and seal official Fresnel PP inversions. Never load the score vault here."""
from pathlib import Path
from time import perf_counter as clock, process_time, time as epoch
from dataclasses import dataclass
import argparse
import json
import os
import platform
import sys

for variable in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from scipy.fft import ifftn
from scipy.linalg import lu_factor, lu_solve
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".artifacts" / HERE.parent.name / "fresnel"
OLD = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207"
sys.path.insert(0, str(ROOT / "research/port_maxwell_gpu_fresnel_20261207/refine"))
from fresnel_dbim import (Calibration, FresnelPorts, _cg, load_online, save_predictions,
                          FIT_MHZ, wave_number)
from kernel3 import Kernel3

TARGETS = ("target-01", "target-03")
ARMS = ("DBIM", "B")
N, WIDTH, CAP, WIDTH_ACTIVE = 24, .160, 512, 768
BUDGET = 210.
XYZ = np.indices((N,)*3).reshape(3, -1).T
DIDX = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])


def json_out(path, info):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temp.replace(path)


def fields_on(fields, pos):
    return np.ascontiguousarray(fields.reshape(len(fields), 3, -1).transpose(0, 2, 1)[:, pos, :]).reshape(
        len(fields), 3*len(pos))


def smooth(x):
    y = 5e-5 * x
    for i in range(3):
        lo = [slice(None)] * 3
        hi = lo.copy()
        lo[i], hi[i] = slice(None, -1), slice(1, None)
        delta = np.diff(x, axis=i)
        y[tuple(lo)] -= 1e-3 * delta
        y[tuple(hi)] += 1e-3 * delta
    return y / x.size


def pnp(x):
    y = x.copy()
    for i in range(3):
        lo = [slice(None)] * 3
        hi = lo.copy()
        lo[i], hi[i] = slice(None, -1), slice(1, None)
        d = np.diff(x, axis=i)
        flux = (.35/6) * d * np.exp(-.5 * (d/.35)**2)
        y[tuple(lo)] += flux
        y[tuple(hi)] -= flux
    return y


def top(x, count):
    valid = np.flatnonzero(x.ravel() > 0)
    return valid[np.argsort(-x.ravel()[valid], kind="stable")[:count]]


def sparse(x):
    ids = top(x, CAP)
    result = np.zeros_like(x)
    result.ravel()[ids] = x.ravel()[ids]
    return result


@dataclass
class Current:
    factor: object
    rx: np.ndarray
    value: np.ndarray
    residual: float


class Frequency:
    """Original dyadic VIE restricted exactly to the support of a given proposal."""
    def __init__(self, geometry, cal, keys):
        self.f = int(keys[0, 0])
        self.instrument = cal.by_frequency[self.f]
        self.ports = FresnelPorts(geometry, keys, np, np.complex128)
        kernel = Kernel3(N, side=WIDTH, k=wave_number(self.f))
        self.table = np.ascontiguousarray(ifftn(kernel.hat, axes=(0, 1, 2))[..., DIDX])
        self.n_lu = self.n_rx = self.n_tx = self.n_green = 0

    def green(self, rows, cols):
        self.n_green += 1
        d = (XYZ[rows, None] - XYZ[None, cols]) % len(self.table)
        entries = self.table[tuple(np.moveaxis(d, -1, 0))]
        return entries.transpose(0, 2, 1, 3).reshape(len(rows)*3, len(cols)*3)

    @staticmethod
    def solve(lu, green, chi, field):
        rhs = chi * field.T
        j = lu_solve(lu, rhs, check_finite=False)
        residual = np.linalg.norm(rhs - j + chi*(green @ j), axis=0) / np.maximum(
            np.linalg.norm(rhs, axis=0), 1e-30)
        err = float(residual.max())
        if not np.isfinite(err) or err > 1e-5:
            raise ArithmeticError(f"full original VIE relative residual {err}")
        return j, err

    def audit(self, x):
        p = self.ports
        ids = np.flatnonzero(x)
        if not len(ids):
            return Current(None, None, np.zeros(len(p.keys), dtype=np.complex128), 0.)
        chi = np.repeat(x.ravel()[ids], 3)[:, None]
        g = self.green(ids, ids)
        mat = np.asfortranarray(-chi*g)
        mat[np.diag_indices(len(mat))] += 1
        lu = lu_factor(mat, overwrite_a=True, check_finite=False)
        self.n_lu += 1
        j, err = self.solve(lu, g, chi, fields_on(p.rx_incident, ids))
        self.n_rx += j.shape[1]
        wave = p.rx_scale * (j.T @ fields_on(p.tx_incident, ids).T)[p.receive_rows, p.source_rows]
        return Current(lu, j, wave, err)

    def fields(self, x, work, state):
        p = self.ports
        ids = np.flatnonzero(x)
        tx, rx = fields_on(p.tx_incident, work), fields_on(p.rx_incident, work)
        err = 0.
        if len(ids):
            chi = np.repeat(x.ravel()[ids], 3)[:, None]
            g = self.green(work, ids)
            row = np.searchsorted(work, ids)
            assert np.array_equal(work[row], ids)
            index = (3*row[:, None] + np.arange(3)).ravel()
            j, err = self.solve(state.factor, g[index], chi, tx[:, index])
            self.n_tx += j.shape[1]
            tx += (g @ j).T
            rx += (g @ state.rx).T
        def packed(v):
            return np.ascontiguousarray(v.reshape(len(v), len(work), 3).transpose(0, 2, 1))
        return packed(tx), packed(rx), max(err, state.residual)

    def pull(self, direction, norm):
        i = self.instrument
        gain = i.gain_pp * i.fit_weight / norm
        return gain * direction.conj() if i.conjugate_model else gain.conjugate() * direction

    def counts(self):
        return dict(f=self.f, LU=self.n_lu, rx=self.n_rx, tx=self.n_tx, green_blocks=self.n_green)


class Late(Exception):
    pass


def fit(base, online, target, arm):
    start, cpu, utc = clock(), process_time(), epoch()
    def elapsed():
        return clock() - start
    def check(stage):
        if elapsed() >= BUDGET:
            raise Late(stage)
    path = base / target / arm
    path.mkdir(parents=True, exist_ok=True)
    cal = Calibration.load(online / "calibration.json")
    geometry = cal.geometry(N, WIDTH)
    keys, y, _ = load_online(online, target, cal)
    assert np.all(np.isfinite(y)) and np.all(keys[:, 4] == 0)
    parts = {f: np.flatnonzero(keys[:, 0] == f) for f in FIT_MHZ}
    engines = {f: Frequency(geometry, cal, keys[ix]) for f, ix in parts.items()}
    weights = np.array([cal.by_frequency[int(f)].fit_weight for f in keys[:, 0]])
    norm = np.linalg.norm(y * weights)
    timing = {"build_s": elapsed(), "inference_s": 0., "direction_s": 0., "audit_s": 0.}
    history, accepted = [], []
    calls = dict(jh=0, jv=0, air_jh=0, denoise=0)

    def objective(x, states):
        wave = np.empty_like(y, dtype=np.complex128)
        for f, ix in parts.items():
            wave[ix] = engines[f].instrument.map_wave(states[f].value, keys[ix, 4])
        r = (wave-y)*weights/norm
        return .5*float(np.vdot(r, r).real+np.vdot(x, smooth(x))), wave, r

    def record(x, states, wave, value):
        event = dict(step=len(accepted), elapsed_s=elapsed(), cpu_s=process_time()-cpu,
                     max_residual=max(s.residual for s in states.values()),
                     objective=value, support=int(np.count_nonzero(x)),
                     fit_rel=float(np.linalg.norm(wave-y)/np.linalg.norm(y)))
        if event["elapsed_s"] > BUDGET:
            raise Late("after_complete_audit")
        accepted.append(event)
        np.savez(path / f"step{event['step']:02d}.npz", x=x, fit=wave)
        print(json.dumps(dict(target=target, arm=arm, **event)), flush=True)

    def workset(x, residual):
        score = -smooth(x)
        for f, eng in engines.items():
            check(f"working_set_{f}")
            p = eng.ports
            score -= p.jh(p.tx_incident, p.rx_incident, eng.pull(residual[parts[f]], norm)).real
            calls["air_jh"] += 1
        score[x > 0] = 0
        support = np.flatnonzero(x)
        return np.union1d(support, top(score, WIDTH_ACTIVE-len(support)))

    def direction(x, states, residual, damping, event):
        w = workset(x, residual)
        event["working_size"] = int(len(w))
        if not len(w):
            return None, damping
        fields = {}
        grad = smooth(x).ravel()[w]
        for f, eng in engines.items():
            check(f"tangent_{f}")
            tx, rx, e = eng.fields(x, w, states[f])
            fields[f] = tx, rx
            event["max_tangent_residual"] = max(event.get("max_tangent_residual", 0.), e)
            grad += eng.ports.jh(tx, rx, eng.pull(residual[parts[f]], norm)).real
            calls["jh"] += 1
        xv = x.ravel()[w]
        free = ((xv > 0) | (grad < 0)) & ((xv < 7) | (grad > 0))
        rhs = -grad * free
        rr = np.vdot(rhs, rhs)
        if rr <= np.finfo(float).tiny:
            return None, damping

        def normal(z):
            check("normal_product")
            full = np.zeros_like(x)
            full.ravel()[w] = z
            out = smooth(full).ravel()[w]
            for f, eng in engines.items():
                tx, rx = fields[f]
                row = eng.ports.jv(tx, rx, z)
                i = eng.instrument
                signal = (row.conj() if i.conjugate_model else row)*i.gain_pp*i.fit_weight/norm
                out += eng.ports.jh(tx, rx, eng.pull(signal, norm)).real
                calls["jh"] += 1
                calls["jv"] += 1
            return out * free
        if damping is None:
            damping = .05 * max(float(np.vdot(rhs, normal(rhs))/rr), np.finfo(float).eps)

        def update(mu):
            step, its, error = _cg(np, lambda z: normal(z) + mu*z, rhs, 10, .1)
            candidate = x.copy()
            candidate.ravel()[w] += step
            return np.clip(candidate, 0, 7), its, float(error)
        return update, float(damping)

    x = np.zeros((N,)*3, dtype=np.float64)
    states = {f: e.audit(x) for f, e in engines.items()}
    value, wave, residual = objective(x, states)
    record(x, states, wave, value)
    damping, stop = None, "step_limit"
    try:
        for step in range(18):
            event = dict(step=step+1, trials=[])
            history.append(event)
            tick = clock()
            try:
                update, damping = direction(x, states, residual, damping, event)
            finally:
                timing["direction_s"] += clock()-tick
            if update is None:
                stop = "projected_stationary"
                break
            for attempt in range(3):
                check("pre_trial")
                log = dict(attempt=attempt, damping=damping, accepted=False, completed_mhz=[])
                event["trials"].append(log)
                tick = clock()
                try:
                    candidate, log["cg_steps"], log["cg_rel"] = update(damping)
                finally:
                    timing["direction_s"] += clock()-tick
                if arm == "B":
                    tick = clock()
                    candidate = pnp(candidate)
                    calls["denoise"] += 1
                    timing["inference_s"] += clock()-tick
                trial = sparse(candidate)
                log["new_sites"] = int(((trial > 0) & (x == 0)).sum())
                trial_states = {}
                tick = clock()
                try:
                    for f, eng in engines.items():
                        check(f"audit_{f}")
                        trial_states[f] = eng.audit(trial)
                        log["completed_mhz"].append(f)
                    new, trial_wave, new_residual = objective(trial, trial_states)
                    log.update(objective=new, max_residual=max(z.residual for z in trial_states.values()))
                except ArithmeticError as error:
                    log["numerical_reject"] = str(error)
                    new = np.inf
                finally:
                    log.update(audit_s=clock()-tick, elapsed_s=elapsed())
                    timing["audit_s"] += log["audit_s"]
                check("audit_completed")
                if new < value:
                    record(trial, trial_states, trial_wave, new)
                    log["accepted"] = True
                    x, states, value, wave, residual = trial, trial_states, new, trial_wave, new_residual
                    damping *= .5
                    break
                damping *= 4.
            else:
                stop = "no_audited_lm_decrease"
                break
    except Late as error:
        stop = f"deadline_{error}"
    except ArithmeticError as error:
        stop = f"numerical_stop_{error}"
    end = elapsed()
    receipt = dict(target=target, arm=arm, budget_s=BUDGET, fit_s=end, overrun_s=max(end-BUDGET, 0),
                   cpu_s=process_time()-cpu, start_epoch=utc, stop=stop, cal=cal.id,
                   hardware=platform.platform(), processor=platform.machine(), numpy=np.__version__,
                   scipy=scipy.__version__, calls=calls, counts=[e.counts() for e in engines.values()],
                   timing=timing, accepted=accepted, history=history, nfit=len(keys))
    np.savez(path / "fit.npz", x=x, keys=keys, waveform=wave)
    json_out(path / "fit.json", receipt)
    print("fit ended", target, arm, end, stop, flush=True)


def predict(online, target, path, step):
    """Fresh exact-state readout on the prescribed key set, including PP leakage."""
    start, cpu = clock(), process_time()
    cal = Calibration.load(online / "calibration.json")
    geom = cal.geometry(N, WIDTH)
    with np.load(online / f"{target}_predict_keys.npz") as packet:
        assert set(packet.files) == {"keys"}
        keys = packet["keys"]
    with np.load(path / f"step{step:02d}.npz") as fitted:
        x = fitted["x"]
    wave = np.empty(len(keys), dtype=complex)
    history = []
    for f in np.unique(keys[:, 0]):
        tick = clock()
        ix = np.flatnonzero(keys[:, 0] == f)
        block = keys[ix]
        paired = block.copy()
        paired[:, 4] = 0
        unique, inv = np.unique(np.concatenate((block, paired)), axis=0, return_inverse=True)
        a, b = np.split(inv.ravel(), 2)
        eng = Frequency(geom, cal, unique)
        state = eng.audit(x)
        wave[ix] = eng.instrument.map_wave(state.value[a], block[:, 4], state.value[b])
        history.append(dict(**eng.counts(), wall_s=clock()-tick, max_residual=state.residual))
    save_predictions(path / f"held{step:02d}.npz", keys, wave)
    return dict(step=step, seconds=clock()-start, cpu_s=process_time()-cpu, n=len(keys), history=history)


def job(params):
    base, online, target, arm, phase = params
    path = base / target / arm
    if phase == "fit":
        if not (path / "fit.json").exists():
            fit(base, online, target, arm)
        return
    if (path / "sealed.json").exists():
        return
    final = {a: len(json.loads((base/target/a/"fit.json").read_text())["accepted"])-1 for a in ARMS}
    steps = [final[arm]]
    if min(final.values()) < steps[0]:
        steps.append(min(final.values()))
    held = [predict(online, target, path, h) for h in steps]
    json_out(path / "sealed.json", dict(target=target, arm=arm, primary=steps[0],
                                        common=min(final.values()), predictions=held))
    print("sealed", target, arm, steps, flush=True)


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--online", type=Path, default=OLD/"online_verified/iop_processed")
    args = ap.parse_args()
    base = args.work
    base.mkdir(parents=True, exist_ok=True)
    if (base/"all_sealed.json").exists():
        print("Already sealed. Use a new --work directory to repeat.")
        return
    start = epoch()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for phase in ("fit", "predict"):
            for idx, target in enumerate(TARGETS):
                jobs = [(base, args.online, target, arm, phase) for arm in (ARMS if idx==0 else ARMS[::-1])]
                list(pool.map(job, jobs))
    entries = [json.loads((base/t/a/"sealed.json").read_text()) for t in TARGETS for a in ARMS]
    json_out(base/"all_sealed.json", dict(start_epoch=start, end_epoch=epoch(), workers=2, entries=entries))


if __name__ == "__main__":
    main()
