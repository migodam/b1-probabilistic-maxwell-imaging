"""Equal wall-clock half-aperture inversions with original-port candidate audit."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu

from gate0_score import beams, data_file, write_json
from gate0_single import SOURCE, CoarseTM, load, online_fit
import baselines
from specimens import coarsen

OUT = Path(__file__).resolve().parent
ARMS = ("dbim_tv", "cie_soft", "two_stage_dbim", "ve_host_nulling")
IDS = ("strong_weak__half", "strong_weak_null__half")
TV_WEIGHT = .002
TV_EPS = .05
BLEND = .5


def differences(size):
    cells = np.arange(size * size).reshape(size, size)
    left = np.r_[cells[:, :-1].ravel(), cells[:-1, :].ravel()]
    right = np.r_[cells[:, 1:].ravel(), cells[1:, :].ravel()]
    count = len(left)
    return sparse.csr_matrix((np.r_[np.ones(count), -np.ones(count)],
                              (np.tile(np.arange(count), 2), np.r_[left, right])),
                             shape=(count, size * size))


class CommonData:
    def __init__(self, model, y, beam):
        self.model = model
        self.y = y
        self.beam = beam
        self.delta = differences(model.n)
        self.tv_scale = TV_WEIGHT / self.delta.shape[0]
        self.scale = np.sqrt(np.vdot(y, y).real)
        self.original_weight = np.sqrt(1. - BLEND) if beam is not None else 1.
        self.virtual_weight = (np.sqrt(BLEND * y.shape[1] / beam.shape[1])
                               if beam is not None else None)

    def transform(self, residual):
        original = self.original_weight * residual.reshape(self.y.size, -1) / self.scale
        if self.beam is not None:
            virtual = np.einsum("rst,sv->rvt", residual, self.beam).reshape(
                self.y.shape[0] * self.beam.shape[1], -1)
            original = np.concatenate((original, virtual * self.virtual_weight / self.scale))
        return np.concatenate((original.real, original.imag))

    def evaluate(self, material):
        pred, _, field = self.model.forward(material)
        residual = pred - self.y
        tv = self.tv_scale * np.sum(np.hypot(self.delta @ material, TV_EPS) - TV_EPS)
        native = self.transform(residual[..., None]).ravel()
        original = .5 * np.vdot(residual, residual).real / self.scale**2
        return native, original + tv, .5 * native @ native + tv, field, pred

    def direction(self, material, residual, field, free, damping):
        tangent = self.model.jacobian(material, field)[..., free]
        matrix = self.transform(tangent)
        d = self.delta[:, free].tocsc()
        v = self.delta @ material
        width = np.hypot(v, TV_EPS)
        tv_gradient = d.T @ (self.tv_scale * v / width)
        scale = damping * np.max(np.sum(matrix ** 2, axis=0))
        diag = sparse.eye(len(free), format="csc") * max(scale, 1e-10)
        ridge = splu((d.T @ sparse.diags(self.tv_scale / width) @ d + diag).tocsc())
        rhs = -matrix.T @ residual - tv_gradient
        base = ridge.solve(rhs)
        inverse_rows = ridge.solve(matrix.T)
        dual = matrix @ inverse_rows
        dual.flat[::len(dual) + 1] += 1.
        solution = cho_solve(cho_factor(dual, lower=True, check_finite=False),
                             matrix @ base, check_finite=False)
        return base - inverse_rows @ solution, -rhs


class Audits:
    def __init__(self, start_wall, cost):
        self.start_wall = start_wall
        self.cost = cost
        self.history = []
        self.materials = []
        self.predictions = []
        self.best = None

    def append(self, step, material, state):
        record = dict(step=step, wall_s=perf_counter() - self.start_wall,
                      original_objective=float(state[1]), native_objective=float(state[2]))
        record["within_budget"] = record["wall_s"] <= self.cost
        slot = len(self.history)
        self.history.append(record)
        self.materials.append(material.copy())
        self.predictions.append(state[-1].copy())
        if not record["within_budget"]:
            return
        if self.best is None or record["original_objective"] < self.history[self.best]["original_objective"]:
            self.best = slot


def run_dbim(job, material, free, audits):
    damping = .05
    state = job.evaluate(material)
    audits.append(0, material, state)
    index = 1
    fallback_count = 0
    stop = "wall_clock"
    while perf_counter() - audits.start_wall < audits.cost:
        step, gradient = job.direction(material, state[0], state[3], free, damping)
        projected = np.clip(material[free] - gradient, 0., 6.) - material[free]
        projected_norm = np.linalg.norm(projected, ord=np.inf)
        if projected_norm < 1e-6:
            stop = "projected_gradient_tolerance"
            break
        gradient_step = -gradient * min(1e4, .5 / np.max(np.abs(gradient)))
        accepted = False
        for direction_index, update_dir in enumerate((step, gradient_step)):
            for alpha in (1., .5, .25, .125, .0625, .03125, .015625, .0078125):
                if perf_counter() - audits.start_wall >= audits.cost:
                    break
                candidate = material.copy()
                candidate[free] = np.clip(material[free] + alpha * update_dir, 0., 6.)
                descent = gradient @ (candidate[free] - material[free])
                if descent >= -1e-14:
                    continue
                update = job.evaluate(candidate)
                audits.append(index, candidate, update)
                index += 1
                if update[2] <= state[2] + 1e-4 * descent:
                    accepted = True
                    material, state = candidate, update
                    fallback_count += direction_index
                    break
            if accepted:
                break
        if accepted:
            damping = max(.0003, .78 * damping)
        else:
            damping *= 2.
            if damping > 2.:
                stop = ("both_box_directions_stalled"
                        if perf_counter() - audits.start_wall < audits.cost else stop)
                break
    return stop, fallback_count


class ClockExpired(Exception):
    """End the native CIE continuation at its paid wall prefix."""


def run_cie(job, audits):
    base = baselines._History

    class AuditedHistory(base):
        def save(self, index, chi, objective):
            if perf_counter() - audits.start_wall >= audits.cost:
                raise ClockExpired
            super().save(index, chi, objective)
            checkpoint = index in {0, 1, 8, 24, 50, 75, 100, 125, 150, 175}
            if checkpoint or (index >= 200 and index % 25 == 0):
                audits.append(index, chi, job.evaluate(chi))

    baselines._History = AuditedHistory
    try:
        baselines.run_method(job.model, job.y, "cie_soft", steps=8000)
    except ClockExpired:
        return "wall_clock"
    finally:
        baselines._History = base
    return "finished_8000_native_cycles"


def process(obs_id, arm, out, budget):
    started_wall, started_cpu = perf_counter(), process_time()
    public = SOURCE / "public" / f"{obs_id}.npz"
    reading = load(public)
    model = CoarseTM(int(reading["n"]), float(reading["width"]), float(reading["k"]),
                     reading["tx_angles"], reading["rx_xy"])
    model.noise_relative = float(reading["noise_relative"])
    y = reading["Y"]
    material = np.zeros(model.size)
    free = np.arange(model.size)
    stage_cost = None
    q = None
    if arm in ("two_stage_dbim", "ve_host_nulling"):
        scratch = out / "warm" / arm
        (scratch / "online").mkdir(parents=True, exist_ok=True)
        stage_cost = online_fit(public, scratch)
        fit = load(scratch / "online" / f"{obs_id}.npz")
        material = fit["blind_chi"]
        free = np.flatnonzero(fit["blind_roi_weight"])
        if not bool(fit["fit_valid"]):
            raise RuntimeError(f"Invalid blind warm start for {obs_id}")
        if arm == "ve_host_nulling":
            q = beams(fit["blind_u_train"], fit["blind_host_weight"], fit["blind_roi_weight"])[0][0]
            old = load(OUT / "results" / f"{obs_id}__beams.npz")["A"][0]
            np.testing.assert_allclose(q @ q.conj().T, old @ old.conj().T, rtol=0., atol=1e-10)
            np.testing.assert_allclose(y @ q, load(OUT / "results" / f"{obs_id}__beams.npz")["K_virtual"][0],
                                       rtol=1e-9, atol=1e-11)
    job = CommonData(model, y, q)
    audits = Audits(started_wall, budget)
    if arm == "cie_soft":
        stop, fallback_count = run_cie(job, audits), 0
    else:
        stop, fallback_count = run_dbim(job, material, free, audits)
    elapsed, cpu = perf_counter() - started_wall, process_time() - started_cpu
    if audits.best is None:
        raise RuntimeError(f"No paid original-port audit for {arm} {obs_id}")
    info = dict(observation_id=obs_id, arm=arm, expected_budget_s=budget, elapsed_s=elapsed, cpu_s=cpu,
                terminal_reason=stop, projected_gradient_fallback_accepts=fallback_count, picked_history_index=audits.best, accepted_audits=sum(
                    row["within_budget"] for row in audits.history), state_rhs=model.state_rhs,
                state_factorizations=model.state_factorizations, stage1_cost=stage_cost)
    write_json(out / f"{obs_id}__{arm}.json", dict(summary=info, original_checks=audits.history))
    np.savez_compressed(out / f"{obs_id}__{arm}.npz", chi=audits.materials[audits.best],
                        original_train_prediction=audits.predictions[audits.best],
                        trial_materials=np.asarray(audits.materials),
                        trial_train_predictions=np.asarray(audits.predictions))
    print(obs_id, arm, stop, info["elapsed_s"], audits.history[audits.best], flush=True)


def nrmse(a, b):
    return float(np.linalg.norm(a-b) / np.linalg.norm(b))


def evidence_scores(out):
    study = out.parent
    pos = load(data_file(study, "raw", IDS[0]))
    weak = coarsen(pos["weak_weight"]) >= .5
    host = coarsen(pos["host_weight"]) >= .5
    truth_positive = coarsen(pos["true_chi"])
    weak_scale = truth_positive[weak].mean()
    evaluations = {}
    for obs_id in IDS:
        raw = load(data_file(study, "raw", obs_id))
        y = raw["Y"][0]
        tx, rx = raw["train_tx"], raw["train_rx"]
        ht, hr = raw["held_tx"], raw["held_rx"]
        negative = "_null" in obs_id
        truth = coarsen(raw["host_weight"] * raw["true_chi"]) if negative else truth_positive
        clean = raw["host_port" if negative else "positive_port"][0]
        coarse = CoarseTM(32, 3.2, 2 * np.pi, raw["source_angles"], raw["receivers_xy"])
        rows = {}
        for arm in ARMS:
            saved = load(out / f"{obs_id}__{arm}.npz")
            m = saved["chi"]
            predicted, _, _ = coarse.forward(m)
            np.testing.assert_allclose(predicted[np.ix_(rx, tx)], saved["original_train_prediction"],
                                      rtol=1e-9, atol=1e-11)
            thresholded = (m >= .5 * weak_scale) & ~host
            weak_loc = coarse.centers[weak].mean(axis=0)
            fit_loc = coarse.centers[thresholded].mean(axis=0) if thresholded.any() else None
            air = ~(weak | host)
            rows[arm] = dict(
                weak_amplitude_fraction=float(m[weak].mean() / weak_scale),
                weak_iou=float(np.count_nonzero(thresholded & weak) / np.count_nonzero(thresholded | weak)),
                weak_centroid_error_lambda=float(np.linalg.norm(fit_loc-weak_loc)) if fit_loc is not None else None,
                host_interior_rel_l2=nrmse(m[host], truth[host]),
                background_rmse=float(np.sqrt(np.mean((m[air]-truth[air])**2))),
                full_material_relative_l2=nrmse(m, truth),
                train_noisy_nrmse=nrmse(predicted[np.ix_(rx, tx)], y[np.ix_(rx, tx)]),
                train_clean_nrmse=nrmse(predicted[np.ix_(rx, tx)], clean[np.ix_(rx, tx)]),
                held_source_all_receivers_nrmse=nrmse(predicted[:, ht], clean[:, ht]),
                held_receiver_train_sources_nrmse=nrmse(predicted[np.ix_(hr, tx)], clean[np.ix_(hr, tx)]),
                cost=json.loads((out / f"{obs_id}__{arm}.json").read_text())["summary"],
            )
        evaluations[obs_id] = rows
    write_json(out / "scores.json", evaluations)


def main(out, budget):
    out.mkdir(parents=True, exist_ok=True)
    wall, cpu = perf_counter(), process_time()
    for index, arm in enumerate(ARMS):
        ids = IDS if index % 2 == 0 else IDS[::-1]
        for obs_id in ids:
            process(obs_id, arm, out, budget)
    evidence_scores(out)
    write_json(out / "cost.json", dict(elapsed_s=perf_counter()-wall, cpu_s=process_time()-cpu))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "gate1_single")
    parser.add_argument("--budget", type=float, default=15.)
    args = parser.parse_args()
    main(args.out.resolve(), args.budget)
