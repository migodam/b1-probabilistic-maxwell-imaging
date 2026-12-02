"""Four-arm paired original-physics Gate 1 on the frozen LD26 lossless shell."""

import argparse
from copy import copy
import json
from pathlib import Path
from time import perf_counter, process_time

from gate0_multiband import BANDS, HERE, LAW, clock, elapsed, rms, write_json
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

from design import (AMPLITUDE, FREQ, HELD_R, HELD_S, IMAGE_SHAPE, SCALE_X, TRAIN_R, TRAIN_S,
                    UPPER_X, ImageBasis, make_waves, material_columns)
from roi_wave import WindowWave

OUTPUT = HERE / "gate1_multiband"
ARMS = ("dbim_tv", "soft_visible_cie", "stage2_bg_dbim", "ve_rank1")
BLEND = "ve_blended_rank1"
CASES = ("ld26_shell_A_5f", "ld26_shell_A_null_5f")
BUDGET = 30.0
TV = .003
TV_EPS = .025
BETA = 2.
FREQ5 = FREQ[BANDS]
COLS = np.array([material_columns(f, LAW) for f in FREQ5])
STEPS = (1., .5, .25, .125)


def real_complex(v):
    return np.r_[v.real, v.imag]


def projected_direction(g, h, x, upper, damping):
    free = ~(((x <= 1e-12) & (g > 0)) | ((x >= upper - 1e-12) & (g < 0)))
    direction = np.zeros_like(x)
    if not free.any():
        return direction
    block = h[np.ix_(free, free)]
    diag = np.maximum(np.diag(block), max(float(np.mean(np.diag(block))), 1e-12))
    block.flat[::len(block)+1] += damping * diag
    direction[free] = -linalg.solve(block, g[free], assume_a="pos", check_finite=False)
    return direction


def gradient_matrix():
    nodes = np.arange(np.prod(IMAGE_SHAPE)).reshape(IMAGE_SHAPE)
    lo = np.r_[nodes[:, :-1].ravel(), nodes[:-1].ravel()]
    hi = np.r_[nodes[:, 1:].ravel(), nodes[1:].ravel()]
    index = np.arange(len(lo))
    grad = sparse.csr_matrix((np.r_[np.ones(len(lo)), -np.ones(len(lo))],
                             (np.tile(index, 2), np.r_[lo, hi])), shape=(len(lo), nodes.size))
    return sparse.block_diag((grad, grad), format="csr")


class TVPrior:
    def __init__(self):
        self.diff = gradient_matrix()
        self.scale = TV / self.diff.shape[0]

    def evaluate(self, x, derivative):
        edge = self.diff @ x
        radius = np.sqrt(edge**2 + TV_EPS**2)
        value = self.scale * np.sum(radius - TV_EPS)
        if not derivative:
            return value
        weights = self.scale / radius
        gradient = self.diff.T @ (weights * edge)
        hessian = self.diff.T @ self.diff.multiply(weights[:, None])
        return value, gradient, hessian.toarray()


class NativeProblem:
    def __init__(self, ops, basis, observed, host, roi, beam):
        self.ops, self.basis, self.observed = ops, basis, observed
        self.host, self.roi, self.beam = host, roi, beam
        self.increment = basis.basis.multiply(roi[:, None]).tocsr()
        self.upper = np.repeat(UPPER_X[LAW] / SCALE_X[LAW], basis.ncoef)
        self.target = observed if beam is None else observed @ beam
        self.full_norm = np.linalg.norm(observed)
        self.norm = np.linalg.norm(self.target)
        self.prior = TVPrior()
        self.trials, self.audit_count, self.solve_count = [], 0, 0
        self.search_ops = ops
        self.search_sources = TRAIN_S
        if beam is not None:
            self.search_ops = [copy(op) for op in ops]
            for op, v in zip(self.search_ops, beam, strict=True):
                op.incident = op.incident[:, TRAIN_S] @ v
            self.search_sources = None

    def node_maps(self, x):
        q = (self.increment @ (COLS @ x.reshape(2, -1)).T).T + self.host
        return q

    def render(self, x, original, derivative=False, all_ports=False):
        maps = self.node_maps(x)
        ports, tangents = [], []
        ops = self.ops if original else self.search_ops
        sources = (None if all_ports else TRAIN_S) if original else self.search_sources
        receivers = None if all_ports else TRAIN_R
        for i, op in enumerate(ops):
            q = np.zeros(self.basis.n, complex)
            q[self.basis.ids] = maps[i]
            data, _, tangent = op.solve(q, source_indices=sources, receiver_indices=receivers,
                                        derivative_indices=self.basis.ids if derivative else None)
            ports.append(AMPLITUDE * data)
            if derivative:
                jac0 = AMPLITUDE * (self.increment.T @ tangent.reshape(-1, len(self.basis.ids)).T).T
                tangents.append(np.hstack([jac0 * p for p in COLS[i]]))
        self.solve_count += len(ops)
        return np.array(ports), tangents

    def fit_eval(self, x, derivative=False):
        ports, tangents = self.render(x, False, derivative)
        err = real_complex((ports-self.target).ravel()) / self.norm
        score = .5 * float(err @ err)
        if derivative:
            j = real_complex(np.vstack(tangents)) / self.norm
            reg, grad, curv = self.prior.evaluate(x, True)
            return score+reg, j.T@err+grad, j.T@j+curv, ports
        return score + self.prior.evaluate(x, False), ports

    def audit(self, x, ports=None):
        if ports is None:
            ports, _ = self.render(x, True)
        self.audit_count += 1
        rel = float(np.linalg.norm(ports-self.observed) / self.full_norm)
        return rel, ports


class CIEBand:
    """FDFD port/state maps of the original affine soft-visible current space."""

    def __init__(self, op, target, basis):
        factor = splu(op._background)
        state_receiver = factor.solve(op.receiver[TRAIN_R].T, trans="T").T
        port = state_receiver * op._mass_k2[None]
        left, ss, vh = linalg.svd(port, full_matrices=False, check_finite=False)
        rank = int(np.count_nonzero(ss > .10 * ss[0]))
        visible = vh[:rank].conj().T
        self.offset = visible @ ((left[:, :rank].conj().T @ target) / ss[:rank, None])
        xy = op.full.xy[basis.ids]
        periods = np.ptp(xy, axis=0) + op.full.step
        harmonics = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-3, 4)), -1).reshape(-1, 2)
        fourier = np.exp(2j*np.pi*(xy/periods) @ harmonics.T) / np.sqrt(len(xy))
        dark = fourier - visible @ (visible.conj().T @ fourier)
        dl, ds, _ = linalg.svd(dark, full_matrices=False, check_finite=False)
        dark = dl[:, ds > 1e-10]
        self.current_basis = np.column_stack((dark, visible))
        self.field_basis = factor.solve(op._mass_k2[:, None] * self.current_basis)
        self.field_offset = AMPLITUDE * op.incident[:, TRAIN_S] + factor.solve(
            op._mass_k2[:, None] * self.offset
        )
        self.receiver_basis = port @ self.current_basis
        self.port_offset = port @ self.offset - target
        self.rank = (int(dark.shape[1]), rank)
        self.state_weight = 1. / np.linalg.norm(AMPLITUDE * op.incident[:, TRAIN_S])**2
        self.data_weight = 1. / np.linalg.norm(target)**2

    def current_update(self, q):
        q = q[:, None]
        a = BETA/(1+BETA*q)
        matrix = a * (self.current_basis - q*self.field_basis)
        offset = a * (self.offset - q*self.field_offset)
        h = self.data_weight * (self.receiver_basis.conj().T @ self.receiver_basis)
        h += self.state_weight * (matrix.conj().T @ matrix)
        rhs = self.data_weight * (self.receiver_basis.conj().T @ self.port_offset)
        rhs += self.state_weight * (matrix.conj().T @ offset)
        weights = -linalg.solve(h, rhs, assume_a="pos", check_finite=False)
        current = self.offset + self.current_basis @ weights
        fields = self.field_offset + self.field_basis @ weights
        port = self.port_offset + self.receiver_basis @ weights
        return current, fields, float(.5 * self.data_weight * np.linalg.norm(port)**2)


class SoftVisible:
    def __init__(self, problem):
        self.problem = problem
        self.blocks = [CIEBand(op, y, problem.basis)
                       for op, y in zip(problem.ops, problem.observed, strict=True)]

    def current_update(self, x):
        return [b.current_update(q) for b,q in zip(self.blocks, self.problem.node_maps(x), strict=True)]

    def cost(self, x, currents, derivative=False):
        n = self.problem.basis.ncoef
        nodes = self.problem.basis.basis
        hessian = np.zeros((2*n, 2*n))
        gradient = np.zeros(2*n)
        score = 0.
        for band, (q, state, block) in enumerate(zip(self.problem.node_maps(x), currents, self.blocks, strict=True)):
            j, field, port_cost = state
            denominator = 1 + BETA*q[:, None]
            residual = BETA * (j - q[:, None]*field) / denominator
            weight = block.state_weight / len(self.blocks)
            score += port_cost / len(self.blocks) + .5 * weight * np.linalg.norm(residual)**2
            if derivative:
                deriv = -BETA * (field + BETA*j) / denominator**2
                for p in range(2):
                    sl = slice(p*n, (p+1)*n)
                    row = COLS[band,p] * deriv
                    gradient[sl] += weight * (nodes.T @ np.sum((row.conj()*residual).real, axis=1))
                    diagonal = weight * np.sum(abs(row)**2, axis=1)
                    hessian[sl, sl] += (nodes.T @ nodes.multiply(diagonal[:, None])).toarray()
        if derivative:
            reg, grad, curv = self.problem.prior.evaluate(x, True)
            return score+reg, gradient+grad, hessian+curv
        return score+self.problem.prior.evaluate(x, False)


def load_training(name):
    with np.load(HERE / "output/online" / f"{name}.npz", allow_pickle=False) as source:
        y, roi, predicted = source["Y_train"], source["blind_roi_weight"], source["K_host_train"]
        if not bool(source["fit_valid"]):
            raise ValueError("Missing valid Stage 1")
    # These two named arrays are algorithm outputs of train-only Gate 0 Stage 1.
    # No truth or unseen probe is read before the arm has finished.
    with np.load(HERE / "output/raw" / f"{name}.npz", allow_pickle=False) as source:
        host = source["fit_chi_by_frequency"] * source["blind_host_weight"]
    with np.load(HERE / "results" / f"{name}__beams.npz", allow_pickle=False) as source:
        beam = source["A"][..., :1]
    np.testing.assert_allclose(np.sum(abs(beam)**2, axis=1), 1., atol=1e-12)
    return y, host, roi, beam, predicted


def execute(name, method, arm_path, stage1_cost, beam_cost):
    started = clock()
    y, fit_host, roi, beam, host_port = load_training(name)
    ops0 = make_waves(frequencies=FREQ5)
    basis = ImageBasis(ops0[0])
    ops = [WindowWave(original, basis.ids) for original in ops0]
    two_stage = method in ("stage2_bg_dbim", "ve_rank1", BLEND)
    virtual = method in ("ve_rank1", BLEND)
    paid_prefix = stage1_cost if two_stage else 0.
    if virtual:
        paid_prefix += beam_cost

    def paid():
        return perf_counter() - started[0] + paid_prefix

    projection = beam if virtual else None
    if method == BLEND:
        n = len(TRAIN_S)
        physical = np.broadcast_to(np.sqrt(.5) * np.eye(n), (len(FREQ5), n, n))
        projection = np.concatenate((physical, np.sqrt(.5 * n) * beam), axis=-1)
    problem = NativeProblem(ops, basis, y, fit_host if two_stage else np.zeros_like(fit_host),
                            roi if two_stage else np.ones_like(roi), projection)
    if method == BLEND:
        problem.norm = problem.full_norm
    soft = SoftVisible(problem) if method == "soft_visible_cie" else None
    x = np.zeros(2*basis.ncoef)
    snapshots, train_ports, history = [], [], []
    state_index = 0
    current_port = problem.render(x, True)[0]
    if two_stage:
        np.testing.assert_allclose(current_port, host_port, rtol=2e-10, atol=1e-12)
    audit_guard = .25

    def audit(candidate, native_score, accepted, ports=None, step=None):
        nonlocal audit_guard
        begin = perf_counter()
        rel, audit_ports = problem.audit(candidate, ports)
        duration = perf_counter()-begin
        audit_guard = max(audit_guard, 1.2*duration)
        history.append(dict(paid_wall_s=paid(), original_train_rel=rel, search_objective=native_score,
                            accepted_search=accepted, line_step=step, present=bool(paid() <= BUDGET)))
        snapshots.append(candidate.copy())
        train_ports.append(audit_ports.copy())

    audit(x, None, True, current_port)
    damping = .015
    rejected = 0
    search_guard = .4
    reason = "paid_time"
    while paid() + search_guard + audit_guard < BUDGET:
        begin = perf_counter()
        if soft is None:
            value, grad, curv, _ = problem.fit_eval(x, True)
        else:
            current = soft.current_update(x)
            value, grad, curv = soft.cost(x, current, True)
        search_guard = max(.25, 1.3*(perf_counter()-begin))
        direction = projected_direction(grad, curv, x, problem.upper, damping)
        if np.max(abs(direction)) < 1e-8:
            reason = "projected_stationarity"
            break
        advanced = False
        for step in STEPS:
            if paid() + audit_guard >= BUDGET:
                break
            candidate = np.clip(x + step*direction, 0., problem.upper)
            if np.max(abs(candidate-x)) < 1e-10:
                continue
            if soft is None:
                proposed, pred = problem.fit_eval(candidate)
            else:
                proposed, pred = soft.cost(candidate, current), None
            accept = bool(proposed < value-1e-12)
            # Dense physical DBIM trials are already full-source audits. VE candidates
            # incur a fresh all-train original audit. CIE audits its material proposals.
            audit(candidate, float(proposed), accept, pred if not virtual else None, step)
            if accept:
                x = candidate
                advanced = True
                state_index += 1
                break
        if advanced:
            rejected = 0
            damping = max(.001, damping * .8)
        else:
            rejected += 1
            damping *= 3
            if rejected >= 6:
                reason = "projected_line_search_plateau"
                break
    eligible = [i for i, row in enumerate(history) if row["present"]]
    best = min(eligible, key=lambda i: history[i]["original_train_rel"])
    online_cost = elapsed(started)
    chosen = snapshots[best]
    all_port, _ = problem.render(chosen, True, all_ports=True)
    np.testing.assert_allclose(all_port[:, TRAIN_R][:, :, TRAIN_S], train_ports[best], atol=2e-12, rtol=1e-10)
    np.savez_compressed(
        arm_path.with_suffix(".npz"), coefficients=np.array(snapshots), audit_train=np.array(train_ports),
        selected_index=best, fit_chi=problem.node_maps(chosen), host=problem.host,
        all_ports=all_port, xy=ops0[0].xy[basis.ids],
    )
    result = {"observation": name, "arm": method, "stop": reason, "stage1_and_beam_wall_s": paid_prefix,
              "online_wall_s": online_cost["wall_s"], "online_cpu_s": online_cost["cpu_s"],
              "total_wall_s": online_cost["wall_s"]+paid_prefix, "limit_wall_s": BUDGET,
              "audit_count": problem.audit_count, "audit_selected": best, "accepted_steps": state_index,
              "physical_band_solves_with_offline_render": problem.solve_count, "history": history}
    if soft is not None:
        result["dark_and_visible_ranks"] = [list(b.rank) for b in soft.blocks]
    write_json(arm_path.with_suffix(".json"), result)
    print(name, method, reason, len(history), best, online_cost["wall_s"], flush=True)


def main(blend_only):
    OUTPUT.mkdir(exist_ok=True)
    setup_cost = json.loads((HERE / "output/raw/cost_multiband.json").read_text())["observations"]
    design_cost = json.loads((HERE / "results/cost_score.json").read_text())["online"]
    for idx, name in enumerate(CASES):
        fit_cost = setup_cost[name]["blind_online_fit_and_host_model"]["wall_s"]
        beam_cost = design_cost[name]["beam_wall_s"]
        order = (BLEND,) if blend_only else (ARMS if idx == 0 else ARMS[::-1])
        for method in order:
            execute(name, method, OUTPUT / f"{name}__{method}", fit_cost, beam_cost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blend-only", action="store_true")
    main(parser.parse_args().blend_only)
