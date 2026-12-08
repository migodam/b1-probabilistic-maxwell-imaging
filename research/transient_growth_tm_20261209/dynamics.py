"""Diagnose real, matrix-free finite-time TSOM/CIE dynamics on saved states."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular, svdvals
import torch

from observations import CASES, HORIZONS, KS, SEEDS, STEPS, TRAIN, load, model_for, noise
from run import METHODS, arm_dir, dimensions, open_geometry, update_for, write_npz
from tangent import (LinearMap, adjacent_alignment, coordinate_embedding, leading_singular,
                     restrict, spectral_radius, trajectory_product, transpose)

NORMS = np.linalg.norm
FD_STEPS = (1e-4, 1e-5, 1e-6)
FOLLOWUP = {"austria_c0p5": 2, "austria_c2": 29, "austria_c4": 2}


def unit(a):
    return a / max(NORMS(a), 1e-300)


def js(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


class Metric:
    def __init__(self, R, x_scale, j_scale, pr_scale, coeff_shape, n):
        self.R = torch.from_numpy(R)
        self.iR = torch.from_numpy(solve_triangular(R, np.eye(R.shape[0], dtype=complex)))
        self.x_scale, self.j_scale, self.pr_scale = x_scale, j_scale, pr_scale
        self.coeff_shape = (*coeff_shape, 2)
        self.n, self.c = n, int(np.prod(self.coeff_shape))
        self.size = n + 3 * self.c
        self.jslice = slice(n, n+self.c)
        self.history = slice(n+self.c, self.size)
        self.current = coordinate_embedding(self.size, self.jslice)
        self.material = coordinate_embedding(self.size, slice(0, n))

    def pack(self, state):
        x, a, g, p = state
        scaled = (self.R @ a / self.j_scale, g / self.pr_scale, p / self.pr_scale)
        return torch.cat([x / self.x_scale, *(torch.view_as_real(q.resolve_conj()).reshape(-1) for q in scaled)])

    def unpack(self, vector):
        x, a, g, p = vector.split((self.n, self.c, self.c, self.c))
        a, g, p = (torch.view_as_complex(q.reshape(self.coeff_shape).contiguous()) for q in (a, g, p))
        return self.x_scale * x, self.iR @ a * self.j_scale, self.pr_scale * g, self.pr_scale * p

    def output_norms(self, vector):
        return dict(x=float(NORMS(vector[:self.n])), Ja=float(NORMS(vector[self.jslice])), Jd=0.,
                    state=float(NORMS(vector)), history=float(NORMS(vector[self.history])))


class Orbit:
    def __init__(self, root, case, method):
        self.root = root
        self.geo, R, _, _ = open_geometry(root)
        self.obs = load(root / "observations", case)
        self.op = update_for(self.geo, self.obs, method)
        self.sx, self.sj, self.se, self.sy = dimensions(self.obs)
        with np.load(arm_dir(root, case, method) / "clean.npz") as f:
            self.states = [tuple(torch.from_numpy(v) for v in s) for s in zip(*(f[k] for k in ("x", "A", "g", "p")), strict=True)]
        scales = []
        for arm in METHODS:
            with np.load(arm_dir(root, case, arm) / "clean.npz") as f:
                scales.append(NORMS(f["g"][1]))
        self.metric = Metric(R, self.sx, self.sj, float(np.mean(scales)), self.states[0][1].shape,
                             self.obs["x"].size)
        self.base = [self.metric.pack(s) for s in self.states]
        self.cached = {}
        self.counts = dict(jvp=0, vjp=0, impulse_steps=0, mixed_jvp=0, mixed_vjp=0)

    def fn(self, z, first=False):
        return self.metric.pack(self.op.step(self.metric.unpack(z), first=first))

    def map(self, k):
        if k not in self.cached:
            f = lambda z: self.fn(z, first=k == 0)
            p = self.base[k]
            _, backward = torch.func.vjp(f, p)

            def jvp(v):
                self.counts["jvp"] += 1
                with torch.no_grad():
                    return torch.func.jvp(f, (p,), (torch.as_tensor(v).contiguous(),))[1].numpy()

            def vjp(v):
                self.counts["vjp"] += 1
                return backward(torch.as_tensor(v).contiguous())[0].detach().numpy()

            self.cached[k] = LinearMap((self.metric.size, self.metric.size), jvp, vjp)
        return self.cached[k]

    def data_fn(self, z, y, k):
        return self.metric.pack(self.op.step_y(self.metric.unpack(z), y, first=k == 0))

    def data_jvp(self, k, z, eta):
        self.counts["mixed_jvp"] += 1
        with torch.no_grad():
            return torch.func.jvp(lambda a, y: self.data_fn(a, y, k), (self.base[k], self.op.Y), (z, eta))[1]

    def data_adjoint(self, k, w):
        self.counts["mixed_vjp"] += 1
        _, back = torch.func.vjp(lambda a, y: self.data_fn(a, y, k), self.base[k], self.op.Y)
        return tuple(v.detach() for v in back(w))

    def signature(self, info):
        return tuple(info[key].numpy() for key in ("clip_lower", "clip_upper", "restart")) + ((info["pr_raw"] <= 0).numpy(),)

    def replay(self, k, v, epsilon, h, anchor=None, base_signatures=None):
        z = self.metric.unpack(self.base[k] + torch.as_tensor(epsilon * v))
        d = None if anchor is None else torch.as_tensor(epsilon * self.sj * anchor)
        reached, switches = {}, np.zeros(4, int)
        for offset in range(h):
            z, info = self.op.step_with_info(z, first=(k + offset == 0), deterministic=d if offset == 0 else None)
            self.counts["impulse_steps"] += 1
            if base_signatures is not None:
                differs = [np.count_nonzero(a != b) for a, b in zip(self.signature(info), base_signatures[offset])]
                switches += differs
            if offset + 1 in HORIZONS or offset + 1 == h:
                reached[offset + 1] = (self.metric.pack(z).numpy(), switches.copy())
        return reached


def compressed_svd(result):
    return {k: v for k, v in result.items() if k not in ("right", "left")}


def material_impulse_step(orbit, k, v):
    x = orbit.states[k][0].numpy()
    delta = abs(v[:orbit.metric.n] * orbit.sx)
    moving = delta > 0
    margins = np.minimum(x[moving], 6 - x[moving]) / delta[moving]
    return min(1e-5, float(np.min(margins, initial=np.inf)) / 2)


def check_impulse(orbit, k, v, h, predictions, anchor=None, steps=FD_STEPS):
    s = orbit.metric
    signatures = [orbit.signature(orbit.op.update_info(orbit.states[k + i])) for i in range(h)]
    rows = []
    for eps in steps:
        plus = orbit.replay(k, v, eps, h, anchor, signatures)
        minus = orbit.replay(k, v, -eps, h, anchor, signatures)
        x = orbit.states[k][0].numpy()
        perturb = eps*s.x_scale*v[:s.n]
        outside = [int(np.count_nonzero((xt < 0) | (xt > 6))) for xt in (x+perturb,x-perturb)]
        for t, derivative in predictions.items():
            w, swp = plus[t]
            u, swm = minus[t]
            base = orbit.base[k + t].numpy()
            actual = (w-u)/(2*eps)
            row = dict(h=t, epsilon=eps, **s.output_norms(actual), offbox_input_plus=outside[0],
                       offbox_input_minus=outside[1],
                       one_sided_plus=s.output_norms((w - base)/eps),
                       one_sided_minus=s.output_norms((base - u)/eps),
                       branch_changes_plus=swp, branch_changes_minus=swm)
            if derivative is not None:
                difference = actual - derivative
                row.update(ad={**s.output_norms(derivative)}, full_fd_error=float(NORMS(difference)/max(NORMS(derivative), 1e-300)),
                           x_fd_error=float(NORMS(difference[:s.n])/max(NORMS(derivative[:s.n]), 1e-300)),
                           ja_fd_error=float(NORMS(difference[s.jslice])/max(NORMS(derivative[s.jslice]), 1e-300)))
            rows.append(row)
    return rows


def memory_projection(op, slices):
    def apply(v):
        out = op.apply(v)
        out[slices] = 0.
        return out

    def adjoint(w):
        keep = w.copy()
        keep[slices] = 0.
        return op.adjoint(keep)

    return LinearMap(op.shape, apply, adjoint)


def physical_blocks(model, x, vd, seed):
    def pa(a):
        return a - vd @ (vd.conj().T @ a)

    backward = pa(model.GH(x[:, None]*vd))
    forward = pa(x[:, None]*model.G(vd))
    rng = np.random.default_rng(seed)
    v = unit(pa(rng.standard_normal(x.shape) + 1j*rng.standard_normal(x.shape)))
    original = svdvals(x[:, None]*model.G(vd), check_finite=False)[0]
    for _ in range(14):
        av = pa(x*model.G(v))
        v = unit(pa(model.GH(x*av)))
    av = pa(x*model.G(v))
    return dict(Pa_XG_Pd=float(svdvals(forward, check_finite=False)[0]),
                Pd_XG_Pa=float(svdvals(backward, check_finite=False)[0]),
                Pa_XG_Pa_lower_bound=float(NORMS(av)), XG_Pd=float(original),
                G_columns=2*vd.shape[1]+15, GH_columns=vd.shape[1]+14)


def readout_attribution(orbit, k, perturbation):
    metrics, op = orbit.metric, orbit.op
    x, j, e = (v.numpy() for v in op.observe(orbit.states[k]))
    dx, da, _, _ = (v.numpy() for v in metrics.unpack(torch.as_tensor(perturbation)))
    dj, de = orbit.geo.U.numpy() @ da, orbit.geo.GU.numpy() @ da
    r = j - x[:, None] * e
    beta = op.beta or 0.
    v, dv = e + beta*j, de + beta*dj
    w = op.ws.numpy()
    power_e, power_v = (abs(a)**2 @ w for a in (e, v))
    vox = (x > 1e-10) & (x < 6 - 1e-10)
    def inner(left, right):
        return np.real(left.conj() * right) @ w
    state_tangent = dj - x[:, None]*de
    direct = vox * (1 + beta*x) * inner(v, state_tangent) / power_v
    mismatch = vox * (1 + beta*x) * inner(dv, r) / power_v
    dR = state_tangent - dx[:, None]*e
    energy = abs(dx)**2
    lowest = int(np.ceil(len(x)*.1))
    small_e = np.argsort(power_e)[:lowest]
    small_v = np.argsort(power_v)[:lowest]
    total = max(energy.sum(), 1e-300)
    report = dict(x_gain=NORMS(dx)/orbit.sx, material_from_direct=NORMS(direct)/orbit.sx,
                  material_from_state_mismatch=NORMS(mismatch)/orbit.sx,
                  decomposition_relative_error=NORMS(dx-direct-mismatch)/max(NORMS(dx), 1e-300),
                  original_R=NORMS(r)/orbit.sj, delta_R_gain=NORMS(dR)/orbit.sj,
                  delta_XE_gain=NORMS(dx[:, None]*e)/orbit.sj, XG_deltaJ_gain=NORMS(x[:, None]*de)/orbit.sj,
                  material_energy_fraction_weakest_E_decile=float(energy[small_e].sum()/total),
                  material_energy_fraction_weakest_readout_decile=float(energy[small_v].sum()/total),
                  field_energy_p10=float(np.quantile(power_e,.1)), readout_energy_p10=float(np.quantile(power_v,.1)))
    return report, dict(dx=dx, dJ=dj, dE=de, dR=dR, E=e, R=r, direct=direct, mismatch=mismatch)


def checkpoint(orbit, model, k, seed, targeted=False):
    metrics = orbit.metric
    get = orbit.map
    local, adjacent = [leading_singular(get(k + i), rank=2, oversample=2, passes=1, seed=seed + i) for i in (0, 1)]
    sr = spectral_radius(get(k), steps=46, count=4, seed=seed)
    eigenpairs = [[float(v.real), float(v.imag)] for v in sr.pop("ritz_values")]
    sr["ritz_values_real_imag"] = eigenpairs
    own = {"k": k, "targeted": targeted, "local": compressed_svd(local), "ritz": sr,
           "alignment": adjacent_alignment(local, adjacent), "finite": {}, "random_impulse": {},
           "physical_blocks": physical_blocks(model, orbit.states[k][0].numpy(), orbit.geo.Vd.numpy(), seed)}
    pre_post = dict(right_state=local["right"][:, 0], left_state=local["left"][:, 0])
    source_x = coordinate_embedding(metrics.size, np.flatnonzero((orbit.states[k][0].numpy() > 1e-5) &
                                                                (orbit.states[k][0].numpy() < 6-1e-5)))
    raw = np.random.default_rng(seed)
    if source_x.shape[1] == 0:
        raise RuntimeError(f"No interior material injection coordinates at {k}")
    own["interior_count"] = source_x.shape[1]
    projections = dict(ambient=local["right"][:, 0],
                       x=source_x.apply(unit(raw.standard_normal(source_x.shape[1]))),
                       Ja=metrics.current.apply(unit(raw.standard_normal(metrics.c))))
    ambient_results, optimum_results = {}, {}
    zero = np.zeros(metrics.size)
    dshape = (orbit.geo.Vd.shape[1], orbit.geo.B.shape[1])
    anchor = unit(raw.standard_normal(dshape) + 1j*raw.standard_normal(dshape))
    plus, minus = orbit.replay(k, zero, 1e-5, 10, anchor), orbit.replay(k, zero, -1e-5, 10, anchor)
    for h in HORIZONS:
        along = trajectory_product(get, k, h)
        fixed = trajectory_product(get, k, h, frozen=True)
        current_to_material = restrict(along, metrics.current, transpose(metrics.material))
        overall = local if h == 1 else leading_singular(along, rank=2, oversample=1, passes=0, seed=seed)
        # Frozen power is estimated independently, never by reusing an along-orbit vector.
        power = local if h == 1 else leading_singular(fixed, rank=1, oversample=1, passes=0, seed=seed)
        prop = leading_singular(current_to_material, rank=5 if h in (1, 10) else 2,
                                oversample=2, passes=1, seed=seed+10)
        own["finite"][h] = dict(along=compressed_svd(overall), frozen=compressed_svd(power),
                                 Ja_to_x=compressed_svd(prop))
        if h in (1, 10):
            pre_post[f"current_input_h{h}"] = prop["right"]
            pre_post[f"material_output_h{h}"] = prop["left"]
        own["random_impulse"][h] = {name: metrics.output_norms(along.apply(v)) for name,v in projections.items()}
        own["random_impulse"][h]["Jd_anchor_once"] = metrics.output_norms((plus[h][0]-minus[h][0])/(2e-5))
        ambient_results[h] = along.apply(projections["ambient"])
        if h == 1:
            best = metrics.current.apply(prop["right"][:, 0])
        optimum_results[h] = along.apply(best)
    own["fd_ambient_top"] = check_impulse(orbit, k, projections["ambient"], 10, ambient_results)
    own["fd_ja_top_one_step"] = check_impulse(orbit, k, best, 10, optimum_results)
    for name in ("x", "Ja"):
        prediction = {h: trajectory_product(get, k, h).apply(projections[name]) for h in HORIZONS}
        eps = material_impulse_step(orbit,k,projections[name]) if name == "x" else 1e-5
        own[f"fd_random_{name}"] = check_impulse(orbit, k, projections[name], 10, prediction, steps=(eps,))
    own["fd_anchor"] = check_impulse(orbit, k, zero, 10, {h: None for h in HORIZONS}, anchor)
    own["readout"], details = readout_attribution(orbit, k+1, optimum_results[1])
    pre_post.update(details)
    pre_post["physical_J_in"] = orbit.geo.U.numpy() @ metrics.unpack(torch.as_tensor(best))[1].numpy()
    pre_post["x_base"] = orbit.states[k+1][0].numpy()
    v_no_memory = best.copy()
    for h in range(1, 11):
        v_no_memory = memory_projection(get(k+h-1), metrics.history).apply(v_no_memory)
        if h in own["finite"]:
            own["finite"][h]["top_ja_full_memory"] = metrics.output_norms(optimum_results[h])
            own["finite"][h]["same_ja_no_memory_tangent"] = metrics.output_norms(v_no_memory)
    orbit.cached.clear()
    return own, pre_post


def data_trajectory(orbit, case, method, end_targets):
    m, op = orbit.metric, orbit.op
    waves = op.Y.numpy()
    d = np.stack([noise(seed, waves.shape) for seed in SEEDS]) * orbit.sy
    ur = orbit.geo.U_d.numpy()
    retained = ur @ (ur.conj().T @ d[0])
    paths = dict(zip((str(s) for s in SEEDS), d, strict=True))
    paths["retained_8301"] = retained
    paths["omitted_8301"] = d[0] - retained
    gains, projection, tops = {}, {}, {}
    folder = arm_dir(orbit.root, case, method)
    for name, eta in paths.items():
        dt = torch.as_tensor(eta)
        direct = NORMS((ur.conj().T @ eta) / orbit.geo.sigma_d.numpy()[:, None]) / orbit.sj
        state = torch.zeros_like(orbit.base[0])
        matrix = []
        for k in range(STEPS+1):
            values = m.output_norms(state.numpy())
            values.update(Jd=direct, J=float(np.hypot(values["Ja"], direct)))
            matrix.append(values)
            if name == str(SEEDS[0]) and k in end_targets:
                tops[k] = state.numpy().copy()
            if k < STEPS:
                state = orbit.data_jvp(k, state, dt)
                if not torch.isfinite(state).all():
                    break
        receipt = dict(k_reached=len(matrix)-1, forcing_relative_norm=NORMS(eta)/orbit.sy, gains=matrix)
        tangent_vectors = {}
        if name in (str(s) for s in SEEDS):
            for eps in (0.001, 0.01, 0.02):
                stem = f"noise{eps*100:g}_seed{name}.npz"
                with np.load(folder / stem) as f:
                    tangent_vectors[str(eps)] = dict(x=(f["x"] - np.stack([v[0].numpy() for v in orbit.states])) / (m.x_scale*eps))
        if tangent_vectors:
            def error_table(probe_scale):
                # A finite replay with the same held datum, alongside the AD trajectory.
                plus = update_for(orbit.geo, orbit.obs, method, waves + probe_scale*eta)
                minus = update_for(orbit.geo, orbit.obs, method, waves - probe_scale*eta)
                p, q = plus.initial(), minus.initial()
                state = torch.zeros_like(orbit.base[0])
                checks = {}
                for k in range(max(end_targets)+1):
                    if k in end_targets:
                        a = state[:m.n].numpy()
                        central = (p[0]-q[0]).numpy()/(2*probe_scale*m.x_scale)
                        checks[k] = dict(central_gain=NORMS(central), ad_gain=NORMS(a),
                                         ad_relative_error=NORMS(central-a)/max(NORMS(a),1e-300),
                                         cos_measured={amp: float(np.dot(unit(a), unit(row["x"][k]))) for amp,row in tangent_vectors.items()})
                    if k < max(end_targets):
                        p, q = plus.step(p, first=(k==0)), minus.step(q, first=(k==0))
                        state = orbit.data_jvp(k,state,dt)
                return checks
            if name == str(SEEDS[0]):
                receipt["finite_data_checkpoints"] = error_table(1e-6)
        gains[name] = receipt
    eta = torch.as_tensor(d[0])
    for t, scaled_state in tops.items():
        a = scaled_state[:m.n]
        direction = m.material.apply(unit(a))
        w = torch.as_tensor(direction)
        contrib = np.zeros(t)
        for k in reversed(range(t)):
            w, dy = orbit.data_adjoint(k, w)
            contrib[k] = torch.sum((dy.conj()*eta).real).item()
        projection[t] = dict(gain=NORMS(a), sum=contrib.sum(), per_step=contrib,
                             signed_windows={f"{i}:{j}": float(contrib[i:j].sum()) for i,j in
                                             ((0,4),(4,19),(19,39),(39,79),(79,129),(129,STEPS))})
    return dict(noise=gains, signed_material_contributions=projection), tops


def compute(root, case, method, phase):
    torch.set_num_threads(1)
    start = time.perf_counter()
    orbit = Orbit(root, case, method)
    out = root / "diagnostics" / case / method
    out.mkdir(parents=True, exist_ok=True)
    if phase == "data":
        record, arrays = data_trajectory(orbit, case, method, sorted({*KS, FOLLOWUP[case] + 1, 200}))
        write_npz(out / "data_directions.npz", **{f"state_{k}": v for k,v in arrays.items()})
        (out / "data.json").write_text(json.dumps(dict(record, counts=orbit.counts, wall_s=time.perf_counter()-start), default=js) + "\n")
        print(case, method, "data", time.perf_counter()-start, flush=True)
    else:
        model = model_for(orbit.obs)
        checkpoints = (FOLLOWUP[case],) if phase == "targeted" else KS
        for k in checkpoints:
            then = time.perf_counter()
            record, arrays = checkpoint(orbit, model, k, 4073+k, phase == "targeted")
            write_npz(out / f"directions_{k}.npz", **arrays)
            (out / f"checkpoint_{k}.json").write_text(json.dumps(dict(record, scales=dict(x=orbit.sx, J=orbit.sj, PR=orbit.metric.pr_scale),
                                                                      counts=orbit.counts, wall_s=time.perf_counter()-then), default=js) + "\n")
            print(case, method, k, "rho", record["ritz"]["rho"], "norm", record["local"]["norm_lower_bound"],
                  "Ja→x", record["finite"][1]["Ja_to_x"]["norm_lower_bound"], time.perf_counter()-then, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--phase", choices=("checkpoints", "targeted", "data"), default="checkpoints")
    args = parser.parse_args()
    compute(args.folder, args.case, args.method, args.phase)
