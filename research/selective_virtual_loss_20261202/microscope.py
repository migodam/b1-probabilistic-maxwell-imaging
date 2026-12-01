"""Known-shape TM microscope. The inversion programs never access these modes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.linalg import eigvals, lu_factor, lu_solve, solve, svdvals
from scipy.optimize import minimize

from stage_model import build_operator


DOSES = (.60, .15, 0.)
MILD = (.03, .075)
CAPS = (24, 24, 48)
ARMS = ("original", "full_space", "free_complex", "selective", "equal_work")
SEEDS = np.array([(a, b) for a in (.05, .45, .85, 1.25, 1.75)
                  for b in (.10, .55, 1.0, 1.45, 1.90)]) / 2
OFFSETS = np.array([[0, 0], [.31, .19], [-.31, -.19], [.62, -.29], [-.62, .29],
                    [.84, .41], [-.84, -.41], [.13, -.53], [-.13, .53]]) / 2
TOL = np.array([.15, .25])


def alpha_relative(dose):
    return np.sqrt(7 + 6j*dose).imag / np.sqrt(7)


def norm(a):
    return float(np.linalg.norm(a))


def rms(a):
    return float(np.sqrt(np.mean(abs(a)**2)))


def near(x):
    return bool(np.all(abs(np.asarray(x)[:2]-1) <= TOL+2e-14))


@dataclass
class Regions:
    green: np.ndarray
    port: np.ndarray
    incident: np.ndarray
    modes: np.ndarray

    @classmethod
    def from_stage(cls, model, modes, support):
        return cls(model.dense_green[np.ix_(support, support)], model.port[:, support],
                   model.incident[support], modes[support])

    def solve(self, phases, jac=False):
        q = self.modes @ phases
        f = lu_factor(np.eye(len(q)) - self.green*q, check_finite=False)
        field = lu_solve(f, self.incident, check_finite=False)
        prediction = self.port @ (q[:, None]*field)
        if not jac:
            return prediction, field
        receiver = lu_solve(f, self.port.T, check_finite=False)
        tangent = np.stack([(receiver.T * mode) @ field for mode in self.modes.T])
        return prediction, field, tangent

    def grid(self, axes, multiplier, references, scales):
        """Eliminate weak-region changes by a column update of the strong solve."""
        a_axis, b_axis = axes
        strong, weak = (self.modes * multiplier).T
        active_b = np.flatnonzero(weak)
        weight = weak[active_b]
        drive = np.column_stack((self.incident, self.green[:, active_b] * weight))
        shape = (len(references), len(a_axis), len(b_axis))
        values = np.empty(shape)
        base_size = self.incident.shape[1]
        eye = np.eye(len(strong))
        small_eye = np.eye(len(weight))
        closure = []
        for i, a in enumerate(a_axis):
            q0 = a * strong
            full = solve(eye - self.green*q0, drive, check_finite=False)
            base, update = full[:, :base_size], full[:, base_size:]
            data0 = self.port @ (q0[:, None] * base)
            update_port = self.port[:, active_b] * weight + self.port @ (q0[:, None] * update)
            for j, b in enumerate(b_axis):
                eb = solve(small_eye-b*update[active_b], base[active_b], check_finite=False)
                prediction = data0+b*(update_port @ eb)
                values[:, i, j] = np.sum(abs(prediction-references)**2, axis=(1, 2))/scales
                if (i, j) in ((0, 0), (len(a_axis)//2, len(b_axis)//2),
                              (len(a_axis)-1, len(b_axis)-1)):
                    direct = self.solve(multiplier*np.array([a, b]))[0]
                    closure.append(float(np.max(abs(direct-prediction))))
        if max(closure) > 5e-10:
            raise ArithmeticError(f"restricted update mismatch {max(closure)}")
        return values, max(closure)


def objective(op, arm, dose, reading):
    normalizer = norm(reading)**2

    def value(x):
        if arm == "selective":
            scale = 1+1j*dose
            phases = scale*x[:2]
        elif arm == "free_complex" and dose:
            scale = 1.
            phases = x[:2] + 1j*x[2:]
        else:
            scale = 1.
            phases = x[:2]
        pred, _, tangent = op.solve(phases, jac=True)
        err = pred-reading
        direction = 2*np.einsum("mrs,rs->m", tangent, err.conj())/normalizer
        if arm == "free_complex" and dose:
            return norm(err)**2/normalizer, np.r_[direction.real, -direction.imag]
        return norm(err)**2/normalizer, (scale*direction).real

    return value


class CallLimit(Exception):
    pass


def limited_descent(value, x0, upper, max_calls):
    """Count all trials, including ones SciPy rejects and the best feasible paid trial."""
    costs, points = [], []

    def charged(x):
        if len(costs) >= max_calls:
            raise CallLimit
        obj, gradient = value(x)
        costs.append(float(obj))
        points.append(np.asarray(x).copy())
        return obj, gradient

    try:
        result = minimize(charged, x0, jac=True, method="L-BFGS-B",
                          bounds=list(zip(np.zeros(len(x0)), upper, strict=True)),
                          options={"maxiter": max_calls, "maxls": 20, "ftol": 1e-11, "gtol": 2e-7})
        status = str(result.message)
    except CallLimit:
        status = "full-wave call cap"
    best = int(np.argmin(costs))
    return points[best], dict(start=np.asarray(x0).tolist(), end=points[best].tolist(),
                              calls=len(costs), native=float(costs[best]), status=status)


def continuation(models, reading, seed, limits, arm):
    point = seed
    original = objective(models["original", 0.], "original", 0., reading)
    trace = []
    for dose, cap in zip(DOSES, CAPS, strict=True):
        if arm == "free_complex" and dose:
            upper = np.r_[limits, dose*limits]
            if len(point) == 2:
                point = np.r_[point, 0., 0.]
        else:
            upper = limits
            point = point[:2]
        main = objective(models[arm, dose], arm, dose, reading)
        point, native = limited_descent(main, np.clip(point, 0., upper), upper, cap-1)
        audit = original(point[:2])[0]
        native.update(dose=dose, original=float(audit), paid=native["calls"]+1)
        trace.append(native)
    selected = min(trace, key=lambda step: step["original"])
    return dict(trace=trace, raw=point[:2].tolist(), selected=selected["end"][:2],
                original=selected["original"], total_calls=sum(item["paid"] for item in trace),
                hit=near(selected["end"]), raw_hit=near(point))


def same_work_restarts(models, reading, seed, limits, reference):
    value = objective(models["original", 0.], "original", 0., reading)
    trace, remaining = [], reference["total_calls"]
    for offset in OFFSETS:
        if remaining < 2:
            break
        start = np.clip(seed+offset*limits, 0., limits)
        if any(np.array_equal(start, p["start"]) for p in trace):
            continue
        # Original-frequency objective calls already paid for exact physical audits.
        _, entry = limited_descent(value, start, limits, min(24, remaining))
        entry.update(original=entry["native"], dose=0., paid=entry["calls"])
        trace.append(entry)
        remaining -= entry["calls"]
    selected = min(trace, key=lambda step: step["original"])
    return dict(trace=trace, selected=selected["end"], raw=trace[-1]["end"],
                original=selected["original"], total_calls=reference["total_calls"]-remaining,
                call_cap=reference["total_calls"], reference_cpu_s=reference["cpu_s"],
                hit=near(selected["end"]), raw_hit=near(trace[-1]["end"]))


def basin_grid(values, axes, limits):
    shape = values.shape
    flat = values.ravel()
    first = np.arange(flat.size)
    for i, j in np.ndindex(shape):
        best = 0.
        for a in range(max(i-1, 0), min(i+2, shape[0])):
            for b in range(max(j-1, 0), min(j+2, shape[1])):
                steps = np.hypot(axes[0][a]-axes[0][i], axes[1][b]-axes[1][j])
                if steps > 0.:
                    descent = (values[i, j]-values[a, b])/steps
                    if descent > best:
                        best, first[i*shape[1]+j] = descent, a*shape[1]+b
    root = first.copy()
    for idx in np.argsort(flat, kind="stable"):
        root[idx] = root[first[idx]]
    stats = []
    for idx, count in Counter(root.tolist()).items():
        i, j = divmod(idx, shape[1])
        x = np.array([axes[0][i], axes[1][j]])
        stats.append(dict(x=x.tolist(), value=float(values[i, j]), share=count/flat.size,
                          hit=near(x), boundary=bool(np.any((x == 0.) | (x == limits)))))
    stats.sort(key=lambda p: p["value"])
    return dict(total_roots=len(stats), true_share=sum(p["share"] for p in stats if p["hit"]),
                global_grid=stats[0], minima=stats), root.reshape(shape)


def free_profile(op, dose, reading, axes, limits):
    """A two-start local upper bound to the exact imaginary-parameter profile."""
    bound = dose*limits
    objective_4 = objective(op, "free_complex", dose, reading)
    shape = tuple(map(len, axes))
    costs = np.empty(shape)
    arrays = {name: np.empty(shape + dims) for name, dims in (
        ("imag", (2,)), ("gap_between_starts", ()), ("projected_gradient", ()), ("calls", ()),
    )}
    for i, j in np.ndindex(shape):
        real = np.array([axes[0][i], axes[1][j]])

        def value(imag):
            err, jac = objective_4(np.r_[real, imag])
            return err, jac[2:]

        attempts = [limited_descent(value, start, bound, 10) for start in (
            np.zeros(2), dose*real,
        )]
        imag, best = min(attempts, key=lambda p: p[1]["native"])
        cost, gradient = value(imag)
        costs[i, j] = cost
        arrays["imag"][i, j] = imag
        arrays["gap_between_starts"][i, j] = abs(attempts[0][1]["native"]-attempts[1][1]["native"])
        arrays["projected_gradient"][i, j] = norm(imag-np.clip(imag-gradient, 0., bound))
        arrays["calls"][i, j] = 1+sum(p[1]["calls"] for p in attempts)
    return costs, arrays


def probes(op, scale, noise):
    prediction, total, jac = op.solve(np.ones(2)*scale, jac=True)
    switched = op.solve(np.array([scale, 0.]))[0]
    a, b = scale*jac.reshape(2, -1)
    profiled = b-a*np.sum(a.conj()*b).real/max(norm(a)**2, 1e-30)
    f = op.modes[:, 0]
    intensity = np.mean(abs(total)**2, axis=1)
    incident = np.mean(abs(op.incident)**2, axis=1)
    return dict(weak_toggle_rms_over_sigma=rms(prediction-switched)/noise,
                weak_tangent_conditional_rms_over_sigma=rms(profiled)/noise,
                wall_intensity=float(np.average(intensity/incident, weights=f)),
                native_truth_power=norm(prediction)**2)


def spectrum(op, scale, betas=(("born", 0.), ("cie_beta0p5", .5),
                               ("cie_beta2", 2.), ("cie_beta8", 8.))):
    q = scale*op.modes.sum(axis=1)
    born = q[:, None]*op.green
    output = {}
    for label, beta in betas:
        operator = beta*np.eye(len(q))+op.green
        split = (q/(1+beta*q))[:, None]*operator if beta else born
        roots = eigvals(split, check_finite=False)
        minimum = svdvals(np.eye(len(q))-split, check_finite=False)[-1]
        closest = roots[np.argmin(abs(1-roots))]
        output[label] = dict(radius=float(abs(roots).max()), distance_from_1=float(abs(1-closest)),
                             closest_to_1=[float(closest.real), float(closest.imag)],
                             smallest_singular_I_minus_K=float(minimum),
                             resolvent_2norm=float(1/minimum))
    return output


def complete_stage_spectrum(stage, case):
    """Add the actual first CIE beta to runs archived before that probe was added."""
    destination = stage / "microscope" / f"{case}__full.json"
    run = json.loads(destination.read_text(encoding="utf-8"))
    if "cie_beta8" in run["spectrum"]["original_0"]:
        return
    with np.load(stage/f"public/{case}__full.npz", allow_pickle=False) as public:
        n, k, width = (public[key].item() for key in ("n", "k", "width"))
        source, rx, amplitude = (public[key] for key in ("tx_angles", "rx_xy", "incident_scale"))
    with np.load(stage/f"private/{case}.npz", allow_pickle=False) as private:
        modes = private["modes"]
    support = np.flatnonzero(modes.any(axis=1))
    base = Regions.from_stage(build_operator(n, width, k, source, rx, amplitude), modes, support)
    for key, entries in run["spectrum"].items():
        arm, string = key.rsplit("_", maxsplit=1)
        dose = float(string)
        op, scale = base, 1+1j*dose if arm == "selective" else 1.
        if arm == "full_space":
            op = Regions.from_stage(build_operator(n, width, k, source, rx, amplitude,
                                                   alpha_relative(dose)), modes, support)
        entries.update(spectrum(op, scale, (("cie_beta8", 8.),)))
    temp = destination.with_suffix(".spectrum.tmp")
    temp.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")
    temp.replace(destination)


def verify_minima(values, axes, limits, op, model_name, dose, reading, stats):
    """Refine the strongest sampled minima and one representative of each main basin."""
    main = objective(op, model_name, dose, reading)
    representatives = [*stats["minima"][:3], *sorted(stats["minima"], key=lambda p: -p["share"])[:3]]
    unique = {tuple(row["x"]): row for row in representatives}
    return [limited_descent(main, np.asarray(x), limits, 32)[1] for x in unique]


def compute(task):
    stage, case, aperture, profile = task
    started = process_time()
    with np.load(stage / f"public/{case}__{aperture}.npz", allow_pickle=False) as public:
        reading, noise = public["Y"], float(public["noise_sigma"])
        n, k, width, upper = (public[key].item() for key in ("n", "k", "width", "upper"))
        source, rx, amplitude = (public[key] for key in ("tx_angles", "rx_xy", "incident_scale"))
    with np.load(stage / f"private/{case}.npz", allow_pickle=False) as private:
        modes, mode_names = private["modes"], private["mode_names"]
        source_ids = private[f"train_{aperture}_tx"]
        recv_ids = private[f"train_{aperture}_rx"]
        clean = private["Y_clean"][np.ix_(recv_ids, source_ids)]
    limits = np.minimum(2., upper/modes.max(axis=0))
    if (modes@limits).max() > upper+1e-12:
        raise ValueError("These two modes need a coupled material plane, not simple bounds")
    support = np.flatnonzero(modes.any(axis=1))
    base = Regions.from_stage(build_operator(n, width, k, source, rx, amplitude), modes, support)
    global_op = {dose: Regions.from_stage(
        build_operator(n, width, k, source, rx, amplitude, alpha_relative(dose)), modes, support,
    ) for dose in DOSES[:-1]}
    models = {(arm, d): global_op[d] if d in global_op and arm == "full_space" else base
              for arm in ARMS[:-1] for d in DOSES}
    axes = tuple(np.linspace(0, cap, length) for cap, length in zip(limits, (61, 31), strict=True))
    coarse_axes = tuple(axis[::2] for axis in axes)
    arrays = dict(a=axes[0], b=axes[1], coarse_a=coarse_axes[0], coarse_b=coarse_axes[1],
                  seeds=SEEDS*limits, original_y=reading, clean_y=clean)
    outputs = dict(case=case, aperture=aperture, upper=upper, limits=limits.tolist(),
                   mode_names=mode_names.tolist(), static={}, probes={}, spectrum={}, trajectories=[])
    surfaces = [("original", 0.), *(("selective", d) for d in (*MILD, *DOSES[:-1])),
                *(("full_space", d) for d in DOSES[:-1])]
    direction_noise = reading-clean
    for arm, dose in surfaces:
        op = global_op[dose] if arm == "full_space" else base
        scale = 1+1j*dose if arm == "selective" else 1.
        matched_data = op.solve(np.ones(2)*scale)[0]+direction_noise
        if dose == 0.:
            arrays["matched_y_original_0"] = matched_data
        views = np.stack((reading, matched_data))
        objectives, closure = op.grid(axes, scale, views, np.square([norm(view) for view in views]))
        key = f"{arm}_{dose:g}"
        arrays[f"matched_y_{key}"] = matched_data
        for name, data, values in zip(("fixed", "matched"), views, objectives, strict=True):
            stat, labels = basin_grid(values, axes, limits)
            stat["local_rechecks"] = verify_minima(values, axes, limits, op, arm, dose, data, stat)
            outputs["static"][f"{name}_{key}"] = stat
            arrays[f"cost_{name}_{key}"] = values
            arrays[f"root_{name}_{key}"] = labels
        outputs["static"][f"schur_max_abs_{key}"] = closure
        outputs["probes"][key] = probes(op, scale, noise)
        if aperture == "full":
            outputs["spectrum"][key] = spectrum(op, scale)
        if profile and dose in DOSES[:-1] and arm == "selective":
            for label, data in zip(("fixed", "matched"), views, strict=True):
                values, details = free_profile(base, dose, data, coarse_axes, limits)
                info, labels = basin_grid(values, coarse_axes, limits)
                free_key = f"{label}_free_complex_{dose:g}"
                outputs["static"][free_key] = info
                arrays[f"cost_{free_key}"] = values
                arrays[f"root_{free_key}"] = labels
                for datum, array in details.items():
                    arrays[f"profile_{free_key}_{datum}"] = array
    for seed in SEEDS*limits:
        runs = {}
        for arm in ARMS:
            clock = process_time()
            if arm == "equal_work":
                summary = same_work_restarts(models, reading, seed, limits, runs["selective"])
            else:
                summary = continuation(models, reading, seed, limits, arm)
            summary["cpu_s"] = process_time()-clock
            runs[arm] = summary
        outputs["trajectories"].append(dict(seed=seed.tolist(), **runs))
    outputs["hits"] = {arm: sum(row[arm]["hit"] for row in outputs["trajectories"]) for arm in ARMS}
    outputs["cpu_s"] = process_time()-started
    dest = stage / "microscope" / f"{case}__{aperture}"
    np.savez_compressed(dest.with_suffix(".npz"), **arrays)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(outputs, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")
    temp.replace(dest.with_suffix(".json"))
    return case, aperture, outputs["hits"], outputs["cpu_s"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case", action="append")
    parser.add_argument("--aperture", choices=("full", "half"), action="append")
    parser.add_argument("--no-free-profile", action="store_true")
    parser.add_argument("--complete-stage-spectrum", action="store_true")
    args = parser.parse_args()
    directory = args.stage / "microscope"
    directory.mkdir(exist_ok=True)
    observations = json.loads((args.stage/"manifest.json").read_text(encoding="utf-8"))["observations"]
    if args.complete_stage_spectrum:
        for obs in observations:
            if obs["aperture"] == "full" and (not args.case or obs["case"] in args.case):
                complete_stage_spectrum(args.stage, obs["case"])
        raise SystemExit()
    tasks = [
        (args.stage, obs["case"], obs["aperture"], not args.no_free_profile) for obs in observations
        if (not args.case or obs["case"] in args.case)
        and (not args.aperture or obs["aperture"] in args.aperture)
        and not (directory/f"{obs['observation_id']}.json").exists()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(compute, tasks):
            print(*result, flush=True)
