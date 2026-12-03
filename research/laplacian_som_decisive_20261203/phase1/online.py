"""Paired online CIE interventions with audited same-device budget prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr, solve_triangular

from linear import Geometry, FullLS, adjoint, cgls, material_readout, norm, relative
from mechanism import OUT, archived, path, state_parts, truth_and_ports, write_csv
import baselines
from physics import CoarseTM
from specimens import CASES, PROBE, VIEWS

ARMS = ("native", "feedback8", "cgls8", "full_ls")
ABLATIONS = ("schur_exact", "no_feedback", "no_source")
OUTPUT = OUT / "online"


def weak_project(visible, value):
    return value - visible @ (adjoint(visible) @ value)


def exact_current(model, geometry, y, chi, beta, ratio):
    """Solve the constrained LS exactly with a state LU and small receiver systems."""
    vp = geometry.visible
    mult_inverse = (1. + beta * chi) / beta
    nsrc = y.shape[1]
    field, response = np.hsplit(model.solve(
        chi, np.column_stack((model.incident, vp.conj(), model.port.T))), [nsrc])
    transformed = response.T * mult_inverse
    constraint, ports = np.vsplit(transformed, [vp.shape[1]])
    jp = chi[:, None] * field
    q, r = qr(adjoint(constraint), mode="economic", check_finite=False)
    h = adjoint(vp) @ (geometry.offset - jp)
    u0 = q @ solve_triangular(adjoint(r), h, lower=True, check_finite=False)
    free = ports - (ports @ q) @ adjoint(q)
    covariance = free @ adjoint(free)
    target = y - model.port @ jp - ports @ u0
    for source, lam in enumerate(ratio):
        mat = covariance.copy()
        mat.flat[::len(mat)+1] += 1. / lam
        weight = cho_solve(cho_factor(mat, lower=True, check_finite=False), target[:, source], check_finite=False)
        u0[:, source] += adjoint(free) @ weight
    return jp + model.solve(chi, mult_inverse[:, None] * u0, transpose=True)


def finite_current(model, geometry, y, current, chi, beta, ratio, coarse):
    """One capped update sharing the original residual and FFT/adjoint actions."""
    value = chi[:, None]
    multiplier = beta / (1. + beta * value)
    source_weight = np.sqrt(ratio)
    contrast = geometry.visible
    s = model.port
    sh = adjoint(s)
    r = (multiplier * (value * (model.incident + model.G(current)) - current),
         (y - s @ current) * source_weight)

    def apply(v):
        return multiplier * (v - value * model.G(v)), (s @ v) * source_weight

    def transpose(state, ports):
        w = multiplier * state
        g = w - model.GH(value * w) + sh @ (ports * source_weight)
        return weak_project(contrast, g)

    blocks = [(8, None)]
    if coarse is not None:
        ah = adjoint(coarse)

        def coarse_part(v):
            return coarse @ (ah @ v)

        def fine_part(v):
            return v - coarse_part(v)

        blocks = [(2, coarse_part), (2, fine_part)] * 2
    change, cost = cgls((apply, transpose), r, blocks)
    return current + change, cost


def objective(model, chi, current, field, y, beta, wd, ws):
    residual = current - chi[:, None] * field
    residual *= beta / (1 + beta * chi[:, None])
    return float(.5 * (np.sum(abs(residual)**2, axis=0) @ wd +
                       np.sum(abs(model.port @ current - y)**2, axis=0) @ ws))


def experiment(view, arm, steps, stride, model, y):
    wall0, cpu0 = perf_counter(), process_time()
    grid = list(range(0, steps + 1, stride))
    if grid[-1] != steps:
        grid.append(steps)
    if arm == "native":
        baselines.CHECKPOINTS = tuple(grid[1:])
        result = baselines.run_method(model, y, "cie_hard", steps=steps)
        # The exact original precompute independently constructs Jd. The extra
        # decomposition here only restores the step-zero checkpoint, offline.
        y0 = result["profile"]["cie_offset"]
        currents = [y0] + [result["checkpoints"][i]["J"] for i in grid[1:]]
        return dict(iteration=np.array(grid), chi=result["chi"][grid], joint_current=np.array(currents),
                    chi_all=result["chi"], joint_objective=result["native_objective"][grid],
                    iteration_cpu=result["cpu_seconds"][grid],
                    iteration_wall=result["wall_seconds"][grid],
                    native_coefficient_delta=result["coefficient_delta"],
                    d_calls=np.asarray(grid), dh_calls=np.asarray(grid),
                    state_factorizations=np.zeros(len(grid), int), state_rhs=np.zeros(len(grid), int),
                    extra_g_calls=np.asarray([1 if step == 0 else 2 if step <= 50 else 3 for step in grid]),
                    status=np.array("fixed_updates"))
    needs_basis = arm == "feedback8" or arm in ABLATIONS
    geometry = Geometry(model, y, complete=needs_basis)
    wd = 1. / np.sum(abs(model.incident)**2, axis=0)
    ws = 1. / np.sum(abs(y)**2, axis=0)
    ratio = ws / wd
    chi = np.zeros(model.size)
    current = geometry.offset
    records = []
    trajectory = [chi.copy()]
    coarse = None
    last_corner = 0
    d_count, dh_count, g_count = 0, 0, 0
    for i in range(steps + 1):
        _, corner, beta = next((row for row in baselines.FOURIER_SCHEDULE if max(1, i) <= row[0]),
                               baselines.FOURIER_SCHEDULE[-1])
        if i:
            if arm == "full_ls":
                current = exact_current(model, geometry, y, chi, beta, ratio)
                g_count += 1
            elif arm in ABLATIONS:
                coordinates, rank = geometry.native(corner)
                a, rhs, state_mult, _, _ = state_parts(model, geometry, chi, y, beta)
                problem = FullLS((a @ coordinates) * state_mult, model.port @ coordinates,
                                 rhs * state_mult, y - model.port @ geometry.offset, ratio)
                split, _ = problem.split(rank)
                method = {"schur_exact": "A3", "no_feedback": "A4_no_feedback", "no_source": "A4_no_source"}[arm]
                current = geometry.offset + coordinates @ split[method]
            else:
                if arm == "feedback8" and corner != last_corner:
                    coordinates, rank = geometry.native(corner)
                    coarse = np.ascontiguousarray(coordinates[:, :rank])
                    last_corner = corner
                current, (d, dh) = finite_current(model, geometry, y, current, chi, beta, ratio, coarse)
                d_count += d
                dh_count += dh
                g_count += 1
        field = model.incident + model.G(current)
        g_count += 1
        if i:
            chi = material_readout(chi, current, field, beta, wd, baselines.CHI_MAX)
            trajectory.append(chi.copy())
        if i in grid:
            obj = objective(model, chi, current, field, y, beta, wd, ws)
            records.append((i, chi.copy(), current.copy(), obj, process_time()-cpu0, perf_counter()-wall0,
                            d_count, dh_count, model.state_factorizations, model.state_rhs, g_count))
    keys = ("iteration", "chi", "joint_current", "joint_objective", "iteration_cpu", "iteration_wall",
            "d_calls", "dh_calls", "state_factorizations", "state_rhs", "extra_g_calls")
    result = {key: np.asarray(value) for key, value in zip(keys, zip(*records))}
    result.update(chi_all=np.array(trajectory), status=np.array("fixed_updates"))
    return result


def pay_training_audits(result, model, y):
    predictions, fit, raw_state, cie_state, joint_fit = [], [], [], [], []
    wall0, cpu0 = perf_counter(), process_time()
    audit_wall, audit_cpu = [], []
    for i, chi, jc in zip(result["iteration"], result["chi"], result["joint_current"], strict=True):
        pf, j, e = model.forward(chi)
        predictions.append(pf)
        fit.append(relative(pf - y, y))
        u = model.incident + model.G(jc)
        state = jc - chi[:, None] * u
        raw_state.append(relative(state, jc))
        beta = next((row[2] for row in baselines.FOURIER_SCHEDULE if i <= row[0]),
                    baselines.FOURIER_SCHEDULE[-1][2])
        cie_state.append(relative(state * (beta / (1. + beta * chi[:, None])), jc))
        joint_fit.append(relative(model.port @ jc - y, y))
        audit_wall.append(perf_counter() - wall0)
        audit_cpu.append(process_time() - cpu0)
    result.update(physical_y=np.array(predictions), physical_fit=np.array(fit),
                  joint_fit=np.array(joint_fit), untransformed_state=np.array(raw_state),
                  cie_state=np.array(cie_state), audit_wall=np.asarray(audit_wall), audit_cpu=np.asarray(audit_cpu),
                  paid_wall=result["iteration_wall"] + np.asarray(audit_wall),
                  paid_cpu=result["iteration_cpu"] + np.asarray(audit_cpu),
                  audit_factorizations=model.state_factorizations, audit_state_rhs=model.state_rhs)
    return result


def run_view(view, steps, stride, arms, out):
    model, y, _ = archived(view)
    for arm in arms:
        # Geometry and raw Green discretization are common inputs. No cross-arm
        # reuse of factorized material from the previous solver or its audit.
        model._factor_chi = None
        model.state_rhs = model.state_factorizations = 0
        results = experiment(view, arm, steps, stride, model, y)
        model._factor_chi = None
        model.state_rhs = model.state_factorizations = 0
        paid = pay_training_audits(results, model, y)
        target = out / f"{view}--{arm}.npz"
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **paid)
        temporary.replace(target)
        print(f"{view} {arm} n={steps} paid wall={paid['paid_wall'][-1]:.3f} "
              f"forward residual={paid['physical_fit'][-1]:.4f}", flush=True)


def select(archive, metric, horizon):
    times = archive[metric]
    indices = np.flatnonzero(times <= horizon + 1e-12)
    if not len(indices):
        return None
    return int(indices[np.argmin(archive["physical_fit"][indices])])


def image_metrics(chi, truth):
    support = truth > 0
    mask = chi >= .5
    true_mask = truth >= .5
    union = mask | true_mask
    return dict(material_l2=relative(chi - truth, truth),
                target_l2=relative(chi[support] - truth[support], truth[support]),
                background_rmse=float(np.sqrt(np.mean(chi[~support]**2))),
                peak_error=float(chi.max() - truth.max()),
                peak_absolute_error=float(abs(chi.max() - truth.max())),
                iou=float(np.count_nonzero(mask & true_mask) / max(1, np.count_nonzero(union))))


def score(views, arms, out, steps):
    rows = []
    for view in views:
        object_id, aperture = view.split("__")
        truth, clean, _ = truth_and_ports(object_id, 32)
        with np.load(path("private", object_id)) as private:
            held = CoarseTM(32, 3.2, 2*np.pi, private["source_angles"][PROBE[1]], private["receivers_xy"][PROBE[0]])
        horizons = {}
        archives = {method: np.load(out / f"{view}--{method}.npz") for method in arms}
        try:
            for clock in ("paid_wall", "paid_cpu"):
                horizons[clock] = min(float(record[clock][-1]) for record in archives.values())
                horizons[clock + "_iterative"] = min(float(archives[a][clock][-1]) for a in ("feedback8", "cgls8"))
            for method, record in archives.items():
                fixed = len(record["iteration"]) - 1
                choices = {f"fixed{steps}": fixed,
                           f"best{steps}": int(np.argmin(record["physical_fit"])),
                           "common_wall": select(record, "paid_wall", horizons["paid_wall"]),
                           "common_cpu": select(record, "paid_cpu", horizons["paid_cpu"]),
                           "iterative_wall": select(record, "paid_wall", horizons["paid_wall_iterative"]),
                           "iterative_cpu": select(record, "paid_cpu", horizons["paid_cpu_iterative"])}
                for index, chi in enumerate(record["chi"]):
                    image = image_metrics(chi, truth)
                    h = held.forward(chi)[0]
                    for policy, pick in {"trace": index, **choices}.items():
                        if pick != index:
                            continue
                        rows.append(dict(observation=view, object=object_id, aperture=aperture,
                                         arm=method, policy=policy, iteration=record["iteration"][index],
                                         paid_wall=record["paid_wall"][index], paid_cpu=record["paid_cpu"][index],
                                         audit_wall=record["audit_wall"][index], audit_cpu=record["audit_cpu"][index],
                                         physical_fit=record["physical_fit"][index],
                                         clean_training_rel=relative(record["physical_y"][index] - clean[VIEWS[aperture]],
                                                                     clean[VIEWS[aperture]]),
                                         held_out_rel=relative(h - clean[PROBE], clean[PROBE]),
                                         joint_fit=record["joint_fit"][index],
                                         joint_objective=record["joint_objective"][index],
                                         untransformed_state=record["untransformed_state"][index],
                                         cie_state=record["cie_state"][index], d_calls=record["d_calls"][index],
                                         dh_calls=record["dh_calls"][index],
                                         extra_g_calls=record["extra_g_calls"][index],
                                         state_factorizations=record["state_factorizations"][index],
                                         state_rhs=record["state_rhs"][index],
                                         success=bool(image["material_l2"] <= .50 and image["iou"] >= .70), **image))
        finally:
            for record in archives.values():
                record.close()
    filename = "ONLINE_SCORED.csv" if steps == 60 else f"ONLINE_{steps}_SCORED.csv"
    write_csv(OUT / filename, rows)


def ablation_scores(out, views):
    rows = []
    for view in views:
        truth, _, _ = truth_and_ports(view.split("__")[0], 32)
        with np.load(out / f"{view}--full_ls.npz") as ref:
            baseline = ref["chi_all"]
        for arm in ("full_ls", *ABLATIONS):
            with np.load(out / f"{view}--{arm}.npz") as data:
                trajectory = data["chi_all"]
                divergence = [relative(chi - a, a) if k else norm(chi - a)
                              for k, (chi, a) in enumerate(zip(trajectory, baseline, strict=True))]
                rows.append(dict(observation=view, arm=arm, steps=len(divergence)-1,
                                 endpoint_delta_full=divergence[-1], max_delta_full=max(divergence),
                                 physical_fit=data["physical_fit"][-1], paid_wall=data["paid_wall"][-1],
                                 paid_cpu=data["paid_cpu"][-1], **image_metrics(trajectory[-1], truth)))
    write_csv(OUT / "ONLINE_ABLATIONS.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ablations", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    wall = perf_counter()
    if args.smoke:
        out, views, steps, arms = OUT / "online_smoke", ["austria__half"], 3, ARMS
    elif args.ablations:
        out = OUT / "online_ablations"
        views, steps, arms = ["austria__half", "closed_shell__full"], 12, ("full_ls", *ABLATIONS)
    else:
        steps, arms = args.steps, ARMS
        out = OUTPUT if steps == 60 else OUT / f"online_{steps}"
        views = [f"{case}__{view}" for case in CASES for view in VIEWS]
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scheduled = []
        for i, view in enumerate(views):
            rotation = i % len(arms)
            order = arms[rotation:] + arms[:rotation]
            scheduled.append((view, pool.submit(run_view, view, steps, args.stride, order, out)))
        failures = []
        for view, future in scheduled:
            try:
                future.result()
            except Exception as exc:
                failures.append({"view": view, "error": repr(exc)})
                print(f"{view} failed: {exc!r}", flush=True)
    (out / "completion.json").write_text(json.dumps(dict(wall_seconds=perf_counter()-wall,
        views=len(views), arms=arms, steps=steps, workers=args.workers, failures=failures), indent=2))
    if failures:
        raise SystemExit(1)
    if args.ablations:
        ablation_scores(out, views)
    elif not args.smoke:
        score(views, arms, out, steps)


if __name__ == "__main__":
    main()
