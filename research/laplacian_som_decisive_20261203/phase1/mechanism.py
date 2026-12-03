"""Run frozen dark-state and full-residual counterfactuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from linear import (SOURCE, Geometry, FullLS, adjoint, coordinate_steps, dark_schur,
                    material_readout, norm, reduced_gradient, relative)
from physics import CoarseTM
from specimens import CASES, VIEWS

OUT = Path(__file__).resolve().parents[1] / "results"
SCANS = ((.05, .10, .20, .40, .60, .80))
SNAPS = (1, 10, 50, 200)


def path(category, key):
    return SOURCE / "data" / category / f"{key}.npz"


def archived(view, side=None):
    with np.load(path("public", view)) as data:
        configuration = int(data["n"]) if side is None else side
        model = CoarseTM(configuration, float(data["width"]), float(data["k"]),
                         data["tx_angles"], data["rx_xy"])
        model.noise_relative = float(data["noise_relative"])
        sigma = float(data["noise_sigma"])
        y = data["Y"]
    return model, y, sigma


def truth_and_ports(object_id, side):
    with np.load(path("private", object_id)) as data:
        fine = data["chi_fine"]
        block = fine.shape[0] // side
        truth = fine.reshape(side, block, side, block).mean(axis=(1, 3)).ravel()
        return truth, data["Y_clean"], data["standardized_noise_full"]


def write_csv(destination, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def state_parts(model, geometry, chi, y, beta):
    a = -chi[:, None] * model.dense_green
    a.flat[::len(chi) + 1] += 1
    raw_rhs = chi[:, None] * model.incident - a @ geometry.offset
    state_mult = 1. if beta is None else beta / (1. + beta * chi[:, None])
    weights = 1. / np.sum(abs(model.incident)**2, axis=0)
    data_weight = 1. / np.sum(abs(y)**2, axis=0)
    return a, raw_rhs, state_mult, weights, data_weight


def current_metrics(model, y, geometry, coordinates, truth, chi, weights, data_weight,
                    beta, limit, coarse, solutions, audit, native_j):
    oracle = solutions["A0"]
    j0 = geometry.offset + coordinates @ oracle
    u0 = model.incident + model.G(j0)
    update0 = material_readout(chi, j0, u0, beta, weights, limit)
    reference_gradient = reduced_gradient(chi, j0, u0, beta, weights)
    results = []
    for method, z in solutions.items():
        jc = native_j if method == "native_PR" else geometry.offset + coordinates @ z
        u = model.incident + model.G(jc)
        c = material_readout(chi, jc, u, beta, weights, limit)
        gradient = reduced_gradient(chi, jc, u, beta, weights)
        raw = jc - chi[:, None] * u
        transformed = raw * (beta / (1. + beta * chi[:, None]))
        port_error = model.port @ jc - y
        inner = np.vdot(reference_gradient, gradient).real
        gradient_scale = norm(reference_gradient) * norm(gradient)
        row = {
            "arm": method,
            "coarse_error_abs": norm(z[:coarse] - oracle[:coarse]),
            "coarse_oracle_norm": norm(oracle[:coarse]),
            "coarse_error_rel": relative(z[:coarse] - oracle[:coarse], oracle[:coarse]),
            "coarse_error_over_dark": relative(z[:coarse] - oracle[:coarse], oracle),
            "fine_error_abs": norm(z[coarse:] - oracle[coarse:]),
            "fine_oracle_norm": norm(oracle[coarse:]),
            "fine_error_rel": relative(z[coarse:] - oracle[coarse:], oracle[coarse:]),
            "current_error_rel": relative(jc - j0, j0),
            "material_step_error_abs": norm(c - update0),
            "material_step_oracle_norm": norm(update0 - chi),
            "material_step_error_rel": relative(c - update0, update0 - chi),
            "material_update_truth_l2": relative(c - truth, truth),
            "current_chi_truth_l2": relative(chi - truth, truth),
            "gradient_error_rel": relative(gradient - reference_gradient, reference_gradient),
            "gradient_angle_deg": np.degrees(np.arccos(np.clip(inner / gradient_scale, -1, 1))) if gradient_scale > 1e-22 else np.nan,
            "receive_rel": relative(port_error, y),
            "state_rel": relative(raw, jc),
            "bright_state_rel": relative(adjoint(geometry.visible) @ raw, jc),
            "weak_state_rel": relative(adjoint(coordinates) @ raw, jc),
            "cie_state_rel": relative(transformed, jc),
            "joint_objective": .5 * (energy(port_error) @ data_weight + energy(transformed) @ weights),
        }
        if audit and method in ("A0", "A1", "A5_feedback", "CGLS8", "native_PR"):
            prediction, physical_j, physical_e = model.forward(c)
            row["physical_after_material_fit"] = relative(prediction - y, y)
            row["physical_after_material_state"] = relative(physical_j - c[:, None] * physical_e, physical_j)
        results.append(row)
    return results


def energy(value):
    return np.sum(abs(value)**2, axis=0)


def reduced_fd(model, y, geom, chi, beta, coord, ls, weights, limit):
    vector = np.random.default_rng(20261203).normal(size=len(chi))
    vector = np.where(chi <= 1e-12, abs(vector), vector)
    vector = np.where(chi >= limit - 1e-12, -abs(vector), vector)
    vector /= norm(vector)

    def solve_loss(contrast):
        a, rhs, mult, state_w, port_w = state_parts(model, geom, contrast, y, beta)
        state, port, by = (mult * a) @ coord, model.port @ coord, y - model.port @ geom.offset
        response = FullLS(state, port, mult * rhs, by, port_w / state_w)
        q, z = response.oracle, response
        return .5 * (energy(z.state @ q - z.state_rhs) @ state_w + energy(z.ports @ q - z.port_rhs) @ port_w)

    j = geom.offset + coord @ ls.oracle
    gradient = reduced_gradient(chi, j, model.incident + model.G(j), beta, weights)
    analytical = float(gradient @ vector)
    base_loss = .5 * (energy(ls.state @ ls.oracle - ls.state_rhs) @ weights
                      + energy(ls.ports @ ls.oracle - ls.port_rhs) @ (weights * ls.ratio))
    h = 2e-5
    first = solve_loss(np.clip(chi + h * vector, 0., limit))
    second = solve_loss(np.clip(chi + 2*h * vector, 0., limit))
    numerical = (-3 * base_loss + 4 * first - second) / (2 * h)
    return {"reduced_fd_analytic": analytical, "reduced_fd_numerical": numerical,
            "reduced_gradient_fd_abs": abs(analytical - numerical),
            "reduced_gradient_fd_rel": abs(analytical - numerical) / max(abs(analytical), 1e-12)}


def evaluate(model, y, geom, truth, chi, beta, limit, coordinates, ranks, meta, native_j=None):
    wall0, cpu0 = perf_counter(), process_time()
    a, rhs, mult, weights, data_weight = state_parts(model, geom, chi, y, beta)
    da = a @ coordinates
    zrhs = adjoint(coordinates) @ rhs
    projected = adjoint(coordinates) @ da
    md = mult * da
    sd = model.port @ coordinates
    bd = mult * rhs
    by = y - model.port @ geom.offset
    ls = FullLS(md, sd, bd, by, data_weight / weights)
    output, diagnostics = [], []
    for rank in ranks:
        rows_start, cpu_start = perf_counter(), process_time()
        condition = meta["basis"] == "native" and meta["snapshot"] == "step50" and meta["object"] in ("austria", "closed_shell")
        methods = {
            "dark": dark_schur(projected, zrhs, rank, condition),
            "full_ls": ls.split(rank, condition),
        }
        diff = relative(methods["dark"][0]["A0"] - ls.oracle, ls.oracle)
        for equation, (solutions, diag) in methods.items():
            z = projected if equation == "dark" else md
            src = zrhs if equation == "dark" else bd
            port = None if equation == "dark" else sd
            diag["dark_vs_full_oracle_rel"] = diff
            row_base = dict(meta, beta=beta, grid=model.n, system=equation, coarse_rank=rank,
                            dark_rank=coordinates.shape[1], visible_rank=geom.rank)
            if equation == "full_ls" and condition:
                diag.update(reduced_fd(model, y, geom, chi, beta, coordinates, ls, weights, limit))
            diagnostics.append(dict(row_base, **diag))
            eq = diag["exact_equivalence_rel"]
            if np.isfinite(eq) and eq > 1e-8:
                raise RuntimeError(f"Schur consistency failure {row_base}: {eq:.3g}")
            if native_j is not None:
                solutions["native_PR"] = adjoint(coordinates) @ (native_j - geom.offset)
            compute_iterative = len(ranks) == 1 or rank == ranks[2]
            if compute_iterative:
                solutions["A5_feedback"] = coordinate_steps(z, port, src, by, ls.ratio, rank, True)
                solutions["CGLS8"] = coordinate_steps(z, port, src, by, ls.ratio, rank, False)
            audit = equation == "full_ls" and meta["basis"] == "native" and meta["snapshot"] == "step50"
            output.extend(dict(row_base, **metrics) for metrics in current_metrics(
                model, y, geom, coordinates, truth, chi, weights, data_weight,
                beta, limit, rank, solutions, audit, native_j))
        diagnostics[-2].update(rank_wall_seconds=perf_counter()-rows_start, rank_cpu_seconds=process_time()-cpu_start)
    diagnostics[-1].update(case_wall_seconds=perf_counter()-wall0, case_cpu_seconds=process_time()-cpu0)
    return output, diagnostics


def dual_basis(model, y, geom, truth, chi, beta, limit, meta, broad):
    d = geom.dark.shape[1]
    ranks = [round(d * fraction) for fraction in (SCANS if broad else (.20,))]
    for basis in ("fourier", "laplacian"):
        yield evaluate(model, y, geom, truth, chi, beta, limit, geom.sweep(basis),
                       ranks, dict(meta, basis=basis))


def historical(view):
    object_id, aperture = view.split("__")
    model, y, sigma = archived(view)
    geom = Geometry(model, y)
    chi_true, _, _ = truth_and_ports(object_id, model.n)
    meta = dict(dataset="legacy10", observation=view, object=object_id, aperture=aperture,
                noise_nominal=.10, noise_sigma=sigma, chi_true_peak=float(max(chi_true)))
    src = SOURCE / "runs"
    with np.load(src / f"{view}__cie_hard.npz") as run:
        for step in SNAPS:
            beta = run[f"cp_{step}_beta"].item()
            native = run[f"cp_{step}_J"]
            chi = run[f"cp_{step}_chi_before_material"]
            corner = 5 if step <= 50 else 8 if step <= 125 else 10
            coordinates, rank = geom.native(corner)
            details = dict(meta, snapshot=f"step{step}", basis="native", fourier_corner=corner,
                           fourier_columns=(2*corner)**2)
            yield evaluate(model, y, geom, chi_true, chi, beta, 6., coordinates, [rank], details, native)
            if step == 50 and object_id in ("weak_dual", "austria", "closed_shell", "open_cavity"):
                yield from dual_basis(model, y, geom, chi_true, chi, beta, 6., dict(meta, snapshot="step50"), False)
    if object_id in ("austria", "closed_shell"):
        with np.load(src / f"{view}__born.npz") as run:
            born = run["chi"][-1]
        for label, contrast in (("born", born), ("uniform", np.full(model.size, .5))):
            yield from dual_basis(model, y, geom, chi_true, contrast, 1., 6., dict(meta, snapshot=label), False)


def control(view, side, noise, peak):
    object_id, aperture = view.split("__")
    model, _, _ = archived(view, side)
    chi_true, clean_all, direction_all = truth_and_ports(object_id, side)
    indices = VIEWS[aperture]
    if peak is None:
        clean = clean_all[indices]
        dataset = "grid_pair"
    else:
        chi_true *= peak / max(chi_true)
        clean = model.forward(chi_true)[0]
        dataset = "contrast_pair"
    sigma = noise * np.sqrt(np.mean(abs(clean)**2))
    y = clean + sigma * direction_all[indices]
    geom = Geometry(model, y)
    meta = dict(dataset=dataset, observation=f"{view}__{side}__{int(noise*100)}pct__peak{peak}",
                object=object_id, aperture=aperture, snapshot="truth", noise_nominal=noise,
                noise_sigma=sigma, chi_true_peak=float(max(chi_true)))
    frozen = OUT / "observations"
    frozen.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(frozen / (meta["observation"] + ".npz"), Y=y, tx_angles=model.tx_angles,
                        rx_xy=model.rx_xy, k=model.k, width=model.width, n=side,
                        noise_sigma=sigma, noise_relative=noise)
    broad = (dataset == "grid_pair" and noise == .02) or (peak in (1, 5) and aperture == "full")
    yield from dual_basis(model, y, geom, chi_true, chi_true, 1., 10., meta, broad)


def task(descriptor):
    view, mode, *condition = descriptor
    records, diagnostics = [], []
    stream = historical(view) if mode == "historical" else control(view, *condition)
    for rows, aux in stream:
        records.extend(rows)
        diagnostics.extend(aux)
    name = "-".join(str(value) for value in descriptor)
    folder = OUT / "mechanism"
    write_csv(folder / (name + ".csv"), records)
    write_csv(folder / (name + "-diagnostic.csv"), diagnostics)
    print(f"{name}: {len(records)} arms, {len(diagnostics)} diagnostics", flush=True)
    return records, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--regime", choices=("full", "historical", "control"), default="full")
    args = parser.parse_args()
    (OUT / "mechanism").mkdir(parents=True, exist_ok=True)
    historical_jobs = [(f"{a}__{b}", "historical") for a, b in product(CASES, VIEWS)]
    grid_jobs = [(view, "control", n, noise, None) for view, n, noise in product(
        ("austria__full", "closed_shell__half"), (24, 32), (0., .02))]
    amplitude_jobs = [(f"closed_shell__{aperture}", "control", 24, .02, peak)
                      for aperture, peak in product(VIEWS, (1, 3, 5, 10))]
    selected = {"full": historical_jobs + grid_jobs + amplitude_jobs, "historical": historical_jobs,
                "control": grid_jobs + amplitude_jobs}[args.regime]
    if args.smoke:
        selected = [("closed_shell__half", "control", 24, 0., None)]
    failures = []
    complete = []
    t = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = [(d, pool.submit(task, d)) for d in selected]
        for description, future in work:
            try:
                complete.append(future.result())
            except Exception as exc:
                failures.append({"job": description, "reason": repr(exc)})
                print(f"{description}: {exc!r}", flush=True)
    suffix = "_smoke" if args.smoke else "" if args.regime == "full" else "_" + args.regime
    write_csv(OUT / f"MECHANISM{suffix}.csv", [row for rows, _ in complete for row in rows])
    write_csv(OUT / f"SCHUR_DIAGNOSTICS{suffix}.csv", [row for _, rows in complete for row in rows])
    (OUT / f"mechanism_run{suffix}.json").write_text(json.dumps(
        dict(wall_seconds=perf_counter()-t, jobs=len(selected), workers=args.workers, failures=failures), indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
