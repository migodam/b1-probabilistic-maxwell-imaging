"""Offline independent 96² audit of frozen Phase 1B paid-prefix candidates."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
ARCHIVED = STUDY.parent / "tm_scattering_pathology_20261202"
sys.path.insert(0, str(ARCHIVED))
from fine import FineTM
from specimens import PROBE, VIEWS

FROZEN_VIEWS = ("austria__half", "closed_shell__full", "weak_dual__full", "open_cavity__half")
ARMS = ("native", "feedback8", "cgls8", "full_ls")
STEPS = np.arange(0, 61, 10)
FIT = "coarse_online_physical_fit"


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(residual, reference):
    denominator = np.linalg.norm(reference)
    if denominator == 0:
        if np.linalg.norm(residual) == 0:
            return 0.
        raise ValueError("Nonzero residual over an identically zero reference.")
    return float(np.linalg.norm(residual) / denominator)


def read_trace(path):
    with np.load(path, allow_pickle=False) as data:
        out = {key: data[key] for key in ("iteration", "paid_wall", "physical_fit", "chi")}
    if not np.array_equal(out["iteration"], STEPS):
        raise ValueError(f"Unexpected checkpoints {out['iteration']}")
    count = len(STEPS)
    if out["chi"].shape != (count, 1024) or any(
        out[key].shape != STEPS.shape for key in ("paid_wall", "physical_fit")
    ):
        raise ValueError("Unexpected trace dimensions.")
    paid = out["paid_wall"]
    valid_paid = paid[np.isfinite(paid)]
    if np.any(valid_paid < 0.) or np.any(np.diff(valid_paid) < 0.):
        raise ValueError("Invalid or nonmonotone paid wall clock.")
    return out


def wait_for_view(view, online, deadline):
    while True:
        traces, failures, hashes = {}, {}, {}
        for arm in ARMS:
            path = online / f"{view}--{arm}.npz"
            try:
                traces[arm] = read_trace(path)
                hashes[arm] = sha_file(path)
            except (OSError, BadZipFile, ValueError, KeyError) as exc:
                failures[arm] = f"{type(exc).__name__}: {exc}"
        if not failures or time.monotonic() >= deadline:
            return traces, failures, hashes
        time.sleep(2.)


def candidate_rows(view, traces, failures):
    complete = all(arm in traces and np.isfinite(traces[arm]["paid_wall"][-1]) for arm in ARMS)
    budget = min(float(traces[arm]["paid_wall"][-1]) for arm in ARMS) if complete else None
    for arm in ARMS:
        for policy in ("paid", "last60"):
            base = dict(view=view, arm=arm, policy=policy, paid_budget_s=budget)
            if arm not in traces:
                yield {**base, "status": "missing_trace", "failure": failures[arm]}, None
                continue
            trace = traces[arm]
            index = len(STEPS) - 1
            if policy == "paid":
                if budget is None:
                    yield {**base, "status": "missing_common_budget", "failure": "Terminal paid clocks unavailable."}, None
                    continue
                fit, paid = trace["physical_fit"], trace["paid_wall"]
                eligible = np.flatnonzero(np.isfinite(fit) & np.isfinite(paid) & (paid <= budget))
                if not len(eligible):
                    yield {**base, "status": "no_paid_candidate", "failure": "No finite physical audit in paid prefix."}, None
                    continue
                # Iteration order is increasing. Argmin keeps the first tied score.
                index = eligible[np.argmin(fit[eligible])]
            fit = trace["physical_fit"][index]
            paid = trace["paid_wall"][index]
            chi = trace["chi"][index]
            record = {**base, "iteration": int(STEPS[index]), FIT: float(fit) if np.isfinite(fit) else None,
                      "paid_wall_s": float(paid) if np.isfinite(paid) else None}
            bound_tol = 16 * np.finfo(float).eps * 6.
            violation = float(max(0., -chi.min(), chi.max() - 6.))
            if not np.all(np.isfinite(chi)) or violation > bound_tol:
                yield {**record, "status": "invalid_candidate", "failure": "Candidate outside finite χ∈[0,6] at its roundoff allowance."}, None
                continue
            yield dict(record, coarse_box_violation=violation), chi


def load_scoring_refs(view):
    case, aperture = view.split("__")
    public_path = ARCHIVED / "data" / "public" / f"{view}.npz"
    private_path = ARCHIVED / "data" / "private" / f"{case}.npz"
    with np.load(public_path, allow_pickle=False) as data:
        observed, tx, rx = (data[key] for key in ("Y", "tx_angles", "rx_xy"))
        width, k = float(data["width"]), float(data["k"])
        assert int(data["n"]) == 32 and str(data["observation_id"]) == view
        sigma = float(data["noise_sigma"])
    with np.load(private_path, allow_pickle=False) as data:
        clean, tx_all, rx_all = (data[key] for key in ("Y_clean", "source_angles", "receivers_xy"))
    fit_rx, fit_tx = VIEWS[aperture]
    hold_rx, hold_tx = PROBE
    assert np.array_equal(rx, rx_all[fit_rx]) and np.array_equal(tx, tx_all[fit_tx])
    assert np.all(np.min(np.linalg.norm(rx[:, None] - rx_all[hold_rx], axis=2), axis=0) > 1e-8)
    assert np.all(np.min(np.abs(tx[:, None] - tx_all[hold_tx]), axis=0) > 1e-8)
    fit_clean = clean[fit_rx, fit_tx]
    heldout = clean[hold_rx, hold_tx]
    assert observed.shape == fit_clean.shape and heldout.shape == (16, 8)
    return dict(
        observed=observed, fit_clean=fit_clean, heldout=heldout, sigma=sigma,
        tx=np.r_[tx, tx_all[hold_tx]], rx=np.r_[rx, rx_all[hold_rx]], width=width, k=k,
        paths=[public_path, private_path],
        fit_indices=(np.arange(48)[fit_rx].tolist(), np.arange(24)[fit_tx].tolist()),
        hold_indices=(np.arange(48)[hold_rx].tolist(), np.arange(24)[hold_tx].tolist()),
    )


def solve_candidate(engine, chi, refs):
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    material = np.repeat(np.repeat(chi.reshape(32, 32), 3, axis=0), 3, axis=1).ravel()
    try:
        solution = engine.solve(material)
        ny, nx = refs["observed"].shape
        fit, heldout = solution["Y"][:ny, :nx], solution["Y"][ny:, nx:]
        mismatch = solution["J"] - material[:, None] * solution["U"]
        raw_fit = fit - refs["observed"]
        metrics = dict(
            status="ok", fine_fit_relative_error=relative(raw_fit, refs["observed"]),
            fine_fit_clean_relative_error=relative(fit - refs["fit_clean"], refs["fit_clean"]),
            fine_fit_noise_rms=float(np.linalg.norm(raw_fit) / np.sqrt(fit.size) / refs["sigma"]),
            fine_heldout_relative_error=relative(heldout - refs["heldout"], refs["heldout"]),
            fine_state_per_current=relative(mismatch, solution["J"]),
            fine_state_per_incident_rhs=relative(mismatch, material[:, None] * engine.incident),
            fine_solver_max_relative_residual=solution["max_relative_residual"],
            fine_gmres_iterations_fit=solution["gmres_iterations"][:nx],
            fine_gmres_iterations_hold=solution["gmres_iterations"][nx:],
        )
        return metrics, {"predicted_fit": fit, "predicted_heldout": heldout}, (
            solution["wall_s"], solution["cpu_s"],
        )
    except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return dict(status="fine_failure", failure=f"{type(exc).__name__}: {exc}"), {}, (
            time.perf_counter() - start_wall, time.process_time() - start_cpu,
        )


def process_group(views, online, output, deadline):
    # Full/half share exact geometry inside an aperture. Cache only its forward engine.
    engine, signature = None, None
    for view in views:
        traces, failures, hashes = wait_for_view(view, online, deadline)
        selected = list(candidate_rows(view, traces, failures))
        print(f"{view} selection ready: {sum(chi is not None for _, chi in selected)}/8", flush=True)
        refs = load_scoring_refs(view)
        signature_view = (refs["width"], refs["k"], digest(refs["tx"]), digest(refs["rx"]))
        built = any(chi is not None for _, chi in selected) and signature != signature_view
        if built:
            engine = FineTM(96, refs["width"], refs["k"], refs["tx"], refs["rx"])
            signature = signature_view
        predictions = {key: refs[key] for key in ("observed", "fit_clean", "heldout", "tx", "rx")}
        rows, cache = [], {}
        for row, chi in selected:
            if chi is None:
                rows.append(row)
                continue
            tag = f"{row['arm']}__{row['policy']}"
            key = digest(chi)
            if key not in cache:
                cache[key] = (*solve_candidate(engine, chi, refs), tag)
            metrics, fields, cost, owner = cache[key]
            row.update(
                **metrics, candidate_sha256=key, reused_from=None if tag == owner else owner,
                fine_wall_s=cost[0] if tag == owner else 0., fine_cpu_s=cost[1] if tag == owner else 0.,
            )
            predictions[f"{tag}__chi"] = chi
            for field, values in fields.items():
                predictions[f"{tag}__{field}"] = values
            rows.append(row)
            print(f"{view} {tag} #{row['iteration']}: {row['status']} ({row['fine_wall_s']:.2f} s)", flush=True)
        np.savez_compressed(output / f"{view}--predictions.npz", **predictions)
        meta = dict(
            view=view, inputs_sha256=hashes, archived_inputs_sha256={p.name: sha_file(p) for p in refs["paths"]},
            fit_indices=refs["fit_indices"], hold_indices=refs["hold_indices"],
            setup_wall_s=engine.setup_wall_s if built else 0., setup_cpu_s=engine.setup_cpu_s if built else 0.,
            rows=rows,
        )
        (output / f"{view}--audit.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return views


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--online", type=Path, default=STUDY / "results" / "online")
    cli.add_argument("--output", type=Path, default=ROOT)
    cli.add_argument("--wait-seconds", type=float, default=600.)
    cli.add_argument("--workers", type=int, default=2, choices=[1, 2])
    cli.add_argument("--views", choices=FROZEN_VIEWS, nargs="+", default=FROZEN_VIEWS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    deadline = time.monotonic() + args.wait_seconds
    selected_groups = [tuple(view for view in args.views if view.endswith(aperture)) for aperture in ("__half", "__full")]
    groups = [views for views in selected_groups if views]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(groups))) as pool:
        futures = [pool.submit(process_group, views, args.online, args.output, deadline) for views in groups]
        for future in as_completed(futures):
            print(f"Completed {future.result()}", flush=True)
    views = [json.loads((args.output / f"{view}--audit.json").read_text()) for view in args.views]
    rows = [row for entry in views for row in entry["rows"]]
    status = {state: sum(row["status"] == state for row in rows) for state in sorted({row["status"] for row in rows})}
    payload = dict(
        wall_seconds=time.perf_counter() - start,
        statuses=status,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform()),
        source_sha256={str(name.relative_to(STUDY.parent)): sha_file(name) for name in (ARCHIVED / "fine.py", ARCHIVED / "physics.py", ARCHIVED / "specimens.py", Path(__file__).resolve())},
        views=views,
    )
    (args.output / "RESULTS.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "RESULTS.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(status), flush=True)
    return 0 if len(rows) == status.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
