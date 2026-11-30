"""Solve at the original physical frequency and seal predictions without held target data."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import traceback

from common import ARMS, HERE, LAYOUTS, SPLITS, json_write, legacy_la, load, np, receiver_operator, save
from invert import CPUClock

ENDPOINTS = ("raw", "light")
CALIBRATION_FORMS = ("multipole", "cylindrical")
STATE_RESIDUAL_TOL = 2e-6


def predict_case(out, case, files, views):
    case_cpu, case_wall = time.process_time(), time.perf_counter()
    geometry = load(out/"evaluation_geometry"/f"{case['case']}.npz")
    receiver = receiver_operator(geometry)
    setup_cpu = time.process_time()-case_cpu
    shape = geometry["E"].shape
    e = np.column_stack((geometry["E"], geometry["E_cylindrical"]))
    shared = dict(geometry, E=e, S=receiver)
    masks = {s: geometry[s] for s in SPLITS}
    used = np.logical_or.reduce(list(masks.values()))
    cache = []
    committed = []
    for name in files:
        current_run = load(out/"runs"/name)
        rows = {}
        arrays = {**masks, "source_ids": geometry["source_ids"], "receiver_ids": geometry["receiver_ids"]}
        for view in views:
            if f"m_{view}" not in current_run:
                rows[view] = dict(status="NO_AUDITED_MATERIAL")
                continue
            material = current_run[f"m_{view}"]
            previous = next(((field, receipt) for m, field, receipt in cache if np.array_equal(material, m)), None)
            if previous is not None:
                field, receipt = previous
                receipt = dict(receipt, reused_deterministic_solve=True)
            else:
                solve_clock = CPUClock(60.)
                try:
                    model = legacy_la.PaperModel(shared, case, solve_clock)
                    state = model.state(material)
                    bound = np.maximum(np.linalg.norm(material[:, None]*e, axis=0), 1e-300)
                    defect = np.linalg.norm(state["j"]-material[:, None]*state["Q"], axis=0)/bound
                    if np.max(defect) > STATE_RESIDUAL_TOL or not np.isfinite(defect).all():
                        raise FloatingPointError(f"physical VIE relative residual maximum {np.max(defect):.8g}")
                    scatter = receiver @ state["j"]
                    if not np.isfinite(scatter).all():
                        raise FloatingPointError("nonfinite Maxwell port prediction")
                    field = [np.where(used, u, 0) for u in np.split(scatter, 2, axis=1)]
                    receipt = dict(status="PREDICTED", spent=solve_clock.costs(),
                                   maximum_state_relative_defect=float(np.max(defect)),
                                   reused_deterministic_solve=False)
                    cache.append((material, field, receipt))
                except legacy_la.TimeLimit:
                    field, receipt = None, dict(status="TIME_LIMIT", spent=solve_clock.costs())
                except Exception:
                    field, receipt = None, dict(status="FAILED", spent=solve_clock.costs(),
                                                traceback=traceback.format_exc())
            rows[view] = receipt
            if field is not None:
                for calibration, prediction in zip(CALIBRATION_FORMS, field, strict=True):
                    assert prediction.shape == (len(receiver), shape[1])
                    arrays[f"{calibration}_{view}"] = prediction
        arrays["receipt"] = json.dumps(rows, allow_nan=False)
        target = out/"predictions"/name
        save(target, **arrays)
        committed.append((name, dict(bytes=target.stat().st_size, rows=rows)))
    return committed, dict(total_CPU=time.process_time()-case_cpu,
                           total_wall=time.perf_counter()-case_wall, setup_CPU=setup_cpu)


def main():
    cli = ArgumentParser()
    cli.add_argument("--out", type=type(HERE), default=HERE)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    out = args.out
    clock = time.perf_counter()
    runs = json.loads((out/"RUN_SEAL.json").read_text())
    cases = json.loads((out/"CASES_AND_MASKS.json").read_text())
    (out/"predictions").mkdir(exist_ok=True)
    expected = {f"{c['case']}__{layout}__{arm}.npz"
                for c in cases for layout in LAYOUTS for arm in ARMS}
    assert set(runs["entries"]) == expected
    assert all((out/"runs"/name).stat().st_size == stamp["bytes"]
               for name, stamp in runs["entries"].items())
    views = runs.get("endpoint_labels",ENDPOINTS)
    sealed = {}
    costs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(predict_case, out, c, sorted(n for n in expected if n.startswith(c["case"]+"__")), views): c
                   for c in cases}
        for done in as_completed(pending):
            entries, cost = done.result()
            sealed.update(entries)
            case_name = pending[done]["case"]
            costs[case_name] = cost
            print("predicted", len(sealed), case_name, flush=True)
    assert set(sealed) == expected
    json_write(out/"PREDICTION_SEAL.json", dict(complete=True, workers=args.workers,
                                               wall_seconds=time.perf_counter()-clock,
                                               full_CPU_seconds=sum(c["total_CPU"] for c in costs.values()),
                                               case_costs=costs, endpoint_labels=views, entries=sealed))


if __name__ == "__main__":
    main()
