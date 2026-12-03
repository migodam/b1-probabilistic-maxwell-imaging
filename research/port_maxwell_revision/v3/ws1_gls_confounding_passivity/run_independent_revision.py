"""Fit and score the independent 16-port study in separate processes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ws1_common import (P04_DIR, SOLVERS, STATE_IDS, WS1_DIR, atomic_npz, dump_json, fit_initial,
                        make_coarse, read_npz, run_single_arm, score_arm, sym, w2)
from run_task_a2_independent import DATA_DIR, IND_SOLVERS, METHODS

METHODS = (*METHODS, "F2_gls_free")
SUBMISSIONS = WS1_DIR / "independent_submissions"
SCORED = WS1_DIR / "independent_scored"
SOURCE_FEEDS = {
    "new": DATA_DIR,
    "table": P04_DIR / "data",
    "table_full": P04_DIR / "data",
}
_WORKDIR = None
_FIT = None
_THREADPOOL = None


def paths(scope):
    if scope == "new":
        return SUBMISSIONS, SCORED, WS1_DIR / "independent_phantoms_results.json"
    sealed = WS1_DIR / "table_viii_matched_submissions"
    prefix = "table_viii_full_matched" if scope == "table_full" else "table_viii_matched"
    return sealed, WS1_DIR / f"{prefix}_scored", WS1_DIR / f"{prefix}_results.json"


def prepare_scope(scope):
    """Produce separated 350 MHz instrument metadata and one shared legal input."""
    source = SOURCE_FEEDS[scope]
    if scope == "table_full":
        if not (paths(scope)[0] / "common_input_at_350.npz").is_file():
            raise FileNotFoundError("The sealed common input from the two-condition comparison is required.")
        print("table_full: using the previously sealed 350 MHz common inputs", flush=True)
        return
    if scope == "new":
        from run_task_a2_independent import generate_independent_dataset
        generate_independent_dataset()
    fit = read_npz(source / "fit_observations.npz")
    known = read_npz(source / "oracle_frontend.npz")
    output = paths(scope)[0]
    output.mkdir(parents=True, exist_ok=True)
    oracle350 = {}
    for key in ("Z_b", "U_b", "link_A", "link_T", "link_D"):
        oracle350[key] = known[key][:1]
    oracle350["drift"] = known["drift"][:, :1]
    oracle350["observation_ids"] = known["observation_ids"][:, :1]
    assert np.array_equal(oracle350["observation_ids"][:, 0], fit["observation_ids"])
    atomic_npz(output / "known_instrument_at_350.npz", oracle350)
    seeds, costs = [], []
    for raw in fit["raw_obs"]:
        start = perf_counter()
        link, _ = fit_initial(fit["loads"], raw[:5])
        seeds.append(sym(link.inverse(sym(raw[6]))))
        costs.append(perf_counter()-start)
    atomic_npz(output / "common_input_at_350.npz",
               dict(latent_start=np.asarray(seeds), wall_seconds=np.asarray(costs)))
    print(f"{scope}: 350 MHz common inputs prepared ({len(seeds)} observations)", flush=True)


def jobs(scope, fit):
    if scope == "new":
        grid = [(s, m) for s in IND_SOLVERS for m in METHODS]
    else:
        grid = [(s, m) for s in SOLVERS[1:]
                for m in ("F2_fixed_gls", "F2_fixed_gls_covprop", "F2_gls_fisher")]
        if scope == "table":
            grid.insert(0, (SOLVERS[0], "F2_gls_free"))
    return [(scope, i, str(name), method, solver) for solver, method in grid
            for i, name in enumerate(fit["scenario_ids"])
            if scope != "table" or solver == SOLVERS[0] or name in ("nl04_shell", "nl05_double")]


def identity(job):
    scope, _, name, method, solver = job
    return f"{name}__{method}__{solver[:2]}__i{180 if scope=='new' else 120}"


def initialize_worker(scope):
    global _FIT, _THREADPOOL, _WORKDIR
    _THREADPOOL = threadpool_limits(limits=1)
    _WORKDIR = paths(scope)[0]
    _FIT = read_npz(SOURCE_FEEDS[scope] / "fit_observations.npz")
    w2.validate_observations(_FIT, 0)


def solve(job):
    scope, scenario, _, method, solver = job
    name = identity(job)
    meta, endpoint = _WORKDIR/f"{name}.json", _WORKDIR/f"{name}.npz"
    if meta.exists() and endpoint.exists():
        return name, "sealed", 0.
    fit = _FIT
    if method != "F1_7state":
        restricted = _FIT["raw_obs"].copy()
        restricted[:, 5] = np.nan
        fit = _FIT | {"raw_obs": restricted}
    oracle = read_npz(_WORKDIR/"known_instrument_at_350.npz") if method == "Oracle" else None
    shared = read_npz(_WORKDIR/"common_input_at_350.npz") if solver != SOLVERS[0] else None
    common_start = None if shared is None else shared["latent_start"][scenario]
    row, arrays = run_single_arm(fit, scenario, method, solver,
                                 wall_limit=90., iter_limit=180 if scope=="new" else 120,
                                 oracle_data=oracle, latent_start=common_start)
    states = tuple(range(7)) if method=="F1_7state" else w2.COMMON_STATES
    arrays["fit_used_raw"] = _FIT["raw_obs"][scenario, list(states)]
    row["consumed_state_ids"] = [STATE_IDS[k] for k in states]
    row["shared_initial_input"] = "zero material" if shared is None else "public 350 MHz five-state algebraic difference"
    if shared is not None:
        row["common_input_setup_seconds_once_per_observation"] = float(shared["wall_seconds"][scenario])
    row["online_arrays"] = str(endpoint.relative_to(WS1_DIR))
    atomic_npz(endpoint, arrays)
    dump_json(meta, row)
    return name, f"{row['status']}/{row['stop_reason']}", row["wall_seconds"]


def run_fit(scope, workers):
    fit = read_npz(SOURCE_FEEDS[scope]/"fit_observations.npz")
    planned = jobs(scope,fit)
    sealed = paths(scope)[0]
    pending = [job for job in planned
               if not all((sealed / f"{identity(job)}.{ext}").is_file() for ext in ("npz", "json"))]
    print(f"{scope}: {len(planned)-len(pending)} sealed, {len(pending)} to fit with {workers} workers",flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=(scope,)) as pool:
        futures = [pool.submit(solve, job) for job in pending]
        for k,future in enumerate(as_completed(futures),1):
            name,status,sec = future.result()
            print(f"{k}/{len(pending)} {name}: {status} {sec:.1f}s",flush=True)


def group_summary(rows):
    summary = []
    for solver,method in dict.fromkeys((r["solver"],r["method"]) for r in rows):
        selected = [r for r in rows if r["solver"]==solver and r["method"]==method]
        measures = ("material_l2_relative","support_iou","holdout_raw_increment_relative_clean",
                    "holdout_common_physics_raw_increment_relative_clean","wall_seconds","cpu_seconds")
        material_ids = dict.fromkeys(r["material_id"] for r in selected)
        per = {}
        for name in material_ids:
            d = [r for r in selected if r["material_id"]==name]
            per[name] = {key:float(np.mean([r[key] for r in d if key in r])) for key in measures
                         if any(key in r for r in d)}
        summary.append(dict(method=method, solver=solver, outcomes=len(selected), per_material=per,
                            formal_failures=sum(not r.get("scientific_gate_success",False) for r in selected),
                            stopped_on_time=sum(r["stop_reason"]=="wall_limit" for r in selected),
                            **{key:float(np.mean([x[key] for x in per.values() if key in x]))
                               for key in measures if any(key in x for x in per.values())}))
    return summary


def run_score(scope):
    source = SOURCE_FEEDS[scope]
    fit = read_npz(source/"fit_observations.npz")
    planned = jobs(scope,fit)
    sealed, scored, result = paths(scope)
    for job in planned:
        if not (sealed/f"{identity(job)}.npz").exists() or not (sealed/f"{identity(job)}.json").exists():
            raise RuntimeError("All fitted endpoints must be present before loading the held frequency.")
    held = read_npz(source/"frequency_holdout.npz")
    offline = read_npz(source/"offline_truth_and_circuit.npz")
    w2.validate_observations(held,1)
    models={False:make_coarse(float(held["frequency_hz"]))}
    scored.mkdir(exist_ok=True)
    rows = []
    previous = {}
    if scope == "table_full":
        first_results = json.loads(paths("table")[2].read_text())["rows"]
        previous = {
            (r["scenario_id"], r["method"], r["solver"]): r for r in first_results if r["solver"] != SOLVERS[0]
        }
    with threadpool_limits(1):
        for job in planned:
            name=identity(job)
            key=job[2:]
            if key in previous:
                rows.append({**previous[key], "source": "sealed_two_condition_comparison"})
                continue
            row=json.loads((sealed/f"{name}.json").read_text())
            arrays=read_npz(sealed/f"{name}.npz")
            idx=[STATE_IDS.index(state) for state in row["consumed_state_ids"]]
            np.testing.assert_array_equal(arrays["fit_used_raw"], fit["raw_obs"][row["scenario_index"],idx])
            score_arm(row,arrays,fit,held,offline,models)
            row["arrays"]=str((scored/f"{name}.npz").relative_to(WS1_DIR))
            if scope == "table_full":
                row["source"] = "eight_condition_extension"
            atomic_npz(scored/f"{name}.npz",arrays)
            rows.append(row)
    dump_json(result, dict(scope=scope, physical_material_count=len(set(fit["material_ids"].tolist())),
                            summary=group_summary(rows),rows=rows))
    cols=("scenario_id","material_id","method","solver","wall_seconds","cpu_seconds","outer_iterations",
          "stop_reason","material_l2_relative","support_iou","holdout_raw_increment_relative_clean","arrays")
    with result.with_suffix(".csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=cols,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{scope}: {len(rows)} sealed endpoints scored",flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("scope",choices=("new","table","table_full"))
    parser.add_argument("phase",choices=("prepare","fit","score"))
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.phase=="prepare":
        prepare_scope(args.scope)
    elif args.phase=="fit":
        run_fit(args.scope,args.workers)
    else:
        run_score(args.scope)


if __name__=="__main__":
    main()
