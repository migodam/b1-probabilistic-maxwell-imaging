"""Score the sealed budget endpoints on the parent independent wave and material contracts."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from types import SimpleNamespace

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
sys.path.insert(0, str(HERE.parent / "paper1_unified_benchmark_20261208"))
import backend_tm as tm
from backend_models import source_modules


def read(path):
    return json.loads(path.read_text())


def artifact(path):
    return str(path.relative_to(ROOT))


def base_row(record, score_path, out, domain):
    lane_path = record.parent.parent if domain in ("TE", "3D PEC") else record.parent.parents[2]
    variant = lane_path.relative_to(out)
    online = read(record)
    method = str(online["method"])
    indexed_grid = online.get("grid", online.get("fit_grid", 32 if domain.startswith("TM") else None))
    return {"domain": domain, "mother": str(online["mother"]), "method": method,
            "observation": online.get("source_observation"), "variant": str(variant),
            "noise_lane": online.get("noise_lane", next((part for part in variant.parts if "noise" in part), "native")),
            "grid": 64 if domain == "TE" else indexed_grid,
            "local_field_grid": indexed_grid,
            "budget_s": online["budget_s"], "status": online["status"], "stop": online["stop"],
            "paid_candidate_s": online.get("paid_candidate_s"), "fit_wall_s": online.get("wall_s"),
            "fit_cpu_s": online.get("cpu_s"), "setup_wall_s": online.get("setup_wall_s"),
            "parent_measured_wall_s": online.get("parent_measured_wall_s"),
            "parent_measured_cpu_s": online.get("parent_measured_cpu_s"),
            "paid_candidate_cpu_s": online.get("paid_candidate_cpu_s"),
            "linear_completed_solves": online.get("linear_completed_solves"),
            "linear_iterations": online.get("linear_iterations"),
            "linear_completed_wall_s": online.get("linear_completed_wall_s"),
            "complete_original_wave_audits": online.get("complete_original_wave_audits"),
            "chosen_iteration": online.get("selected_iteration"), "state_calls": online.get("state_calls"),
            "train_rms_sigma": online.get("training_rms_sigma"),
            "train_objective": online.get("train_objective", online.get("training_objective")),
            "pf_feedback_eiv_ratio": (online.get("start_details") or {}).get("pf_feedback_eiv_ratio"),
            "pf_eligible": (online.get("start_details") or {}).get("pf_eligible"),
            "initializer_used": (online.get("start_details") or {}).get("initializer_used"),
            "pf_inverse_wave_condition": (online.get("start_details") or {}).get("inverse_wave_condition"),
            "candidate_artifact": artifact(record.with_suffix(".npz")) if record.with_suffix(".npz").is_file() else None,
            "record_artifact": artifact(record),
            "holdout_artifact": artifact(score_path) if score_path.is_file() else None}


def rms(a):
    return float(np.linalg.norm(a.ravel()) / np.sqrt(a.size))


def vector_row(record, measured, score_path, out):
    domain = "TE" if measured["mother"].startswith("TEWB") else "3D PEC"
    row = base_row(record, score_path, out, domain)
    if "metrics" not in measured:
        return row
    m = measured["metrics"]
    row.update(material_l2=m["rel_l2"], inside_l2=m["inside_rel_l2"], background_rms=m["outside_rms"],
               iou=m["iou"], mesh_qualified=measured["refined_reference"],
               both_waves_pass=measured["passes_both_wave_tests"],
               score_grid_low=measured["scoring_grids"][0], score_grid_high=measured["scoring_grids"][-1],
               h1_sigma=m["H1"]["sigma"], h2_sigma=m["H2"]["sigma"],
               h1_rms=m["H1"]["rms"], h2_rms=m["H2"]["rms"],
               h1_clean_sigma=m["H1"]["bias_sigma"], h2_clean_sigma=m["H2"]["bias_sigma"],
               h1_refinement_sigma=m["H1"]["refinement_sigma"], h2_refinement_sigma=m["H2"]["refinement_sigma"],
               score_wall_s=measured["scoring_wall_s"], score_cpu_s=measured["scoring_cpu_s"],
               score_reused=measured.get("score_reused"))
    with np.load(record.with_suffix(".npz"), allow_pickle=False) as data:
        sigma = float(np.asarray(data["sigma"]).ravel()[0])
    row["training_sigma"] = sigma
    if row["noise_lane"] != "native":
        with np.load(score_path, allow_pickle=False) as raw:
            for label in ("H1", "H2"):
                clean = raw[f"{label}_clean"]
                observed = raw[f"{label}_observed"]
                pred = raw[f"{label}_predicted_n{measured['scoring_grids'][-1]}"]
                # The independent holdout originally used a different physical RF plane.
                # Preserve its published scale for the primary score and expose this explicit replay separately.
                synthetic_observation = clean + (sigma / 2e-4) * (observed - clean)
                row[f"{label.lower()}_same_absolute_sigma_replay"] = rms(pred - synthetic_observation) / sigma
    return row


def score_vectors(job):
    case, records, out, options = job
    import score_vector_cases as sv

    with threadpool_limits(limits=1):
        reusable = {}
        sv.scoring_engine()
        # Reuse the original assembly objects across the same candidates. The state solve is unchanged.
        sv.te_solver = lru_cache(maxsize=4)(sv.te_solver.__wrapped__)
        scored = []
        for record in records:
            target = record.parent.with_name("vector_scores")
            target.mkdir(parents=True, exist_ok=True)
            score_path = target / record.with_suffix(".npz").name
            online = read(record)
            file = record.with_suffix(".npz")
            key = None
            if file.is_file():
                with np.load(file, allow_pickle=False) as candidate:
                    m = np.ascontiguousarray(candidate["material"])
                    key = (online["model"], online["chart"], m.dtype.str, m.tobytes())
            previous = reusable.get(key)
            if previous and not score_path.is_file():
                measured, arrays = previous
                original = {k: v for k, v in online.items() if k != "history"}
                if not arrays.is_file():
                    raise FileNotFoundError(arrays)
                os.link(arrays, score_path)
                measured = {**measured, **original, "candidate": artifact(file),
                            "score_reused": artifact(arrays), "scoring_wall_s": 0., "scoring_cpu_s": 0.}
                sv.dump_record(target / record.name, measured)
            else:
                measured = sv.score(record, target, options[0], options[1], options[2], True)
            if key is not None:
                reusable.setdefault(key, (measured, score_path))
            row = vector_row(record, measured, score_path, out)
            scored.append(row)
            print(row["variant"], case, row["method"], row.get("material_l2"), row.get("h1_sigma"),
                  row.get("h2_sigma"), flush=True)
        sv.te_solver.cache_clear()
        sv.vector_solver.cache_clear()
    return scored


def tm_row(record, m, path, out, domain, clean_h1, clean_h2):
    row = base_row(record, path, out, domain)
    if "material_rel_l2" not in m:
        return row
    row.update(material_l2=m["material_rel_l2"], inside_l2=m["material_inside_rel_l2"],
               background_rms=m["material_background_rms"], iou=m["iou"], h1_sigma=m["h1_sigma"],
               h2_sigma=m["h2_sigma"], h1_rms=m["h1_rms"], h2_rms=m["h2_rms"],
               h1_clean_sigma=m["h1_clean_sigma"], h2_clean_sigma=m["h2_clean_sigma"],
               h1_unadjusted_native_sigma=m["h1_native_sigma"], h2_unadjusted_native_sigma=m["h2_native_sigma"])
    with np.load(record.with_suffix(".npz"), allow_pickle=False) as candidate:
        sigma = float(np.asarray(candidate["sigma"]).ravel()[0])
    row["training_sigma"] = sigma
    if row["noise_lane"] != "native":
        with np.load(path, allow_pickle=False) as raw:
            hold = np.ix_(tm.HOLD, tm.HOLD)
            for label, clean, key in (("h1", clean_h1[hold], "fit_common_physics_raw_target"),
                                      ("h2", clean_h2, "holdout_common_physics_raw_target")):
                pred = raw[key][hold] if label == "h1" else raw[key]
                observed = clean + (sigma / float(raw[f"{label}_noise_rms"])) * (raw[f"{label}_observed"] - clean)
                row[f"{label}_same_absolute_sigma_replay"] = rms(pred - observed) / sigma
    return row


def score_tm(job):
    folder, family, records, out = job
    with threadpool_limits(limits=1), tm.legacy_sources() as modules:
        mod = modules[0]
        _, train = tm.load_data(mod, family)
        truth = mod.read_npz(tm.TM_DATA[family] / "offline_truth_and_circuit.npz")
        live = {p.stem: p for p in records}
        target = folder / "scores" / family
        # A single parent scoring call is safe when every object submitted the same set of arms.
        # Partial inspection calls each distinct method to retain any independently finished pair.
        methods = tuple(sorted({read(p)["method"] for p in records}))
        present = {p.stem.rsplit("__oracle__", 1)[0] for p in records}
        all_methods = all(tm.stem(train, index, "oracle", method) in live
                          for index, scenario in enumerate(train["scenario_ids"]) if str(scenario) in present
                          for method in methods)
        selections = (methods,) if all_methods else ((m,) for m in methods)
        rows = []
        domain = "TM Classic" if family == "classic" else "TM Strong"
        cached = {}
        cache_path = folder / "scores" / family / "preserved_scoring.json"
        if cache_path.is_file():
            cached = {v["fit_id"]: v for v in read(cache_path)}
        for subset in selections:
            if all(name in cached and (not entry.with_suffix(".npz").is_file() or (target / (name + ".npz")).is_file())
                   for name, entry in live.items() if read(entry)["method"] in subset):
                measured = [v for v in cached.values() if v["method"] in subset]
            else:
                tm.score_family(modules, family, SimpleNamespace(out=folder, fronts=("oracle",), methods=subset,
                                                                mechanisms=False))
                measured = read(target / "metrics.json")
                cached.update((x["fit_id"], x) for x in measured)
            for m in measured:
                name = m["fit_id"]
                if name in live:
                    index = m["scenario_index"]
                    rows.append(tm_row(live[name], m, target / (name + ".npz"), out, domain,
                                       truth["raw_clean"][index, 0, tm.LAST],
                                       truth["raw_clean"][index, 1, tm.LAST]))
        cache_path.write_text(json.dumps(list(cached.values()), indent=2, allow_nan=False) + "\n")
        print(folder.relative_to(out), domain, len(rows), "scored", flush=True)
    return rows


def inventory(out, roots):
    vectors, scalars = defaultdict(list), defaultdict(list)
    for base in roots:
        for directory in base.rglob("vector_online"):
            for path in sorted(directory.glob("*.json")):
                if "__full__" in path.stem:
                    vectors[path.stem.split("__")[0]].append(path)
        for directory in base.rglob("online"):
            if directory.parent.name != "tm":
                continue
            for family in ("classic", "strong"):
                for path in sorted((directory / family).glob("*__oracle__*.json")):
                    scalars[directory.parent, family].append(path)
    return vectors, scalars


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--variant", nargs="+", help="Choose subdirectories below the output root")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--te-grids", nargs=2, type=int, default=(180, 240))
    parser.add_argument("--pec-grids", nargs=2, type=int, default=(24, 32))
    parser.add_argument("--volume", type=int, default=51)
    args = parser.parse_args()
    args.out = args.out.resolve()
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot
    reserve_mac_memory_slot("Port–Maxwell independent scoring")
    roots = [args.out / k for k in (args.variant or ("main14", "main20", "noise"))]
    vectors, scalars = inventory(args.out, roots)
    options = (tuple(args.te_grids), tuple(args.pec_grids), args.volume)
    vjobs = [(case, sorted(path), args.out, options) for case, path in vectors.items()]
    tjobs = [(folder, family, records, args.out) for (folder, family), records in scalars.items()]
    if not (vjobs or tjobs):
        parser.error("No sealed fit records found")
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            vector_tasks = [pool.submit(score_vectors, job) for job in vjobs]
            tm_tasks = [pool.submit(score_tm, job) for job in tjobs]
            results = [task.result() for task in vector_tasks + tm_tasks]
    else:
        results = [score_vectors(job) for job in vjobs] + [score_tm(job) for job in tjobs]
    rows = sorted((r for group in results for r in group),
                  key=lambda r: (r["variant"], r["domain"], r["mother"], r["method"]))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    ending = "" if not args.variant else "-" + "-".join(v.replace("/", "_") for v in args.variant)
    with (args.out / f"solver_results{ending}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / f"solver_results{ending}.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(len(rows), "sealed endpoints scored", flush=True)


if __name__ == "__main__":
    main()

