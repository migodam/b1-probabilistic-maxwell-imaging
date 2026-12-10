"""Single-threaded paired VGF / Woodbury / Port–Maxwell timing and parity."""

import argparse
import csv
from dataclasses import fields, is_dataclass
from itertools import combinations
import json
import os
from pathlib import Path
from subprocess import check_output
import sys
from time import perf_counter, process_time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PEC = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
HIGHQ = HERE.parent / "port_maxwell_highq_parasitic_20261209"
ARCHIVE = ROOT / ".artifacts" / HIGHQ.name / "closed_modal"
ART = ROOT / ".artifacts" / HERE.name / "timing"
EVIDENCE = HERE / "evidence"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
for key in THREADS:
    os.environ[key] = "1"
sys.path.extend((str(HIGHQ), str(PEC)))

import numpy as np
import scipy
from scipy.sparse import issparse
from threadpoolctl import threadpool_limits

import timing as highq_timing
from benchmark import BUDGETS, LAYOUTS, cached_schur, development_material, load_codes
from design import material as highq_material
from forward import build
from network import gamma_to_z, passive_indices
from timing_operators import (ARMS, FIELD, FUSED, NAIVE, SCHUR, block_current, model_dimensions, naive_dense,
                              naive_sparse, per_arm_work, port_derivatives, prepare_ports, prepare_sparse_codes,
                              schur_current, woodbury_fields)
from window import ACTIVE, CODES, hardware_loads, make_model


PARITY_LIMIT = 1e-13
SHORT = {NAIVE: "naive", FIELD: "woodbury", SCHUR: "port_maxwell", FUSED: "fused"}
FIXTURES = ("closed_modal", "vector", "te")


def _resident_arrays(*objects):
    """Count distinct live array buffers without double-counting views."""
    arrays = {}

    def visit(value):
        if isinstance(value, np.ndarray):
            while isinstance(value.base, np.ndarray):
                value = value.base
            arrays[id(value)] = value.nbytes
        elif issparse(value):
            for array in (value.data, value.indices, value.indptr):
                visit(array)
        elif is_dataclass(value):
            for member in fields(value):
                visit(getattr(value, member.name))
        elif isinstance(value, dict):
            for member in value.values():
                visit(member)
        elif isinstance(value, (list, tuple)):
            for member in value:
                visit(member)

    for value in objects:
        visit(value)
    return sum(arrays.values())


def _rss_bytes():
    """Process RSS sample outside timing, including allocator and library memory."""
    return int(check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()) * 1024


def _write_csv(path, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    temp = path.with_suffix(".tmp.csv")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _save_npz(path, **data):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def _write_json(path, data):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _build_fixture(kind):
    archive_seconds = 0.
    setup_start = perf_counter()
    if kind == "closed_modal":
        archive_start = perf_counter()
        contract = json.loads((ARCHIVE / "contract.json").read_text())
        with np.load(ARCHIVE / "legal.npz", allow_pickle=False) as data:
            codes = data["p4_code"][:max(CODES)].copy()
            empty_offset = data["z_empty_fine"] - data["z_empty_coarse"]
        archive_seconds = perf_counter() - archive_start
        construction = perf_counter()
        model = make_model(contract["geometry"], geometry_config=contract["geometry_config"])
        model._feed = model._feed + empty_offset
        build_seconds = perf_counter() - construction
        material = highq_material(model, -1) + .03
        active = ACTIVE[4].copy()
        ron, loss = 2., 1.
        gamma = hardware_loads(codes, ron=ron, loss=loss)
        budgets = CODES
    else:
        construction = perf_counter()
        model = build(kind)
        build_seconds = perf_counter() - construction
        material = development_material(model)
        active = np.asarray(LAYOUTS[kind][1])
        codes, gamma = load_codes(np.arange(model.ports), active, "study")
        empty_offset = None
        ron, loss = 3.5, 0.
        budgets = BUDGETS
    x = np.ascontiguousarray(material, dtype=np.float64)
    if not np.all(x > 0):
        raise ValueError(f"{kind} developed full-support material contains a zero")
    if len(active) != 4 or model.ports != (16 if kind == "te" else 12) or len(codes) < max(budgets):
        raise ValueError(f"{kind} does not match the frozen fixture topology and code budgets")
    metadata = {"archive_read_wall_seconds": archive_seconds, "common_geometry_wall_seconds": build_seconds,
                "complete_fixture_setup_wall_seconds": perf_counter() - setup_start, "ron_ohm": ron,
                "one_way_added_loss_db": loss, "common_model_operand_bytes": _resident_arrays(vars(model)),
                "shape": model.shape, "discretization": model.discretization,
                "empty_impedance_calibration_offset_norm": float(np.linalg.norm(empty_offset)) if empty_offset is not None else 0.}
    return model, x, active, codes, gamma, budgets, metadata


def _prepare_case(kind, model, material, active, gamma, terms):
    sparse = kind == "te"
    hidden = passive_indices(model.ports, active)
    start = perf_counter()
    ports = prepare_ports(active, hidden, terms)
    common_ports_seconds = perf_counter() - start
    rss_before = _rss_bytes()
    start = perf_counter()
    if sparse:
        prepared = prepare_sparse_codes(model, active, hidden, ports.passive_diagonal)
        naive = lambda: naive_sparse(model, material, prepared)
    else:
        prepared, _, _ = highq_timing.prepare_waveport(model, active, gamma)
        naive = lambda: naive_dense(model, material, prepared)
    compile_seconds = perf_counter() - start
    rss_after = _rss_bytes()
    fast_full = _resident_arrays(ports.full_diagonal, ports.source, ports.identity_active)
    algorithms = {
        NAIVE: naive,
        FIELD: lambda: woodbury_fields(model, material, ports, sparse),
        SCHUR: lambda: port_derivatives(model, material, ports, sparse, schur_current),
        FUSED: lambda: port_derivatives(model, material, ports, sparse, block_current),
    }
    stage = {"extra_naive_offline_seconds": compile_seconds, "fast_ports_combined_offline_seconds": common_ports_seconds,
             "extra_naive_resident_operand_bytes": _resident_arrays(prepared),
             "extra_woodbury_resident_operand_bytes": fast_full,
             "extra_fused_resident_operand_bytes": fast_full,
             "extra_port_maxwell_resident_operand_bytes": _resident_arrays(ports.passive_diagonal, ports.identity_active),
             "process_rss_pre_naive_compile_bytes": rss_before, "process_rss_post_naive_compile_bytes": rss_after}
    return algorithms, stage


def _relative_by_code(left, right):
    shape = (len(left), -1)
    left, right = left.reshape(shape), right.reshape(shape)
    norm = np.minimum(np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1))
    difference = np.abs(left - right)
    return np.linalg.norm(difference, axis=1) / np.maximum(norm, 1e-30), difference.max(axis=1)


def _assert_shape(result, k, p, m):
    if result[0].shape != (k, p, p) or result[1].shape != (k, p, p, m):
        raise ValueError(f"incomplete output shapes {[a.shape for a in result]}")


def _parity(kind, codes, arm_outputs, reference):
    results = []
    parent_max = {}
    for label, component in (("wave", 0), ("jac", 1)):
        err, _ = _relative_by_code(arm_outputs[SCHUR][component], reference[component])
        parent_max[label] = float(err.max())
    for left, right in combinations(ARMS, 2):
        wave, wave_abs = _relative_by_code(arm_outputs[left][0], arm_outputs[right][0])
        jac, jac_abs = _relative_by_code(arm_outputs[left][1], arm_outputs[right][1])
        for i, code in enumerate(codes):
            results.append({"fixture": kind, "patterns": len(codes), "code_index": i,
                            "code": "".join(map(str, code)), "left": left, "right": right,
                            "main_pair": FUSED not in (left, right), "wave_relative": float(wave[i]),
                            "jac_relative": float(jac[i]), "wave_max_abs": float(wave_abs[i]), "jac_max_abs": float(jac_abs[i]),
                            "strict_pass": bool(wave[i] < PARITY_LIMIT and jac[i] < PARITY_LIMIT)})
    return results, parent_max


def _orders(repeats, offset):
    for index in range(repeats):
        start = (index + offset) % len(ARMS)
        base = ARMS if (index // len(ARMS)) % 2 == 0 else ARMS[::-1]
        yield base[start:] + base[:start]


def _timed(algorithms, repeats, offset, k, p, m):
    observations = []
    for index, order in enumerate(_orders(repeats, offset), start=1):
        for position, arm in enumerate(order, start=1):
            wall, cpu = perf_counter(), process_time()
            output = algorithms[arm]()
            elapsed_cpu, elapsed_wall = process_time() - cpu, perf_counter() - wall
            _assert_shape(output, k, p, m)
            observations.append({"arm": arm, "repetition": index, "position": position,
                                 "wall_ms": elapsed_wall * 1e3, "cpu_ms": elapsed_cpu * 1e3})
    return observations


def _receipt(repeats, audit_only):
    return {
        "hardware": highq_timing._system_description(), "python": sys.version.split()[0], "numpy": np.__version__,
        "scipy": scipy.__version__, "loaded_numerical_policy": highq_timing._single_thread_policy(),
        "environment": {key: os.environ[key] for key in THREADS}, "main_arms": ARMS[:3], "additive_control": FUSED,
        "repeats_excluding_full_warmup_per_arm_per_case": repeats if not audit_only else 0,
        "warmup_count_per_arm_per_case": 1, "per_pair_per_code_strict_threshold": PARITY_LIMIT,
        "parity_denominator": "minimum Frobenius norm of pair, each code's complete wave and complete material tensor",
        "time_boundary": "fixed material array and warmed fixture to all waves and full material Jacobians; online wall and CPU",
        "memory_boundary": "distinct model and method NumPy / CSC operand buffers; separate process RSS snapshots",
        "source_files": [str(path.relative_to(ROOT)) for path in (
            HIGHQ / "timing.py", HIGHQ / "geometry.py", HIGHQ / "window.py", PEC / "benchmark.py", PEC / "forward.py",
            ARCHIVE / "contract.json", ARCHIVE / "legal.npz", HERE / "timing_operators.py", HERE / "timing_run.py")],
        "system_load_1_5_15_before": os.getloadavg(),
        "fixtures": {}, "cases": [],
    }


def _time_stats(row, measured):
    for arm in ARMS:
        for metric in ("wall", "cpu"):
            values = np.asarray([item[f"{metric}_ms"] for item in measured if item["arm"] == arm])
            row[f"{SHORT[arm]}_{metric}_median_ms"] = float(np.median(values))
            row[f"{SHORT[arm]}_{metric}_min_ms"] = float(values.min())
            row[f"{SHORT[arm]}_{metric}_max_ms"] = float(values.max())
        row[f"{SHORT[arm]}_wall_over_cpu"] = row[f"{SHORT[arm]}_wall_median_ms"] / row[f"{SHORT[arm]}_cpu_median_ms"]
    for name in ("naive", "woodbury", "fused"):
        row[f"pm_vs_{name}"] = row[f"{name}_wall_median_ms"] / row["port_maxwell_wall_median_ms"]
        row[f"pm_vs_{name}_cpu"] = row[f"{name}_cpu_median_ms"] / row["port_maxwell_cpu_median_ms"]


def run(fixtures, evidence, work, repeats, audit_only):
    work.mkdir(exist_ok=True, parents=True)
    evidence.mkdir(exist_ok=True, parents=True)
    all_parity, all_raw, all_stats = [], [], []
    header = _receipt(repeats, audit_only)
    case_offset = 0
    for kind in fixtures:
        model, material, active, codes, gamma, budgets, fixture = _build_fixture(kind)
        header["fixtures"][kind] = fixture
        dimension = model_dimensions(model, active, kind == "te")
        p, m = len(active), material.size
        for k in budgets:
            start = perf_counter()
            case_codes, case_gamma = codes[:k], gamma[:k]
            terms = gamma_to_z(case_gamma)
            convert_seconds = perf_counter() - start
            inputs = _resident_arrays(material, active, case_codes, case_gamma, terms)
            algorithms, offline = _prepare_case(kind, model, material, active, case_gamma, terms)
            # One complete untimed warm-up per arm. The parent cross-check
            # precedes the warm-up and is excluded from online time.
            parent = cached_schur(model, material, active, terms)
            outputs = {arm: f() for arm, f in algorithms.items()}
            for values in outputs.values():
                _assert_shape(values, k, p, m)
                if not all(np.isfinite(array).all() for array in values):
                    raise ArithmeticError(f"{kind} K={k}: non-finite wave/tangent")
            pairs, parent_max = _parity(kind, case_codes, outputs, parent)
            del parent
            all_parity.extend(pairs)
            ok = all(row["strict_pass"] for row in pairs) and all(value < PARITY_LIMIT for value in parent_max.values())
            methods_work = per_arm_work(dimension, k, kind == "te")
            case_record = {"fixture": kind, "patterns": k, **dimension, "termination_coordinate_seconds": convert_seconds,
                           "common_input_operand_bytes": inputs, "work_per_arm": methods_work, **offline,
                           "parent_cached_schur_max_relative": parent_max, "strict_pass": ok}
            header["cases"].append(case_record)
            main_pairs = [row for row in pairs if row["main_pair"]]
            row = {"fixture": kind, "patterns": k, **dimension, **fixture, **offline,
                   "common_input_operand_bytes": inputs, "termination_coordinate_seconds": convert_seconds,
                   "max_main_wave_relative": max(p["wave_relative"] for p in main_pairs),
                   "max_main_jac_relative": max(p["jac_relative"] for p in main_pairs),
                   "max_all_wave_relative": max(p["wave_relative"] for p in pairs),
                   "max_all_jac_relative": max(p["jac_relative"] for p in pairs),
                   "parent_wave_relative": parent_max["wave"], "parent_jac_relative": parent_max["jac"], "strict_pass": ok}
            row.update({key.replace("_bytes", "_mb"): value / 1e6 for key, value in tuple(row.items())
                        if key.endswith("_operand_bytes")})
            print(f"{kind} K={k}: max wave={row['max_main_wave_relative']:.3e}, "
                  f"max J={row['max_main_jac_relative']:.3e}, parent J={row['parent_jac_relative']:.3e} "
                  f"pass={ok}, naive extra={offline['extra_naive_resident_operand_bytes'] / 1e6:.2f} MB", flush=True)
            if not audit_only:
                case_record["system_load_1_5_15_before_online"] = os.getloadavg()
                measured = _timed(algorithms, repeats, case_offset, k, p, m)
                case_record["system_load_1_5_15_after_online"] = os.getloadavg()
                all_raw.extend({"fixture": kind, "patterns": k, **item} for item in measured)
                _time_stats(row, measured)
                all_stats.append(row)
                print("  " + "  ".join(f"{name}={row[f'{name}_wall_median_ms']:.3f} ms" for name in SHORT.values()), flush=True)
            matrices = {f"{name}_{quantity}": value for name, result in outputs.items()
                        for quantity, value in zip(("wave", "jac"), result, strict=True)}
            result_file = work / f"timing_outputs_{kind}_k{k}.npz"
            _save_npz(result_file, contrast=material, active=active, codes=case_codes, gamma=case_gamma, load_z=terms, **matrices)
            case_record["full_output_file"] = result_file.name
            del outputs, matrices, algorithms
            case_offset += 1
    all_ok = all(record["strict_pass"] for record in header["cases"])
    header.update(all_strict_pass=all_ok, audit_only=audit_only, numeric_pairs=len(all_parity), online_runs=len(all_raw),
                  system_load_1_5_15_after=os.getloadavg())
    _write_csv(evidence / "timing_parity.csv", all_parity)
    _write_json(evidence / "timing_receipt.json", header)
    if not audit_only:
        _write_csv(evidence / "timing_woodbury_comparison.csv", all_stats)
        _write_csv(evidence / "timing_runs.csv", all_raw)
    if not all_ok:
        raise ArithmeticError("strict numeric parity failed; retained all codes and outputs for diagnosis")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=(*FIXTURES, "all"), default="all")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if not args.audit_only and (args.repeats < 8 or args.repeats % 8):
        parser.error("repeat count must be a positive multiple of eight for balanced position and reverse orders")
    fixtures = FIXTURES if args.fixture == "all" else (args.fixture,)
    work = args.work or (ART / "staging" if args.audit_only else ART)
    evidence = args.evidence or (work if args.audit_only else EVIDENCE)
    with threadpool_limits(limits=1):
        run(fixtures, evidence, work, args.repeats, args.audit_only)
