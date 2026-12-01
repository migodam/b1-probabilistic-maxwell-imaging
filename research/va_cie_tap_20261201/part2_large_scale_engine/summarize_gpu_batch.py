"""Verify and summarize source-batch throughput after the measured experiment."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

import assets
from large_data import _atomic_json
from summarize_solver import format_value, pair_fields, write_csv
from verify_part2 import test_qualification


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def memory(row):
    peak = row.get("device_peak")
    return peak["device_global_sampled_peak_bytes"]/2**20 if peak else None


def gpu_busy(row):
    peak = row.get("device_peak") or {}
    values = [sample["gpu_percent"] for sample in peak.get("utilization", ())]
    return median(values) if values else None


def middle(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return median(values) if values else None


def step_work(step):
    counts = Counter(step.get("operator_counts", {}))
    chunks = []
    for event in step.get("events", []):
        counts.update((event.get("setup") or {}).get("counts", {}))
        cost = event.get("solve", {}).get("cost", {})
        counts.update(cost.get("counts", {}))
        if "rhs_chunk" in cost:
            chunks.append(cost["rhs_chunk"])
    return dict(fft_total=counts["Green_FFT_2D_transforms"]+counts["Green_IFFT_2D_transforms"],
                lu=counts["LU"], batch_min=min(chunks, default=None), batch_max=max(chunks, default=None))


def collect(raw):
    contract = raw["contract"]
    caps, reps = contract["basis_mib"], contract["repeats"]
    if contract["device"] == "cuda":
        assert "RTX 4060" in raw["hardware"]["gpu"] and contract["exclusive"]
    assert set(raw["fixed"]) == {f"{view}:{i}" for view, i in product(contract["views"], contract["indices"])}
    expected = set(product(caps, range(reps)))
    pairs = []
    for material, block in raw["fixed"].items():
        setup, obs = block["setup"], block["observation"]
        if "setup_failure" not in block:
            assert setup["counts"]["LU"] == 1
        seen = [(r["basis_mib"], r["repeat"]) for r in block["trials"]]
        assert set(seen) == expected and len(seen) == len(expected)
        for trial in block["trials"]:
            row = dict(material=obs["id"], fixture=material, view=f"{obs['scale']}:{obs['side']}",
                       basis_mib=trial["basis_mib"], repeat=trial["repeat"], sources=obs["tx_count"],
                       support=obs["support_cells"], peak_mib=memory(trial), gpu_busy_percent=gpu_busy(trial),
                       failure=trial.get("failure"),
                       qualified=False)
            if "pair" in trial:
                pair = trial["pair"]
                row.update(pair_fields(pair), qualified=pair["qualified"], batch_chunks=[], fft_total=0, solve_lu_rhs=0)
                row["cold_charge_seconds"] = (block["common_input"]["wall_seconds"]+setup["wall_seconds"]+pair["wall_seconds"])
                for name in ("forward", "adjoint"):
                    branch = pair[name]
                    test_qualification({"solve": branch})
                    cost = branch["cost"]
                    counts = cost["counts"]
                    assert counts["final_original_residual_RHS"] == row["sources"]
                    assert counts.get("LU", 0) == 0
                    row["batch_chunks"].append(cost["rhs_chunk"])
                    row["fft_total"] += counts.get("Green_FFT_2D_transforms", 0)+counts.get("Green_IFFT_2D_transforms", 0)
                    row["solve_lu_rhs"] += counts.get("sparse_LU_forward_RHS", 0)+counts.get("sparse_LU_adjoint_RHS", 0)
                row["batch"] = min(row.pop("batch_chunks"))
            pairs.append(row)
    steps = raw["one_dbim_step"]
    if contract["onestep_input"]:
        assert {(r["basis_mib"],r["repeat"]) for r in steps} == expected and len(steps) == len(expected)
    for step in steps:
        for event in step.get("events", []):
            test_qualification(event)
    return pairs, steps


def summary(path, output):
    raw = read(path)
    pairs, steps = collect(raw)
    caps = raw["contract"]["basis_mib"]
    result = dict(views={}, one_dbim_step={}, rejected_attempts=len(raw["excluded"]))
    baseline = caps[0]
    repeats = raw["contract"]["repeats"]
    factor = "cuDSS" if raw["contract"]["device"] == "cuda" else "SciPy"
    lines = ["# 同卡源批量对照", "",
             f"固定材料的正伴随共享同一次九点 {factor} 分解。每个工作区限制计时 {repeats} 次，轮换顺序。"
             "表中求解时间、FFT 与显存仅用正伴随均达到原资格的实测，配对速度先按同材料归并。", "",
             f"|视图|工作区 MiB|合格/测量|实际批宽|热秒|冷计费秒|显存峰 MiB|GPU 忙时 %|正逆 FFT 数|相对 {baseline} MiB 热速比|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for view in raw["contract"]["views"]:
        same_view = [r for r in pairs if r["view"] == view]
        reference = {i: middle([r for r in same_view if r["fixture"] == i and r["basis_mib"] == caps[0] and r["qualified"]],
                               "pair_wall_seconds") for i in {r["fixture"] for r in same_view}}
        groups = result["views"].setdefault(view, {})
        for cap in caps:
            trial = [r for r in same_view if r["basis_mib"] == cap]
            okay = [r for r in trial if r["qualified"]]
            speed = []
            for i, base in reference.items():
                span = middle([r for r in okay if r["fixture"] == i], "pair_wall_seconds")
                if base and span:
                    speed.append(base/span)
            fields = ("batch", "pair_wall_seconds", "cold_charge_seconds", "peak_mib", "gpu_busy_percent", "fft_total")
            item = dict(qualified=len(okay), n=len(trial), **{k: middle(okay,k) for k in fields},
                        batch_min=min((r["batch"] for r in okay), default=None),
                        batch_max=max((r["batch"] for r in okay), default=None),
                        median_material_speedup=median(speed) if speed else None, paired_materials=len(speed))
            groups[str(cap)] = item
            lines.append(f"|{view}|{cap}|{item['qualified']}/{item['n']}|"
                         +"|".join(format_value(item[k]) for k in (*fields, "median_material_speedup"))+"|")
    if steps:
        lines.extend(["", "## 8λ 开发例的一个完整无损 DBIM 步", "",
                      "计入原端口和核预计算、输入搬运、两次共轭梯度迭代的切向与伴随求解以及原无损验收。",
                      "|工作区 MiB|接受／实测|实付中位秒|进程 CPU 秒|输入和算子秒|显存峰 MiB|GPU 忙时 %|实际批宽|正逆 FFT 数|LU 次数|原训练误差|",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for cap in caps:
            trial = [r for r in steps if r["basis_mib"] == cap]
            okay = [r for r in trial if r["accepted_step"]]
            fields = ("wall_seconds", "cpu_seconds", "input_and_operator_seconds", "final_training")
            work = [step_work(step) for step in okay]
            deltas = []
            for step in okay:
                rep = step["repeat"]
                ref, cur = (path.parent/f"dbim_{c}_{rep}.npz" for c in (caps[0],cap))
                if ref.is_file() and cur.is_file():
                    with np.load(ref, allow_pickle=False) as base, np.load(cur, allow_pickle=False) as candidate:
                        deltas.append({k: float(np.linalg.norm(candidate[k]-base[k])/np.linalg.norm(base[k]))
                                       for k in ("material", "ports")})
            item = dict(accepted=len(okay), n=len(trial), **{k:middle(okay,k) for k in fields},
                        peak_mib=middle([dict(peak=memory(r)) for r in okay], "peak"),
                        gpu_busy_percent=middle([dict(busy=gpu_busy(r)) for r in okay], "busy"),
                        **{k: middle(work, k) for k in ("batch_min", "batch_max", "fft_total", "lu")},
                        max_relative_correction_differences={k:max((x[k] for x in deltas), default=None)
                                                             for k in ("material", "ports")})
            result["one_dbim_step"][str(cap)] = item
            nums = ("wall_seconds", "cpu_seconds", "input_and_operator_seconds", "peak_mib", "gpu_busy_percent")
            batch = f"{format_value(item['batch_min'])}–{format_value(item['batch_max'])}"
            lines.append(f"|{cap}|{item['accepted']}/{item['n']}|"+"|".join(format_value(item[k]) for k in nums)
                         +f"|{batch}|"+"|".join(format_value(item[k]) for k in ("fft_total", "lu", "final_training"))+"|")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"batch_fixed_results.csv", pairs)
    (output/"BATCH_TIMING_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    _atomic_json(output/"BATCH_SUMMARY.json", result)
    print(len(pairs), len(steps), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary(args.input,args.out)
