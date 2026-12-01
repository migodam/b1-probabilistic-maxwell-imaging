"""Check and summarize the paired fixed-pressure restart comparison."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median

import assets
from large_data import _atomic_json
from summarize_solver import format_value, pair_fields, write_csv
from verify_part2 import test_qualification


def collect(receipt):
    contract = receipt["contract"]
    if contract["device"] == "cuda":
        assert "RTX 4060" in receipt["hardware"]["gpu"] and contract["exclusive"]
    materials = {(*view, index) for view, index in product(contract["views"], contract["indices"])}
    planned = {(material, r) for material, r in product(materials, contract["restarts"])}
    actual, groups, table = set(), defaultdict(dict), []
    for condition in receipt["conditions"]:
        obs, opts = condition["observation"], condition["options"]
        material = (obs["scale"], obs["side"], obs["index"])
        length = opts["restart"]
        if (material, length) in actual or obs["peak_label"] != contract.get("peak", 16):
            raise ValueError("Pressure comparison contains a duplicate or unexpected material")
        actual.add((material, length))
        groups[material][length] = condition
        setup = condition.get("setup") or {}
        memory = condition.get("device_peak") or {}
        basis = condition.get("nominal_basis_and_hessenberg_bytes")
        row = dict(scale=material[0], side=material[1], index=material[2], id=obs["id"], family=obs["family"],
                   restart=length, sources=len(condition["columns"]), qualified=False,
                   cold_charge_seconds=condition.get("cold_charge_wall_seconds"),
                   sampled_gpu_peak_mib=(memory["device_global_sampled_peak_bytes"]/2**20 if memory else None),
                   requested_chunk=opts.get("rhs_chunk"),
                   basis_and_hessenberg_mib=None if basis is None else basis/2**20,
                   factor_seconds=setup.get("numerical_factor_wall_seconds"), failure=condition.get("failure"))
        if "pair" in condition:
            pair = condition["pair"]
            for direction in ("forward", "adjoint"):
                arm = pair[direction]
                payment = arm["cost"]
                test_qualification({"solve": arm})
                assert payment["maxiter"] == contract["cap"] and payment["restart"] == length
                assert len(arm["relative_residuals"]) == row["sources"]
                assert payment["counts"]["final_original_residual_RHS"] == row["sources"]
                assert payment["krylov_grid_rows"] == obs["support_cells"]
                assert payment["counts"].get("LU", 0) == 0
                row[direction+"_actual_chunk"] = payment["rhs_chunk"]
            assert setup["counts"]["LU"] == 1
            if contract["device"] == "cuda":
                assert setup["backend"] == "cuda_cudss_gpu_factor_solve"
            row.update(pair_fields(pair), qualified=pair["qualified"])
        table.append(row)
    if actual != planned:
        raise ValueError(f"Pressure comparison has {len(actual)} of {len(planned)} expected conditions")
    for arms in groups.values():
        pair = list(arms.values())
        for trial in pair[1:]:
            assert trial.get("setup") == pair[0].get("setup")
            assert trial["columns"] == pair[0]["columns"]
            assert trial["options"].get("rhs_chunk") == pair[0]["options"].get("rhs_chunk")
    return table


def summarize(receipt, rows, output):
    contract = receipt["contract"]
    lengths = contract["restarts"]
    table = [f"# 峰值 {contract.get('peak', 16)} 压力组的 GMRES 重启窗口", "",
             f"设备 {contract['device']}，总迭代上限 {contract['cap']}。"
             "中位用时、峰值和每源最大步数仅对两向均通过原全域资格的条件计算。", "",
             "|电尺寸／网格|重启长度|合格／测试视图|冷计费秒|复用因子秒|峰值 MiB|正／伴最大步数中位|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for scale, side in contract["views"]:
        view = f"{scale}:{side}"
        summary[view] = {}
        for length in lengths:
            arm = [r for r in rows if r["scale"] == scale and r["side"] == side and r["restart"] == length]
            accepted = [r for r in arm if r["qualified"]]
            m = dict(qualified=len(accepted), n=len(arm))
            for key in ("cold_charge_seconds", "pair_wall_seconds", "sampled_gpu_peak_mib",
                        "forward_worst_steps", "adjoint_worst_steps"):
                vals = [r[key] for r in accepted if r.get(key) is not None]
                m[key] = median(vals) if vals else None
            summary[view][str(length)] = m
            fwd, adj = (format_value(m[f"{d}_worst_steps"], 1) for d in ("forward", "adjoint"))
            table.append(f"|{scale}λ／{side}²|{length}|{m['qualified']}/{m['n']}|"
                         f"{format_value(m['cold_charge_seconds'])}|{format_value(m['pair_wall_seconds'])}|"
                         f"{format_value(m['sampled_gpu_peak_mib'],1)}|{fwd}／{adj}|")
    output.mkdir(parents=True, exist_ok=True)
    (output/"PRESSURE_RESTART_ZH.md").write_text("\n".join(table)+"\n", encoding="utf-8")
    write_csv(output/"pressure_restart.csv", rows)
    by_material = defaultdict(dict)
    for row in rows:
        by_material[(row["scale"], row["side"], row["index"])][row["restart"]] = row["qualified"]
    endpoint = dict(newly_qualified=sum(not arm[min(lengths)] and arm[max(lengths)] for arm in by_material.values()),
                    lost_qualification=sum(arm[min(lengths)] and not arm[max(lengths)] for arm in by_material.values()),
                    still_unqualified=sum(not arm[min(lengths)] and not arm[max(lengths)] for arm in by_material.values()))
    _atomic_json(output/"PRESSURE_RESTART.json", dict(contract=contract, groups=summary,
                                                    outcome_changes=endpoint,
                                                    excluded_attempts=len(receipt["excluded"])))
    print(len(rows), sum(row['qualified'] for row in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    receipt = json.loads(args.input.read_text(encoding="utf-8"))
    summarize(receipt, collect(receipt), args.out)
