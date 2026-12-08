"""Compute object-paired differences and the measured failure-mode table."""

import argparse
from collections import defaultdict
import csv
import json
from statistics import median

import numpy as np

from export_tables import METHOD_NAME, RF_NAME
from reference_inventory import HERE, OUT


def read_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def paired(reference, trial, quantity):
    a = {r["mother"]: float(r[quantity]) for r in reference if r.get(quantity) not in ("", None)}
    b = {r["mother"]: float(r[quantity]) for r in trial if r.get(quantity) not in ("", None)}
    shared = sorted(a.keys() & b.keys())
    if not shared:
        return None
    d = np.asarray([b[key]-a[key] for key in shared])
    rng = np.random.default_rng(128405)
    resampled = rng.choice(d, size=(10000, len(d)), replace=True)
    return {"count":len(d), "trial_lower":int(np.count_nonzero(d < 0)),
            "equal":int(np.count_nonzero(d == 0)), "median_trial_minus_reference":float(np.median(d)),
            "percentile_interval":np.quantile(np.median(resampled, axis=1), [.025, .975]).tolist(),
            "difference_per_material":dict(zip(shared, map(float, d), strict=True))}


def material_comparisons(rows):
    index = defaultdict(list)
    for r in rows:
        index[(r["physics"],r["regime"],r["calibration"],r["model"],r["solver"])].append(r)
    kinds = defaultdict(list)

    def compare(layer, keys, front, other, variant, method):
        block = index[keys]
        for q in ("rel_l2", "h1_sigma", "h2_sigma"):
            local = index[(keys[0],keys[1],front,variant,method)]
            if q != "rel_l2":
                local = [r for r in local if r["status"] == "scored"]
                base = [r for r in block if r["status"] == "scored"]
            else:
                base = block
            d = paired(base, local, q)
            if d:
                kinds[layer].append({"physics":keys[0], "regime":keys[1], "reference":other,
                                     "comparison":front+"/"+variant+"/"+method, "metric":q, **d})

    for domain in ("TE", "3D"):
        for regime in ("R1", "R2", "R3"):
            ref = (domain, regime, "native_five", "full", "dbim")
            for front in RF_NAME:
                if front not in ("native_five", "known_rf_matched"):
                    compare("rf", ref, front, "native five fixed GLS", "full", "dbim")
        ref = (domain, "R2", "native_five", "full", "dbim")
        models = ("point", "drop_feedback", "drop_long" if domain == "TE" else "drop_cross")
        for model in models:
            compare("forward", ref, "native_five", "full model", model, "dbim")
    for domain, conditions in (("TM", ("Classic", "Strong")), ("TE", ("R2",)), ("3D", ("R2",))):
        for regime in conditions:
            for method in METHOD_NAME:
                ref = (domain, regime, "known_rf_matched", "full", method)
                compare("same_wave_rf", ref, "native_five",
                        "已知网络，同一科学波", "full", method)
            for front in ("native_five", "known_rf_matched"):
                ref = (domain, regime, front, "full", "dbim")
                for method in ("tsom", "fft_tsom", "shifted"):
                    compare("solvers", ref, front, "DBIM–GN/LM", "full", method)
    return dict(kinds)


def rf_tradeoffs(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["same_material_state_holdout_sigma"]:
            case = row["case"]
            domain = "TE" if case.startswith("TEWB") else "3D" if case.startswith("pmwb3d") else "TM · 350 MHz"
            groups[(row["method"],domain,row["regime"],case)].append(float(row["same_material_state_holdout_sigma"]))
    outcomes = []
    for method in RF_NAME:
        for domain in ("TE", "3D", "TM · 350 MHz"):
            values = {r:[median(v) for (m, physical, stage, _),v in groups.items()
                         if m == method and physical == domain and stage == r] for r in ("R1", "R2", "R3")}
            if all(values.values()):
                outcomes.append({"method":method, "physics":domain,
                                 "median_hold_sigma":{r:median(v) for r,v in values.items()},
                                 "counts_leq_base_sigma":{r:sum(x<=1 for x in v) for r,v in values.items()},
                                 "counts":{r:len(v) for r,v in values.items()}})
    return outcomes


def write_taxonomy(path, rf, comparisons):
    rows = ["# 失效机制与观察到的边界", "", "同一真材的新负载 RF 误差先在每件内跨频取中位，再按独立材料汇总。每格为 RMS/σ，括号为低于一倍共同接收噪底的材料数。数值参照为 40 ms 复噪声。", "",
            "| RF 方法 | 物理场景 | 温和 R1 | 强耦合共享 R2 | 目标期跳变 R3 |", "|---|---|---:|---:|---:|"]
    for r in rf:
        cells = [f"{r['median_hold_sigma'][reg]:.3g} ({r['counts_leq_base_sigma'][reg]}/{r['counts'][reg]})"
                 for reg in ("R1", "R2", "R3")]
        values = [RF_NAME[r["method"]], r["physics"], *cells]
        rows.append("| " + " | ".join(values) + " |")
    rows.extend(("", "对应的材料与独立波比较按以下口径读取。数值为相对同场景对照算出的逐母体差，正数表示该方法误差较大。两侧都通过留出网格收敛检查才比较波。置信区间按物体重采样，独立样本量较小。", "",
                 "| 场景 | 对照 | 被比较的方法 | 量 | 较好/配对件数 | 中位差及 95% 区间 |",
                 "|---|---|---|---|---:|---:|"))
    shown = {"native_five", "per_port_refresh", "shared_m_seven", "deep_plain", "deep_fixed", "deep_adaptive",
             "stale_solt", "immediate_joint", "fisher_joint", "four_0p5", "four_1p0", "shallow", "shallow_profile"}
    model_names = {"full":"完整物理", "point":"耦合点偶极", "drop_feedback":"删端口反馈",
                   "drop_long":"删直接纵向项", "drop_cross":"删跨极化增量"}
    for layer in ("rf", "forward", "same_wave_rf", "solvers"):
        for r in comparisons.get(layer, []):
            if r["metric"] not in ("rel_l2", "h2_sigma"):
                continue
            front, model, method = r["comparison"].split("/")
            if (layer == "rf" and front not in shown) or (layer == "solvers" and front != "native_five"):
                continue
            labels = {
                "rf": RF_NAME[front],
                "forward": model_names[model],
                "same_wave_rf": f"固定五态 GLS · {METHOD_NAME[method]}",
                "solvers": METHOD_NAME[method],
            }
            label = labels[layer]
            lo, hi = r["percentile_interval"]
            vals = [f"{r['physics']} {r['regime']}", r["reference"], label,
                    "材料 Rel-L2" if r["metric"] == "rel_l2" else "H2 / σ",
                    f"{r['trial_lower']}/{r['count']}", f"{r['median_trial_minus_reference']:+.3g} [{lo:+.3g}, {hi:+.3g}]"]
            rows.append("| " + " | ".join(vals) + " |")
    rows.extend(["", "[逐类数学机制及来源](../FAILURE_MECHANISMS_ZH.md) · [逐件原始结果](UNIFIED_MAIN_TABLE.csv)"])
    path.write_text("\n".join(rows)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--progress", action="store_true")
    a = p.parse_args()
    target = HERE/"tables" if not a.progress else OUT/"progress/tables"
    master = read_table(target/"UNIFIED_MAIN_TABLE.csv")
    if not a.progress and len(master) != 696:
        raise ValueError("The final matched comparison needs 624 vector and 72 scalar runs")
    rf = rf_tradeoffs(read_table(OUT/"rf/mechanisms.csv")+read_table(OUT/"rf_tm/mechanisms.csv"))
    groups = material_comparisons(master)
    write_taxonomy(target/"FAILURE_MODE_TAXONOMY.md", rf, groups)
    stats = (OUT/"progress" if a.progress else OUT)/"paired_outcomes.json"
    stats.write_text(json.dumps({"RF fixation":rf, "material_pairings":groups}, indent=2)+"\n")
    print(f"{len(rf)} RF rows and {sum(map(len, groups.values()))} object-paired contrasts")


if __name__ == "__main__":
    main()
