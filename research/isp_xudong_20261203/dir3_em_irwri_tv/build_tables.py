"""Generate the Chinese case table and machine-readable timing ledger."""

import csv
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy


HERE = Path(__file__).resolve().parent
DISPLAY = {
    "tm01__d2p5__a360__n10": "2.5λ 认证闭壳 · 固定损耗",
    "tm01__d2p5__a360__n10__dir3_lossless": "2.5λ 认证闭壳 · 无损",
    "austria_eps7_400MHz__full_fold": "Austria εr=7 · 满环",
    "austria_eps7_400MHz__half_fold": "Austria εr=7 · 180°",
    "strong_weak__full": "分离强弱柱 · 阳性",
    "strong_weak_null__full": "分离强弱柱 · 阴性",
    "closed_shell__full": "闭壳弱核 · 阳性",
    "closed_shell_null__full": "纯壳 · 阴性",
    "fresnel_2001_dielTM_dec8f_2GHz__interleaved": "2001 单柱 2 GHz",
    "fresnel_2001_twodielTM_8f_2GHz__interleaved": "2001 双柱 2 GHz",
    "fresnel_2005_FoamDielIntTM_6GHz__interleaved": "2005 Int 6 GHz",
    "fresnel_2005_FoamDielExtTM_8GHz__interleaved": "2005 Ext 8 GHz",
    "fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01": "2005 Twin 2+4 GHz",
    "fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01": "2005 Int 2+4 GHz",
    "part2_main_0014__6l__probe_4": "0014 内凹腔 · 单频 4λ",
    "part2_main_0012__6l__probe_6": "0012 多环 · 单频 6λ",
    "part2_main_0012__6l__probe_1_3_6": "0012 多环 · 1→3→6λ",
}
SHORT = dict(dbim_tv="DBIM", soft_cie="Soft", hard_cie="Hard", mr_csi="MR",
             irwri_tv="IR-WRI", irwri_air_calibrated="空气校准", irwri_full_wall="延长迭代")
CLASSICAL = ("dbim_tv", "soft_cie", "hard_cie", "mr_csi")
PROMOTION = ("dbim_tv", "soft_cie", "mr_csi")
FOLDS = ("source_only", "receiver_only", "double")


def json_read(path):
    return json.loads(path.read_text())


def csv_read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def show(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def selected(folder):
    path = HERE / folder / "scoring/metrics.csv"
    if not path.is_file():
        return {}, []
    rows = csv_read(path)
    cases = {}
    for row in rows:
        if row["band"] == "pooled" and row["endpoint"] == "selected":
            cases.setdefault(row["case"], {})[row["arm"]] = row
    return cases, rows


def best(arms, metric, allowed=CLASSICAL):
    available = [(number(arms[arm], metric), SHORT[arm]) for arm in allowed
                 if arm in arms and arms[arm]["audit_check"] == "verified"]
    values = [item for item in available if item[0] is not None]
    return min(values) if values else (None, "")


def figure_link(case, folder="gate1"):
    return f"[{DISPLAY[case]}]({folder}/scoring/figures/{case}.png)"


def comparison(arms, key, choices=CLASSICAL):
    benchmark, arm = best(arms, key, allowed=choices)
    current = number(arms["irwri_tv"], key)
    return f"{show(benchmark)} {arm} / {show(current)}".strip()


def verify(primary, primary_rows):
    flags = []
    for case, arms in primary.items():
        measured = arms["irwri_tv"]
        if set(arms) != {*CLASSICAL, "irwri_tv"}:
            raise ValueError(f"Incomplete primary roster for {case}")
        if any(row["audit_check"] != "verified" for row in arms.values()):
            raise ValueError(f"Unverified selected point in {case}")
        test_values = {key: (best(arms, key, allowed=PROMOTION)[0], number(measured, key))
                       for key in (*FOLDS, "relative_l2")}

        def lowers(key, absolute):
            benchmark, challenger = test_values[key]
            return benchmark is not None and challenger is not None and (
                benchmark - challenger >= absolute and challenger <= .9 * benchmark)

        synthetic = test_values["relative_l2"][0] is not None
        shared_gate = (lowers("relative_l2", .05) and lowers("double", .02) and all(
            test_values[key][1] - test_values[key][0] <= .02 for key in FOLDS[:2])) if synthetic else all(
            lowers(key, .02) for key in FOLDS)
        band_rows = [row for row in primary_rows if row["case"] == case and row["arm"] == "irwri_tv"
                     and row["endpoint"] == "selected" and row["band"] != "pooled"]
        flags.append(dict(case=case, cluster=measured["cluster"], group=measured["group"],
                          synthetic=synthetic, promotion_core_metrics_pass=shared_gate,
                          core_metrics=test_values,
                          certificate=[{key: row.get(key, "") for key in ("band", "phi", "vertex_phi", "below_vertex")}
                                       for row in band_rows if row.get("vertex_phi")]))
    return flags


def write_table(primary, primary_rows, diagnostic, probes):
    out = [
        "# Gate-1 逐案原频 VIE 评分",
        "",
        "表中“最强经典 / IR-WRI”前项按指标取本次合法四臂最小值。DBIM 为 DBIM+TV，Soft 为 Soft-Visible CIE，Hard 为 Hard-CIE，MR 为有盒 MR-CSI。晋级另按用户指定的 DBIM、Soft、MR 三臂重算，机器账保留原值。复场为相对 L2。表内端点均按训练 VIE 在截止前选定。",
        "",
        "## 合成材料",
        "",
        "| 观测 | 全图材料 L2 | 原频双未见 | IR-WRI 内部 RMS | IR-WRI 背景 RMS | IR-WRI 支撑 IoU |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case, arms in primary.items():
        cand = arms["irwri_tv"]
        if cand["group"] == "fresnel":
            continue
        fields = [figure_link(case), comparison(arms, "relative_l2"), comparison(arms, "double")]
        fields.extend(show(number(cand, key)) for key in ("inside_rms", "background_rms", "support_iou"))
        out.append("| " + " | ".join(fields) + " |")
    out.extend([
        "",
        "## Fresnel 实物三折",
        "",
        "| 观测 | 未见源 | 未见收 | 双未见 |",
        "|---|---:|---:|---:|",
    ])
    for case, arms in primary.items():
        if arms["irwri_tv"]["group"] == "fresnel":
            out.append("| " + " | ".join([figure_link(case), *(comparison(arms, key) for key in FOLDS)]) + " |")
    out.extend([
        "",
        "## 独立空间见证",
        "",
        "| 条件 | 选点原频 Φ | 认证顶点 Φ | 空腔填充率 | 空腔 IoU | 阳性保真幅 | 阴性／名义阳性 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in primary_rows:
        if row["arm"] != "irwri_tv" or row["endpoint"] != "selected" or row["band"] == "pooled":
            continue
        if row.get("vertex_phi") or row.get("feature_retention") or row.get("negative_to_positive"):
            scores = [show(number(row, key), 5 if key in ("phi", "vertex_phi") else 3) for key in (
                "phi", "vertex_phi", "cavity_fill", "cavity_iou", "feature_retention", "negative_to_positive")]
            out.append("| " + " | ".join([DISPLAY[row["case"]], *scores]) + " |")
    if diagnostic:
        out.extend(["", "## 相同截止时间的敏感性复放", "",
                    "各列为材料 L2／原 VIE 双未见。实物只列双未见。",
                    "", "| 条件 | 原臂 | 空气校准 | 延长迭代 |", "|---|---:|---:|---:|"])
        for case, arms in diagnostic.items():
            values = []
            for row in (primary[case]["irwri_tv"], arms["irwri_air_calibrated"], arms["irwri_full_wall"]):
                material = number(row, "relative_l2")
                field = show(number(row, "double"))
                values.append(field if material is None else f"{show(material)} / {field}")
            out.append("| " + " | ".join([DISPLAY[case], *values]) + " |")
    if probes:
        out.extend(["", "## 大电尺寸探针", "", "每臂 75 秒。多频折将各频复数能量合并。成绩另逐频保留。",
                    "", "| 观测 | 材料 L2（DBIM / IR） | 双未见（DBIM / IR） | 末频双未见（DBIM / IR） |",
                    "|---|---:|---:|---:|"])
        _, p_rows = selected("gate1_probes")
        for case, arms in probes.items():
            last = "4" if case.endswith("_4") else "6"
            final = {r["arm"]: r for r in p_rows if r["case"] == case and r["endpoint"] == "selected"
                     and r["band"] == last}
            ratio = " / ".join(show(number(final[arm], "double")) if arm in final else "—"
                               for arm in ("dbim_tv", "irwri_tv"))
            out.append("| " + " | ".join([figure_link(case, "gate1_probes"), comparison(arms, "relative_l2"),
                                           comparison(arms, "double"), ratio]) + " |")
    out += ["", "[全部逐案及逐频原始 CSV](gate1/scoring/metrics.csv) · [候选选点核验](gate1/scoring/coverage.csv) · [计费](COST_LEDGER.json)"]
    (HERE / "GATE1_CASE_TABLE_ZH.md").write_text("\n".join(out) + "\n")


def ledger_runs(folder):
    readouts = []
    for file in sorted((HERE / folder / "runs").glob("*/*.json")):
        r = json_read(file)
        detail = {k: v for k, v in r.items() if k != "history"}
        timed_events = {
            "pde_setup": "elapsed_wall_s", "pde_wave": "pde_wave_step_wall_s",
            "pde_material": "elapsed_wall_s", "candidate_vie_audit": "elapsed_wall_s"}
        detail["completed_stage_wall_s"] = {
            event: sum(x[key] for x in r["history"] if x["event"] == event)
            for event, key in timed_events.items()}
        wave_keys = ("pde_lu_factor_wall_s", "pde_projection_wall_s", "receiver_schur_wall_s")
        waves = [x for x in r["history"] if x["event"] == "pde_wave"]
        detail["wave_step_components_wall_s"] = {
            key: sum(w[key] for w in waves) for key in wave_keys}
        detail["maximum_wave_nodes"] = max((w["pde_grid_nodes"] for w in waves), default=0)
        detail["completed_wave_calls"] = len(waves)
        detail["deadline_overrun_s"] = max(0., r["elapsed_wall_s"] - r["budget_s"])
        detail["details"] = str(file.relative_to(HERE))
        readouts.append(detail)
    return readouts


def read_optional(path):
    return json_read(path) if path.is_file() else None


def write_ledger(primary, diagnostic, probes, gate):
    basins = [read_optional(HERE / "basin" / case / "summary.json") for case in ("slab", "cylinder")]
    truth = {}
    for path in ("gate0_truth", "gate0_truth_calibrated"):
        truth[path] = [{"file": str(f.relative_to(HERE)), "explicit_hpd": r["explicit_hpd"],
                        "outer_wall_s": r["wall_s"], "outer_cpu_s": r["cpu_s"]}
                       for f in sorted((HERE / path).glob("*.json")) if (r := json_read(f))]
    groups = ("gate1", "gate1_diagnostic", "gate1_probes")
    data = dict(device=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                platform=platform.platform(), python=sys.version.split()[0], numpy=np.__version__,
                scipy=scipy.__version__, blas_threads_per_arm=1,
                item_note="Setup and original training VIE re-solves are charged. Interpreter import and export are outside the wall. Only completed states at or below each cap can be selected. Stage totals cover completed calls; interrupted work remains in elapsed_wall_s.",
                forwards=read_optional(HERE / "gate0_forward/summary.json"), truth=truth,
                basin_summaries=basins,
                runs={name: ledger_runs(name) for name in groups},
                independent_scorers={name: read_optional(HERE / name / "scoring/summary.json") for name in groups},
                primary_cases=len(primary), diagnostic_cases=len(diagnostic), probe_views=len(probes),
                minimum_criteria=gate)
    (HERE / "COST_LEDGER.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    primary, raw = selected("gate1")
    diagnostic, _ = selected("gate1_diagnostic")
    probes, _ = selected("gate1_probes")
    if len(primary) != 14:
        raise SystemExit("The 14 primary cases must finish their independent replay first")
    gate = verify(primary, raw)
    write_table(primary, raw, diagnostic, probes)
    write_ledger(primary, diagnostic, probes, gate)
