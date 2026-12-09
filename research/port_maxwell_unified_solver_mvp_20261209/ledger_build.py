"""Rebuild the cross-study ledger from immutable per-object source tables."""
import argparse
import ast
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT / "research"
P1 = RESEARCH / "paper1_unified_benchmark_20261208"
V51 = ROOT / ".artifacts/port_maxwell_20261203/report_v5"
PFC = RESEARCH / "port_maxwell_pfc_ie_20261209"
PRS = RESEARCH / "port_maxwell_prsom_material_subspace_20261209"
PRS_DATA = ROOT / ".artifacts" / PRS.name
PAR = RESEARCH / "port_maxwell_parasitic_ceiling_break_20261209"
HW = RESEARCH / "port_maxwell_hardware_bench_20261209"


def convert(v):
    if v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return int(v) if v.lstrip("-").isdigit() else float(v)
    except ValueError:
        return v


class SourceTables:
    def __init__(self):
        self.files = {}

    def ref(self, path):
        name = str(path.relative_to(ROOT))
        if name not in self.files:
            self.files[name] = {"bytes": path.stat().st_size}
        return name

    def json(self, path):
        self.ref(path)
        return json.loads(path.read_text())

    def csv(self, path):
        name = self.ref(path)
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            rows = [{k: convert(v) for k, v in row.items()} for row in reader]
            self.files[name].update(data_rows=len(rows), columns=reader.fieldnames)
            return rows


def take(row, *keys):
    return {key: row[key] for key in keys if row.get(key) is not None}


def imaging_family(source_domain):
    domain = {"3D": "3D PEC", "2D TE": "TE"}.get(source_domain, source_domain)
    family = {"3D PEC": "3D PEC", "TE": "2D TE", "TM Strong": "2D TM", "TM Classic": "2D TM"}[domain]
    return {"domain": domain, "physics_family": family, "source_domain": source_domain}


def imaging_row(study, domain, mother, obs, method, source, index, metrics, fitting):
    return dict(study=study, **imaging_family(domain), mother=mother, observation=obs, method=method,
                source=source, source_record=index, metrics=metrics, fit=fitting)


def fields(row, mapping):
    return {k: row[v] for k, v in mapping.items() if row.get(v) is not None}


def imaging(t):
    rows = []
    path = P1 / "tables/UNIFIED_MAIN_TABLE.csv"
    for n, r in enumerate(t.csv(path), 1):
        domain = r["physics"] if r["physics"] != "TM" else "TM " + r["regime"]
        metric = fields(r, dict(material_l2="rel_l2", inside_l2="inside_rel_l2", background_rms="outside_rms"))
        metric.update(take(r, "iou", "h1_sigma", "h2_sigma", "h1_rms", "h2_rms", "both_wave_pass",
                           "h1_reference_step_sigma", "h2_reference_step_sigma"))
        fit = take(r, "fit_limit_s", "fit_wall_s", "fit_cpu_s", "last_candidate_s", "current_vna_time_s", "stop", "status")
        row = imaging_row("v51", domain, r["mother"], r["source_observation"], r["solver"], t.ref(path), n, metric, fit)
        row.update(take(r, "calibration", "regime", "model", "parent_observations"))
        rows.append(row)
    for kind in ("ideal", "exact", "shift_control/ideal"):
        path = PFC / "results" / kind / "scored.csv"
        for n, r in enumerate(t.csv(path), 1):
            family = {"TM": "TM Strong", "PEC": "3D", "TE": "TE"}[r["family"]]
            mother = r["case"].split("_")[0] if r["family"] == "TM" else r["case"]
            metric = fields(r, dict(material_l2="material", inside_l2="inside", background_rms="background"))
            metric.update(take(r, "iou", "h1_clean_sigma", "h2_clean_sigma", "h1_obs_sigma", "h2_obs_sigma",
                                "h1_clean_rms", "h2_clean_rms", "h1_obs_rms", "h2_obs_rms", "h1_n", "h2_n"))
            fit = take(r, "budget_s", "fit_limit_s", "wall_s", "cpu_s", "selected_wall_s", "stop", "audited")
            obs = ast.literal_eval(r["train_ids"]) if isinstance(r.get("train_ids"), str) else None
            row = imaging_row("pfc", family, mother, obs, r["method"], t.ref(path), n, metric, fit)
            row.update(source_domain=r["family"], view=r["case"], table=kind, **take(r, "plane", "point", "native_sigma"))
            rows.append(row)
    path = PRS / "paired_results.csv"
    obs = {r["object_id"]: r for r in t.csv(PRS / "observations.csv")}
    for n, r in enumerate(t.csv(path), 1):
        domain = r["domain"]
        metric = take(r, "material_l2", "inside_l2", "background_rms", "iou", "h1_sigma", "h2_sigma",
                      "h1_clean_sigma", "h2_clean_sigma", "mesh_qualified", "both_waves_pass",
                      "affine_tail_interior", "linear_tail_interior", "candidate_current_interior")
        fit = take(r, "fit_wall_s", "fit_cpu_s", "paid_candidate_s", "train_rms_sigma", "train_objective", "stop")
        fit["budget_s"] = 20
        row = imaging_row("prsom", domain, r["mother"], obs[r["mother"]]["observation_id"], r["method"],
                          t.ref(path), n, metric, fit)
        row.update(parent_observations=obs[r["mother"]]["parent_or_note"], legal_path=obs[r["mother"]]["path"])
        rows.append(row)
    for name in ("scored_objects.csv", "pattern_sensitivity.csv", "pattern_sensitivity_bracket.csv",
                 "pattern_sensitivity_budget120.csv"):
        path = PAR / "evidence" / name
        for n, r in enumerate(t.csv(path), 1):
            metric = fields(r, dict(material_l2="rel_l2", inside_l2="inside_rel_l2", background_rms="bg_rms"))
            metric.update(take(r, "iou", "h1_clean_norm", "h2_clean_norm", "h1_noisy_norm", "h2_noisy_norm",
                                "h1_clean_rms", "h2_clean_rms", "h1_contrast_rms", "h2_contrast_rms", "near_full"))
            fit = fields(r, dict(acquisition_s="time_s", optimizer_wall_s="seconds"))
            fit.update(take(r, "nfev", "max_nfev", "target_integration_s", "virtual_seconds", "fit_success", "stop"))
            replay = "" if name == "scored_objects.csv" else "replay_"
            observation = f"{r['object_id']}_f100_{replay}{r['condition']}"
            row = imaging_row("parasitic", r["kind"].upper(), r["object_id"], observation,
                              r["method"], t.ref(path), n, metric, fit)
            row.update(take(r, "condition", "specimen", "grid", "p", "k", "ron", "loss", "snr", "regime", "type"))
            rows.append(row)
    return rows


def current_pair_checks(rows):
    """Count independent matched mothers for each reported solver contrast."""
    cells = defaultdict(dict)
    for row in rows:
        key = row["variant"], row["domain"], row["grid"], row["budget_s"], row["noise_lane"]
        arm = (row["method"], row["mother"])
        if arm in cells[key]:
            raise ValueError(f"Duplicate paid endpoint {key} {arm}")
        if row.get("paid_candidate_s") is not None and row["paid_candidate_s"] > row["budget_s"]:
            raise ValueError(f"Unpaid material {key} {arm}")
        cells[key][arm] = row

    results = []
    fields = ("material_l2", "iou", "h1_sigma", "h2_sigma")
    for (variant, domain, grid, budget, noise), table in sorted(cells.items()):
        methods = {m for m, _ in table}
        mothers = sorted({mother for _, mother in table})
        for control in sorted(methods & {"zero_loose", "zero_jacobi_loose", "zero_woodbury", "zero_tight4", "classic"}):
            for method in sorted(methods - {control}):
                pairs = [(table[method, mother], table[control, mother]) for mother in mothers
                         if (method, mother) in table and (control, mother) in table]
                matched = [(a, b) for a, b in pairs if all(a.get(k) is not None and b.get(k) is not None for k in fields)]
                both_qualified = [(a, b) for a, b in matched if a.get("mesh_qualified") and b.get("mesh_qualified")]
                def measure(sample):
                    if not sample:
                        return None
                    return {k: {"arm_median": median(a[k] for a, b in sample),
                                "control_median": median(b[k] for a, b in sample),
                                "median_paired_change": median(a[k] - b[k] for a, b in sample),
                                "strict_improvements": sum((a[k] > b[k]) if k == "iou" else (a[k] < b[k])
                                                           for a, b in sample)}
                            for k in fields}
                both_wave_keys = ("material_l2", "h1_sigma", "h2_sigma")
                results.append(dict(variant=variant, domain=domain, grid=grid, budget_s=budget, noise_lane=noise,
                                    arm=method, control=control, source_pairs=len(pairs), scored_pairs=len(matched),
                                    metrics=measure(matched), both_mesh_qualified_pairs=None if domain.startswith("TM") else len(both_qualified),
                                    both_mesh_qualified_metrics=measure(both_qualified),
                                    strict_joint_improvements=sum(all(a[k] < b[k] for k in both_wave_keys)
                                                                  for a, b in matched)))
    return results


def build(current=None, hardware=None):
    t = SourceTables()
    rows = imaging(t)
    for name in ("port_maxwell_main_report_v51.pdf", "port_maxwell_main_report_v51.tex",
                 "port_maxwell_report_v5.pdf"):
        t.ref(V51 / name)
    report = (V51 / "port_maxwell_main_report_v51.tex").read_text()
    v51_tables = []
    for match in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", report, flags=re.S):
        lines = match.group().splitlines()
        labels = [line.strip() for line in lines if line.strip().startswith(r"\caption{")]
        if labels:
            v51_tables.append({"source_line": report.count("\n", 0, match.start()) + 1,
                               "caption_tex": labels[0], "rows_tex": [line.strip() for line in lines if "&" in line]})
    pfc_summary = t.json(PFC / "results/summary.json")
    evidence = {
        "v51_primary_tables": v51_tables,
        "pfc_fit_paired": pfc_summary["fit"],
        "pfc_noise_paired": pfc_summary["linear"],
        "pfc_shift_control": pfc_summary["shift_only_control"],
        "pfc_eiv_diagnostics": t.csv(PFC / "results/ideal/noise.csv"),
        "v51_formula_audit": t.json(V51 / "v51_formula_audit.json"),
        "pfc_spectral": pfc_summary["spectrum"],
        "pfc_independent_wave_replay": t.csv(PFC / "results/ideal/reference.csv"),
        "pfc_cavity": t.csv(PFC / "results/cavity_mechanism.csv"),
        "prsom_decision": t.json(PRS / "decision.json"),
        "prsom_phase": t.json(PRS_DATA / "phase_audit/strong_tm_phase.json"),
        "prsom_voxel_step": [t.json(PRS_DATA / "dual_audit" / f"pec_voxel_{side:02}.json") for side in (14, 20, 24, 32)],
    }
    tensor_check = HERE / "ledger_tensor_replay.json"
    if tensor_check.is_file():
        evidence["current_14cubed_independent_tensor_replay"] = t.json(tensor_check)
    for name in ("rank", "timing", "radiative_paths", "scored_pairs", "h2_modulation", "optimization_audit"):
        evidence["parasitic_" + name] = t.csv(PAR / "evidence" / (name + ".csv"))
    # Fixed hidden loads can be eliminated once, so all codes then see the same
    # reciprocal (active + switched) network; observing K codes also limits row count.
    evidence["sparse_parasitic_scope"] = {
        "rank_source": t.ref(PAR / "evidence/rank.csv"),
        "old_3d_aperture": {"physical_modes": 12, "active_switched_pairs": [[2, 10], [4, 8]],
                           "anchor": "empty", "codes": 60, "snr_reference_db": 65,
                           "scheme": "internal_ternary", "numeric_real_rank": [156, 156],
                           "thermal_effective": [29, 38], "tolerance_effective": [29, 37]},
        "finite_wall_upper_bound": "min(K*p*(p+1), (p+h)*(p+h+1), real_material_dimension)",
        "p": "active complex reciprocal ports", "h": "independently switched internal ports",
        "smaller_wall_bounds_before_K_or_material_limit": [
            {"active": p, "switched": h, "upper_bound": (p+h)*(p+h+1)}
            for p in (2, 4) for h in (0, 2, 4, 6)],
        "scope": "Smaller-wall bounds are structural, not measured effective ranks or scored reconstructions. "
                 "Historical 4/6 counts held materials. Bench repeats reuse the same six 3D materials."}
    for name in ("touchstone_replay", "series_dwell", "layout_margin"):
        evidence["hardware_" + name] = t.json(HW / "results" / (name + ".json"))
    evidence["hardware_sweep"] = t.csv(HW / "results/sweep.csv")
    full_hw = t.json(HW / "results/summary.json")
    evidence["hardware_counterexamples"] = {k: full_hw[k] for k in ("series", "controls", "isolation")}
    counts = {s: sorted({r["mother"] for r in rows if r["study"] == s}) for s in ("v51","pfc","prsom","parasitic")}
    if [len(v) for v in counts.values()] != [21,17,21,12] or len(set.union(*(set(v) for v in counts.values()))) != 33:
        raise ValueError("Source material registry changed")
    current_rows = []
    if current:
        current_rows = t.csv(current) if current.suffix == ".csv" else t.json(current)
        if isinstance(current_rows, dict):
            current_rows = current_rows["rows"]
        for index, row in enumerate(current_rows, 1):
            row.update(imaging_family(row["domain"]), source=t.ref(current), source_record=index)
            if row["mother"] not in counts["prsom"]:
                raise ValueError(f"Unknown solver mother {row['mother']}")
        audit_path = current.parent / "delivery_audit.json"
        if audit_path.is_file():
            completed = t.json(audit_path)
            if completed["endpoint_rows"] == len(current_rows):
                evidence["current_execution_audit"] = completed
    bench = t.json(hardware) if hardware else None
    if bench:
        bench["phase_a"]["physics_family"] = "RF circuit"
        bench["phase_a"]["frequency_scope"] = "2.4–3.5 GHz simulated circuit sweep"
        for name, stage in bench["phase_b"].items():
            stage["physics_family"] = "3D PEC"
            stage["apparatus_family"] = "RF circuit"
            stage["source_record_type"] = "per-object CSV rows in acquisition folder"
            source = ROOT / ".artifacts" / HERE.name / "hardware" / name / "object_metrics.csv"
            original = t.csv(source)
            if len(original) != len(stage["scores"]):
                raise ValueError(f"Inconsistent hardware endpoints {name}")
            for index, (old, row) in enumerate(zip(original, stage["scores"], strict=True), 1):
                identity = (row["independent_object_id"], row["condition"])
                if identity != (old["independent_object_id"], old["condition"]) or identity[0] not in counts["parasitic"]:
                    raise ValueError(f"Unmatched hardware endpoint {name} {identity}")
                row.update(physics_family="3D PEC", mother=identity[0], source=t.ref(source), source_record=index)
    return {"schema_version": 3, "source_files": t.files,
            "physical_families": {"2D TM": "Classic / Strong are paired material cohorts within scalar TM",
                                  "2D TE": "two-component electric field",
                                  "3D PEC": "single-PEC imaging geometry; total ports and switched ports retained per source",
                                  "RF circuit": "historical 0.5–4 GHz; current Phase A 2.4–3.5 GHz"},
            "counting": {"mothers_per_study": counts, "unique_imaging_mothers": 33,
                         "separate_closed_cavity_mechanism_mothers": sorted({r["mother"] for r in evidence["pfc_cavity"]}),
                         "separate_synthetic_dut_ids": [f"pmhw09_n{n}_dut{i}" for n in (2,4) for i in (1,2,3)],
                         "measured_physical_specimens": 0},
            "current_grid_conventions": {
                "2D TE": {"global_grid": [64, 64], "field_roi": [28, 28], "material_chart": [33, 33],
                          "reported_grid": "global grid side", "local_field_grid": "field ROI side", "material_parameters": 1089},
                "2D TM": {"fit_grid": [32, 32], "reported_grid": "fit material raster side",
                          "material_channels": "real or real+loss according to each frozen box"},
                "3D PEC": {"field_grid_side": [14, 20], "reported_grid": "field grid side",
                           "real_tensor_chart_parameters": 552, "free_coordinates": "logged per normal solve"}},
            "units": {"material_l2":"relative norm on source material space",
                      "iou":"source threshold intersection/union", "h1_sigma":"noisy held RMS/complex sigma",
                      "h1_obs_sigma":"noisy held RMS/complex sigma", "h1_clean_sigma":"clean forward bias RMS/complex sigma",
                      "h1_clean_norm":"clean error RMS / RMS of clean target minus empty signal",
                      "h1_noisy_norm":"noisy held RMS / RMS of clean target minus empty signal",
                      "h2":"same denominator as corresponding h1 column; frequencies and held geometry follow contract",
                      "fit_limit_s":"solver wall cap", "budget_s":"paid incumbent prefix/cap",
                      "acquisition_s":"instrument measurement budget including switching",
                      "current_vna_time_s":"VNA acquisition; independent of solver wall",
                      "optimizer_wall_s":"actual inverse runtime; excludes separately reported virtual-stage time",
                      "source_record":"1-based source row; CSV header excluded, JSON arrays indexed from row one",
                      "scores_absent":"field unavailable/inapplicable; never a measured zero"},
            "imaging_rows": rows,"evidence": evidence,
            "current_solver_rows": current_rows,
            "current_solver_paired_checks": current_pair_checks(current_rows),
            "current_hardware": bench}


def write_current_section(ledger, report):
    rows = ledger["current_solver_rows"]
    paired = ledger["current_solver_paired_checks"]
    mothers = {r["mother"] for r in rows}
    native = sum(r["variant"].startswith("main") for r in rows)
    keys = ("material_l2", "h1_sigma", "h2_sigma")

    def triple(row):
        return " / ".join(f"{row[k]:.3f}" for k in keys)

    text = ["## 本轮规范求解器", "",
            f"总计 {len(rows)} 条已评分端点，含名义 {native} 条、改变噪声尺度 {len(rows)-native} 条，"
            f"共用 {len(mothers)} 件旧母材料。12 s 与 20 s 是同一付费运行的前缀。"
            "两独立原波用原封存噪声尺度评分，同档合成留出重放在 JSON 内另列。", "",
            "真时钟、选解和原波核对通过 " + str(ledger["evidence"].get("current_execution_audit", {}).get(
                "verified_prefix_pairs", "未登记")) + " 个实际前缀对。使用同一原波的重复网格没有增加独立样本。", "",
            "### 名义观测", "",
            "每格依次为六件或对应族全部母体的材料 L2、H1/σ、H2/σ 中位数。右列按同一母体三项均严格改善计。", "",
            "|物理族|正演网格|时间|松 CG|紧 CG 10⁻³|紧 CG 10⁻⁴|精确 Woodbury|10⁻⁴ 对 Woodbury 联合胜数|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for row in rows:
        if row["variant"].startswith("main"):
            groups[row["domain"], row["grid"], row["budget_s"]].append(row)
    for (domain, grid, budget), group in sorted(groups.items()):
        info = []
        for method in ("zero_loose", "zero_tight3", "zero_tight4", "zero_woodbury"):
            arm = [r for r in group if r["method"] == method]
            info.append(triple({k: median(r[k] for r in arm) for k in keys}))
        test = next(t for t in paired if t["domain"] == domain and t["grid"] == grid and t["budget_s"] == budget
                    and t["variant"].startswith("main") and t["arm"] == "zero_tight4" and t["control"] == "zero_woodbury")
        text.append(f'|{domain}|{grid}|{budget:g} s|' + "|".join(info)
                    + f'|{test["strict_joint_improvements"]}/{test["scored_pairs"]}|')

    text.extend(["", "### 最初的 14³、20 s 六件物体逐件回放", "",
                 "|母体|松 CG|紧 CG 10⁻⁴|精确 Woodbury|", "|---|---:|---:|---:|"])
    by_mother = defaultdict(dict)
    for r in groups["3D PEC", 14, 20]:
        by_mother[r["mother"]][r["method"]] = r
    for mother, methods in sorted(by_mother.items()):
        text.append(f"|{mother}|" + "|".join(triple(methods[k]) for k in ("zero_loose", "zero_tight4", "zero_woodbury")) + "|")

    text.extend(["", "### 含筛选成本的 EIV 门", "",
                 "20 s 冻结阈值 0.5。各行按同一母体、同噪声原始波、同网格与空腔 10⁻⁴ 紧 CG 配对。"
                 "门回退后实际使用普通 Born。三指标的严格改善按 L2 / H1 / H2 计。", "",
                 "|族|网格|训练噪声 σ|实际选 PF|相对空腔逐项改善|三项同时改善|", "|---|---:|---:|---:|---:|---:|"])
    for t in paired:
        if t["arm"] != "pf_gated" or t["control"] != "zero_tight4" or t["budget_s"] != 20 or t["noise_lane"] == "native":
            continue
        gated = [r for r in rows if r["method"] == "pf_gated" and r["budget_s"] == 20 and r["domain"] == t["domain"]
                 and r["grid"] == t["grid"] and r["noise_lane"] == t["noise_lane"]]
        selected = sum(r["initializer_used"] == "pf_born" for r in gated)
        wins = " / ".join(str(t["metrics"][k]["strict_improvements"]) for k in keys)
        n = t["scored_pairs"]
        noise = {"mid": "0.001", "high": "0.01"}[t["noise_lane"]]
        text.append(f'|{t["domain"]}|{t["grid"]}|{noise}|{selected}/{n}|{wins}|{t["strict_joint_improvements"]}/{n}|')
    text.extend(["", "14³ 的 20 s，紧 CG 10⁻⁴ 与 Woodbury 的累计材料正规求解中位约为 0.026 / 0.048 s，"
                 "父进程墙钟中位为 20.060 / 20.051 s。两者名义预算相同，全波候选和拒步仍占绝大多数时间。"
                 "单步边界采用另外的固定切线、明确自由集和独立时钟。各族全部臂与评分资格逐件见附表。"
                 "[全臂端点](RESULTS_ZH.md) · [计时边界](CROSSOVER_ZH.md) · [对照与裁决](REVIEW_ASTRA_ZH.md)"])
    start = "<!-- CURRENT-SOLVER-START -->"
    end = "<!-- CURRENT-SOLVER-END -->"
    block = start + "\n" + "\n".join(text) + "\n" + end
    source = report.read_text()
    if start in source and end in source:
        a, rest = source.split(start, 1)
        _, b = rest.split(end, 1)
        report.write_text(a + block + b)
    else:
        marker = "## 逐物体对照索引"
        if marker not in source:
            raise ValueError("Cannot locate the ledger report insertion point")
        report.write_text(source.replace(marker, block + "\n\n" + marker, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_results = ROOT / ".artifacts" / HERE.name / "solver_results.json"
    parser.add_argument("--current", type=Path, default=default_results if default_results.is_file() else None,
                        help="task 3 per-object/prefix CSV or JSON")
    parser.add_argument("--hardware", type=Path, default=HERE / "MVP_BENCH.json", help="task 3 hardware summary JSON")
    parser.add_argument("--out", type=Path, default=HERE / "master_ledger.json")
    parser.add_argument("--report", type=Path, help="refresh the current-solver tables in an existing Chinese ledger")
    a=parser.parse_args()
    ledger=build(a.current.resolve() if a.current else None,a.hardware.resolve() if a.hardware else None)
    a.out.write_text(json.dumps(ledger,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    if a.report and ledger["current_solver_rows"]:
        write_current_section(ledger, a.report)
    print("source imaging rows",dict(Counter(r["study"] for r in ledger["imaging_rows"])),
          "task 3 rows",len(ledger["current_solver_rows"]))


if __name__ == "__main__":
    main()
