"""Register solver noise views and the reused physical and circuit operators."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = f"research/{HERE.name}"
ART = f".artifacts/{HERE.name}"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-unified-solver-mvp-20261209"
GROUPS = {
    "tm": ("二维 TM", 9, "350 MHz，原 12×12 波；未见四端口与 425 MHz"),
    "te": ("二维 TE", 6, "R1 T100，64² 传播，33² 材料；独立守恒 FVM 双留出"),
    "pec": ("3D 单 PEC 面", 6, "R1 T100，14³ 与 20³ 同图表；独立谱双留出"),
}
MARKER = "<!-- PORT_MAXWELL_UNIFIED_SOLVER_MVP_20261209 -->"


def append(path, rows):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        names = next(reader)
        key = (0, 2) if path.name == "OBSERVATIONS.csv" else (0,)
        existing = {tuple(r[k] for k in key) for r in reader if len(r) == len(names)}
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for row in rows:
            ref = tuple(row[k] for k in key)
            if len(row) != len(names):
                raise ValueError(f"Column mismatch {path}")
            if ref not in existing:
                writer.writerow(row)
                existing.add(ref)


def write_inventory(output):
    parents = HERE.parent / "port_maxwell_prsom_material_subspace_20261209" / "observations.csv"
    with parents.open(newline="", encoding="utf-8") as handle:
        base = {r["object_id"]: r for r in csv.DictReader(handle)}
    records = json.loads((ROOT / ART / "solver_results.json").read_text())
    views = []
    for row in records:
        if row["budget_s"] != 20 or row["grid"] == 20 or row["method"] != "zero_tight4":
            continue
        parent = base[row["mother"]]
        family = parent["dataset"].split("_")[1]
        label = row["noise_lane"]
        detail = json.loads((ROOT / row["record_artifact"]).read_text())
        prefix = f"pmunified_{family}_20261209"
        view = f"pmunified__{parent['observation_id']}__{label}"
        comment = f"{parent['observation_id']}; 物理母体保持；训练原波噪声 {label}"
        views.append((prefix, row["mother"], view, label, f"{ART}/{detail['training_packet']}", comment))
    if len(views) != 63 or len({r[1] for r in views}) != 21:
        raise ValueError("Expected 21 unique objects in each of the three noise views")
    hardware = ROOT / ART / "hardware"
    for name in ("phase_b", "phase_b_six", "phase_b_wide"):
        stage = hardware / name
        summary = stage / "object_metrics.csv"
        if not summary.is_file():
            raise FileNotFoundError(summary)
        with summary.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                specimen = row["independent_object_id"]
                method = row["condition"]
                key = f"pmunified__{specimen}__{name}__{method}"
                views.append(("pmunified_switch_20261209", specimen, key, name,
                              f"{ART}/hardware/{name}/legal.npz",
                              "实验 3 同一六件 3D 母材料；同墙四活动端口，真实切换分支"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("dataset", "object_id", "observation_id", "version", "path", "parent_or_note"))
        writer.writerows(views)
    return views


def register(handbook, observations):
    append(handbook / "COHORTS.csv", [
        (f"pmunified_{group}_20261209", "Inv_SLAM 封存单频原波及同方向噪声重放",
         physics, count, band, RELEASE, "原始训练波、公开固定 RF 网络和合法噪声尺度",
         "原母体曾曝光；独立留出与全材料仅离线评分", ART, STUDY,
         "observations.csv", "score_solver.py", f"{STUDY}/PROTOCOL_ZH.md")
        for group, (physics, count, band) in GROUPS.items()
    ] + [("pmunified_switch_20261209", "父全波合成腔与原厂多端口 Touchstone 端接",
           "四活动端口单 PEC 三维", 6, "3.0 GHz 与独立 H2；固定以及两卡或八卡换档",
           RELEASE, "空腔、器件 S 参数、合法切码与新波", "实验 3 同六母体重放，物理台架空白",
           f"{ART}/hardware", STUDY, "observations.csv", "hardware_phase_b.py", f"{STUDY}/MVP_HARDWARE_ZH.md")])
    append(handbook / "OBSERVATIONS.csv", observations)
    append(handbook / "OPERATORS.csv", [
        ("pmunified_dbim_20261209", "solver.vector_fit; solver.tm_fit; run_campaign.py", "CPU 单线程",
         "同原波 DBIM 盒、先验和阻尼，Jacobi CG 与互易 Woodbury 以及原 PF-Born 暖启",
         "真实 12/20 秒前缀与独立波，实际自由集和逐步残差", f"{STUDY}/solver.py", f"{STUDY}/REPRODUCE_ZH.md"),
        ("pmunified_vna_mvp_20261209", "hardware_phase_a.py; hardware_phase_b.py; hardware_switches.py", "CPU",
         "原位两端口校准电路与原厂家 S 参数三态闭合",
         "实测计划、带载合成秩/材料/H1/H2 与 BOM", f"{STUDY}/hardware_phase_b.py", f"{STUDY}/MVP_HARDWARE_ZH.md"),
    ])
    readme = handbook / "README.md"
    if MARKER not in readme.read_text(encoding="utf-8"):
        with readme.open("a", encoding="utf-8") as handle:
            handle.write(f"\n\n{MARKER}\n## Port–Maxwell 统一求解与双支柱首件\n\n")
            handle.write("同一原始波重放松／紧 Jacobi 与 Woodbury，保留已付 12/20 秒端点。"
                         "另附三种原厂开关、同六件单 PEC 母体的寄生墙重放和二口校准券。\n\n")
            handle.write(f"[报告](../{HERE.name}/index.html) · [复现](../{HERE.name}/handoff.html)"
                         f" · [跨实验总账](../{HERE.name}/ledger.html)\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--handbook", type=Path, default=ROOT / "research/experiment_handbook")
    p.add_argument("--inventory", type=Path, default=HERE / "observations.csv")
    p.add_argument("--inventory-only", action="store_true")
    args = p.parse_args()
    rows = write_inventory(args.inventory)
    if not args.inventory_only:
        register(args.handbook, rows)


if __name__ == "__main__":
    main()

