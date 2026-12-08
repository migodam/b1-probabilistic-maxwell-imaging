"""Register reused, single-frequency views and the new solve/score entry points."""

import argparse
import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = "research/port_maxwell_prsom_material_subspace_20261209"
ARTIFACTS = ".artifacts/port_maxwell_prsom_material_subspace_20261209"
RELEASE = ("https://github.com/migodam/b1-probabilistic-maxwell-imaging"
           "/releases/tag/port-maxwell-prsom-material-subspace-20261209")
VIEW = {
    "paper1_unified_tm_masked_20261208": ("TM", 9),
    "paper1_unified_te_20261208": ("TE", 6),
    "paper1_unified_pec_20261208": ("PEC", 6),
}
MARKER = "<!-- PM_PRSOM_MATERIAL_SUBSPACE_20261209 -->"


def inventory(handbook):
    cases = []
    with (handbook / "OBSERVATIONS.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] not in VIEW:
                continue
            family, _ = VIEW[row["dataset"]]
            if family != "TM" and row["version"] != "R1":
                continue
            identifier = row["observation_id"]
            suffix = "350MHz" if family == "TM" else "T100"
            cases.append(dict(dataset=f"pmprsom_{family.lower()}_20261209", object_id=row["object_id"],
                              observation_id=f"pmprsom__{identifier}__{suffix}", version=suffix,
                              path=row["path"], parent_or_note=f'{identifier}; {row["parent_or_note"]}'))
    for family, count in VIEW.values():
        observed = [r for r in cases if r["dataset"].split("_")[1] == family.lower()]
        if len(observed) != count or len({r["object_id"] for r in observed}) != count:
            raise ValueError(f"Parent observation inventory differs for {family}")
    return cases


def append_rows(path, rows):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        columns = next(reader)
        key = (0, 2) if path.name == "OBSERVATIONS.csv" else (0,)
        existing = {tuple(row[i] for i in key) for row in reader if len(row) == len(columns)}
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for row in rows:
            if len(row) != len(columns):
                raise ValueError(f"Unexpected {path.name} column count")
            if tuple(row[i] for i in key) not in existing:
                writer.writerow(row)


def register(handbook):
    cases = inventory(handbook)
    cohorts = [
        ("tm", "二维 TM", "原 W2 经典四件和 P0-4 强散射五件", "350 MHz 12×12，425 MHz 和首4端口留出"),
        ("te", "二维 TE", "六件连续母几何，椭圆尖角开缝环均两件", "R1 T100 单频，双留出守恒 FVM"),
        ("pec", "单 PEC 面三维全矢量", "六件各向异性双体", "R1 T100 单频，双留出独立谱参考"),
    ]
    append_rows(handbook / "COHORTS.csv", [
        (f"pmprsom_{key}_20261209", "Inv_SLAM 父全波和带噪原波的冻结视图", kind, count,
         contract, RELEASE, "单频训练波、已知固定网络、空腔及几何",
         "已曝光材料的机制回放，封存后读 H1/H2 和真材料", ARTIFACTS, STUDY,
         "observations.csv", "score_campaign.py", f"{STUDY}/PROTOCOL_ZH.md")
        for key, kind, count, contract in cohorts
    ])
    columns = ("dataset", "object_id", "observation_id", "version", "path", "parent_or_note")
    append_rows(handbook / "OBSERVATIONS.csv", [[r[k] for k in columns] for r in cases])
    append_rows(handbook / "OPERATORS.csv", [
        ("pmprsom_current_20261209", "prsom_fit; prsom_fit_tm", "CPU",
         "保留隐藏端接的接收约化，数据驱动局域极化 Krylov 电流",
         "原波审核、局域基、终点电流与投影误差", f"{STUDY}/prsom.py", f"{STUDY}/prsom.py"),
        ("pmprsom_material_20261209", "vector_fit; tm_fit; audit_dual.py", "CPU",
         "互易材料行空间 Woodbury 与单频 Takagi 主块延拓",
         "实际正则和自由集，端口维数、网格、误差与付费时间", f"{STUDY}/material_subspace.py",
         f"{STUDY}/material_subspace.py"),
    ])
    readme = handbook / "README.md"
    if MARKER not in readme.read_text(encoding="utf-8"):
        with readme.open("a", encoding="utf-8") as handle:
            handle.write(f"""

{MARKER}
## 端口约化电流与互易材料空间

查找 `pmprsom_tm_20261209`、`pmprsom_te_20261209`、`pmprsom_pec_20261209`。21 件已封存材料复用原单频带噪波，对照 PR-SOM、端口 Woodbury、Takagi 与四种旧后端。保存双留出、投影电流和单线程成本。

[报告](../port_maxwell_prsom_material_subspace_20261209/index.html) · [复现](../port_maxwell_prsom_material_subspace_20261209/handoff.html)
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handbook", type=Path, default=ROOT / "research/experiment_handbook")
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.inventory:
        rows = inventory(args.handbook)
        with args.inventory.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        register(args.handbook)


if __name__ == "__main__":
    main()
