"""Append this experiment's verified cohorts, complete observation IDs, and operators."""

import argparse
import csv
import json
from pathlib import Path

STUDY = Path(__file__).resolve().parent.name
KEY = "pm_highq_parasitic_20261209"
ROUTE = f"research/{STUDY}"
HOMEPAGE = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{ROUTE}/"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209"
MARKER = "<!-- PORT_MAXWELL_HIGHQ_PARASITIC_20261209 -->"


def append_rows(path, rows, key):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        keys = {row[key] for row in reader}
        index = reader.fieldnames.index(key)
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for row in rows:
            if row[index] not in keys:
                writer.writerow(row)
                keys.add(row[index])


def append_section(path, heading, message):
    if MARKER not in path.read_text():
        with path.open("a") as stream:
            stream.write(f"\n\n{MARKER}\n\n## {heading}\n\n{message}\n")


def register(repository, studies):
    base = repository / "research" / "experiment_handbook"
    populations, observations = [], []
    for study in studies:
        contract = json.loads((study / "contract.json").read_text())
        summary = json.loads((study / "scores" / "summary.json").read_text())
        if summary["n_expected"] != summary["n_scored"]:
            raise RuntimeError(f"{study.name} is incomplete")
        dataset = f"{KEY}_{study.name}"
        populations.append([
            dataset, "Inv_SLAM 2026-12-09，复用已曝光父轮 pmpc09_3d 六件",
            contract["discretization"], "6 件独立连续介质，硬件配对同一母体",
            f'{contract["coarse_n"]}³逆网／{contract["fine_n"]}³参考，12主模，2/4活动，12秒，H1新站与H2新频',
            RELEASE, "legal.npz：名义端接、合法复波、空场与对象ID；contract.json：SNR与采时",
            "通用单频寄生码直反演、Virtual VNA、固定端接、12口全阵对照", ROUTE, ROUTE,
            "PROTOCOL_ZH.md", "score_window.py", HOMEPAGE,
        ])
        for i, obj in enumerate(contract["observations"]):
            for label in contract["conditions"]:
                observations.append([
                    dataset, obj, f"{obj}/{study.name}/{label}", "f1.00",
                    f"{study.name}/legal.npz", f"Release 复现包键 {label}_raw，首轴 {i}。",
                ])
            for key, hold in (("h1", "f1.00新站"), ("h2", "f1.12新频新码")):
                observations.append([
                    dataset, obj, f"{obj}/{study.name}/{key}", hold,
                    f"{study.name}/sealed.npz", f"离线复波键 {key}_raw，首轴 {i}。",
                ])
    append_rows(base / "COHORTS.csv", populations, "dataset")
    append_rows(base / "OBSERVATIONS.csv", observations, "observation_id")
    append_rows(base / "OPERATORS.csv", [
        ["pm_highq_passive_geometry", "geometry.py", "同机CPU", "三维PEC矢量体积分、模态和被动探针匹配",
         "算子设置、加载波、材料切线、空场校正、独立网格及无源性", f"{ROUTE}/geometry.py", f"{ROUTE}/geometry.py"],
        ["pm_highq_wave_schur_rank", "window.py、link_budget.py、timing.py", "同机CPU",
         "完整器件窗、计驻留材料有效秩、逐码波端全波与共享 Schur",
         "同一材料盒、热噪与端接协方差、逐方法墙钟及RHS",
         f"{ROUTE}/window.py", f"{ROUTE}/window.py"],
        ["pm_highq_native_5p1_bridge", "bridge.py", "同机CPU", "五空场标准、共享密集馈路图表、寄生目标原波",
         "端接表征误差、独立H1/H2、校准和计算时间", f"{ROUTE}/bridge.py", f"{ROUTE}/bridge.py"],
    ], "operator")
    append_section(base / "README.md", "三态寄生端口的耦合与硬件门槛",
                   f"查询以 `{KEY}` 开头的数据族及各物体完整 ID。"
                   f" [报告](../{STUDY}/index.html) · [复现](../{STUDY}/handoff.html)")
    append_section(base / "OPERATORS_ZH.md", "闭腔高 Q 与近场寄生端口算子",
                   f"复用三维矩阵的场切线与原波评分。附闭腔模态一致性、"
                   f"逐码体解及阻抗 Schur、等时间链路预算。 [算子](../{STUDY}/geometry.html)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("studies", type=Path, nargs="+")
    args = parser.parse_args()
    register(args.repository, args.studies)


if __name__ == "__main__":
    main()
