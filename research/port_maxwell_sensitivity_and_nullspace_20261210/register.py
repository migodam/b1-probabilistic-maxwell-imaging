"""Add the phase replay and tangent views to the existing experiment handbook."""

import argparse
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
STUDY = HERE.name
ROOT = HERE.parents[1]
ART = ROOT / ".artifacts" / STUDY
ROUTE = f"research/{STUDY}"
URL = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{ROUTE}/"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-sensitivity-nullspace-20261210"
MARKER = "<!-- PORT_MAXWELL_SENSITIVITY_AND_NULLSPACE_20261210 -->"


def append_rows(path, key, rows):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        index = reader.fieldnames.index(key)
        known = {row[key] for row in reader}
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for row in rows:
            if row[index] not in known:
                writer.writerow(row)
                known.add(row[index])


def append_note(path, heading, text):
    if MARKER not in path.read_text():
        with path.open("a") as stream:
            stream.write(f"\n\n{MARKER}\n\n## {heading}\n\n{text}\n")


def register(repository):
    book = repository / "research/experiment_handbook"
    rows, views = [], []
    freeze = json.loads((ART / "phase_sweep/freeze.json").read_text())
    origin = "Inv_SLAM 2026-12-10，复用已曝光 pmpc09_3d 六件及 V6.1 原波"
    for window, bundle in freeze["coverage"].items():
        family = f"pmsens10_{window}"
        rows.append([family, origin, "三维被动全波与 Native 5+1 仪表级联", "六件独立合成母体",
                     f"{bundle['snr_db']} dB，四活动口、八寄生、20码、2 Ω、1 dB单程、12秒；幅相表征配对",
                     RELEASE, "fit.npz 的原波、标准波、空场锚与声明端接",
                     "冻结原波的相位敏感度和双物理留出", ROUTE, ROUTE, "PROTOCOL_ZH.md", "phase_sweep.py", URL])
        for index, (obj, observation) in enumerate(zip(bundle["object_ids"], bundle["observation_ids"])):
            for role, version in (("wave", "3.00GHz仪表"), ("H1", "3.00GHz新站"), ("H2", "3.36GHz新码")):
                path = bundle["fit_packet"] if role == "wave" else (
                    f".artifacts/port_maxwell_highq_parasitic_20261209/{bundle['geometry']}/sealed.npz")
                field = "target_raw" if role == "wave" else f"{role.lower()}_raw"
                views.append([family, obj, f"{observation}/phase10/{role}", version, path,
                              f"会话 {index}，数组键 {field}，父仪表观测 {observation}。"])
    with (HERE / "evidence/jacobian_nullspace_decomp.csv").open(newline="") as stream:
        jacobians = list(csv.DictReader(stream))
    family = "pmjac10_216"
    rows.append([family, origin, "3.00 GHz 互易材料切线与正交投影", "六件独立母体，两套三维全波夹具",
                 "216实材料、背景与真值锚、12口／20码／固定四口、归档70 dB与12秒", RELEASE,
                 "无新采集，原70 dB终点与切线在离线证据中复现", "局部结构核、有效秩与真材及误差投影",
                 ROUTE, ROUTE, "PROTOCOL_ZH.md", "jacobian_nullspace.py", URL])
    for row in jacobians:
        identifier = "/".join((family, row["geometry"], row["object_id"], row["anchor"], row["mode"]))
        views.append([family, row["object_id"], identifier, "3.00GHz离线解析切线", row["raw_array_path"],
                      f"父重建 {row['fit_id']}，六个母体按夹具、锚点及端口模式配对。"])
    append_rows(book / "COHORTS.csv", "dataset", rows)
    append_rows(book / "OBSERVATIONS.csv", "observation_id", views)
    append_rows(book / "OPERATORS.csv", "operator", [
        ["port_maxwell_phase_sensitivity", "phase_sweep.py / wave_sensitivity.py", "同机 CPU",
         "冻结 Native 5+1 与已知馈路的相差重放", "面图表与原波、双留出、实计时",
         f"{ROUTE}/phase_sweep.py", f"{ROUTE}/phase_sweep.py"],
        ["port_maxwell_nullspace_216", "jacobian_nullspace.py / astra_rank_certificate.py", "同机 CPU",
         "完整端口、同频加载、固定口的 216 维局部谱", "精确结构上界、实化噪声阈值和核投影",
         f"{ROUTE}/jacobian_nullspace.py", f"{ROUTE}/jacobian_nullspace.py"],
    ])
    append_note(book / "README.md", "三态寄生开关相位公差与单频材料零空间",
                f"查询 pmsens10_closed75、pmsens10_near75、pmsens10_near80、pmjac10_216。"
                f" [报告](../{STUDY}/index.html) · [逐件数据和复现](../{STUDY}/handoff.html)")
    append_note(book / "OPERATORS_ZH.md", "开关相位扰动和实材料 Jacobian",
                f"用冻结仪表复波重放相位误差，用已保存的材料重算单频切线。"
                f" [公式、相位红线和 216 维核分解](../{STUDY}/index.html)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    register(parser.parse_args().repository)


if __name__ == "__main__":
    main()
