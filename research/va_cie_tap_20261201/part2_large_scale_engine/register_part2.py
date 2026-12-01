"""Register the audited Part 2 data and original-wave operator in the shared handbook."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = "research/va_cie_tap_20261201/part2_large_scale_engine"
PUBLIC = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/"+SITE+"/"
WORKSPACE = ".artifacts/va_cie_tap_20261201/part2_large_scale_engine"


def generated():
    audit = json.loads((HERE/"dataset_multiband"/"ACQUISITION_AUDIT.json").read_text(encoding="utf-8"))
    cohorts = []
    data = (
        ("part2_multiband_6l", "12 独立材料、60 频带、两粗图", "256²→96²/128²，1,2,3,4,6λ。",
         "4 件历史几何和 8 件新几何，公开只有训练观测"),
        ("part2_multiband_8l", "12 独立材料、72 频带", "256²→128²，1,2,3,4,6,8λ。",
         "3 件历史几何和 9 件新几何，公开只有训练观测"),
        ("part2_multiband_dev", "2 独立开发材料、11 频带", "冻结开发几何逐对象补采，256² 同原模型。",
         "已曝光开发，两种低频反证"),
    )
    for name, size, contract, role in data:
        cohorts.append(dict(dataset=name, origin="本项目与 Track A 封存资料", kind="二维标量 TM 仿真",
                            population=size, contract=contract, access="Part 2 原档与复算入口",
                            online_fields="真带噪复 Y、原 mask、频段、收发坐标和噪声尺度",
                            role=role, workspace_dir=WORKSPACE, repo_dir=SITE,
                            reference="DATA_CONTRACT_ZH.md", offline_scoring="dataset_multiband/offline",
                            source=PUBLIC))
    observations = []
    for row in audit["entries"]:
        name = ("part2_multiband_dev" if row["cohort"] == "development" else
                f"part2_multiband_{row['scale']}l")
        for band in row["bands"]:
            frequency = int(band["electrical"])
            note = str(band["source_data"] or "在本轮用同一细格材料新采")
            caption = (f'{frequency}λ，{band["n_tx"]}×{band["n_rx"]}，独立 {band["holdout_n_tx"]} 发，'
                       f'实际训练噪声 {band["actual_relative_noise"]:.3%}；{note}。')
            observations.append(dict(dataset=name, object_id=row["id"],
                                     observation_id=f"{row['id']}__f{frequency:02d}",
                                     version="part2_disk_tm_multiband_20261201",
                                     path=f"dataset_multiband/online/{row['id']}.npz", parent_or_note=caption))
    operations = [
        ("part2_exact_support_vie", "VolumeEngine", "CUDA/CPU",
         "精确非零支撑 Arnoldi、同滞后短 FFT、全域前向与伴随，批量源共用 cuDSS 因子，独立对象可按 CUDA 流错开。",
         "逐源 (10^{-8}) 原残差、冷热总秒、显存、预条件因子、FFT、三角解和跨对象吞吐。",
         "volume_engine.py"),
        ("part2_multiband_cie_dbim", "reconstruct_part2.py", "CUDA",
         "共同 1λ 初始化，锁定/软可见有无外层损耗、NIE、DBIM，多频原物理候选。",
         "每段选择所有已付原场，收集原带噪端口、同步 GPU 成本和验证状态。",
         "reconstruct_part2.py"),
        ("part2_multiband_blind_score", "score_part2.py", "CPU",
         "封存后真实面积投影与原方程独立 16 发复算。",
         "逐源原精度，全图、内部、背景与 IoU，保留干净与带噪的原盲复场。",
         "score_part2.py"),
    ]
    operators = [dict(operator=name, entry=entry, device=device, workload=workload, accounting=accounting,
                      workspace_file=WORKSPACE+"/"+file, repo_file=SITE+"/"+file)
                 for name, entry, device, workload, accounting, file in operations]
    if len(observations) != 143:
        raise ValueError("The acquisition coverage differs from the verified registry")
    return {"COHORTS.csv":cohorts, "OBSERVATIONS.csv":observations, "OPERATORS.csv":operators}


def write_rows(file, entries, *, append):
    keys = ["dataset", "observation_id"] if file.name == "OBSERVATIONS.csv" else [next(iter(entries[0]))]
    fields = list(entries[0])
    old_text = file.read_text(encoding="utf-8") if append else ""
    if append:
        old = csv.DictReader(StringIO(old_text, newline=""))
        if old.fieldnames != fields:
            raise ValueError(f"Table columns differ in {file}")
        prior = {tuple(row[key] for key in keys) for row in old}
        entries = [row for row in entries if tuple(row[key] for key in keys) not in prior]
    delimiter = "\r\n" if append and b"\r\n" in file.read_bytes() else "\n"
    with file.open("a" if append else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator=delimiter)
        if not append:
            writer.writeheader()
        elif entries and not old_text.endswith("\n"):
            stream.write(delimiter)
        writer.writerows(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"registry")
    parser.add_argument("--handbook", type=Path)
    args = parser.parse_args()
    tables = generated()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_rows(args.out/name, rows, append=False)
        if args.handbook:
            write_rows(args.handbook/name, rows, append=True)
    if args.handbook:
        paragraphs = {
            "DATASETS_ZH.md": "Part 2 提供真实 1λ 起点的 6λ–8λ 多频观测。两个末频组各 12 件材料，正式组共有 132 个已审计频带。",
            "OPERATORS_ZH.md": "Part 2 登记精确非零支撑的原无损 VIE，支持复波数辅助因子以及任意切向/伴随的全域恢复。",
            "BASELINES_AND_ERRATA_ZH.md": "Part 2 中作为数值预条件的复移位与作为反演同伦的虚拟吸收按两套物理位置报告。Erlangga CSLP 多重网格原合同和本轮五点直接分解共享对照明确区分。",
        }
        for name, paragraph in paragraphs.items():
            file = args.handbook/name
            mark = "<!-- VA_CIE_PART2_20261201 -->"
            if mark not in file.read_text(encoding="utf-8"):
                with file.open("a", encoding="utf-8") as stream:
                    stream.write(f"\n\n{mark}\n{paragraph} [原报告]({PUBLIC})\n")


if __name__ == "__main__":
    main()
