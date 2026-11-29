"""Build the Track 3 handbook delta from metadata in frozen training NPZs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOCAL = ".artifacts/hc_cie_parallel_20261129/track3_reciprocity_subspace"
PUBLIC = "research/hc_cie_parallel_20261129/track3_reciprocity_subspace"
URL = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{PUBLIC}/"
SYNTHETIC = "hc_cie_track3_synthetic"
MEASURED = "hc_cie_track3_measured"
MEASURED_RAW = {
    "fresnel_2001": (
        "research/delegated/a2_literature/data/2001_iop_17_6_301",
        "https://doi.org/10.1088/0266-5611/17/6/301",
    ),
    "fresnel_2005": (
        "research/delegated/a2_literature/data/2005_iop_21_6_S09",
        "https://doi.org/10.1088/0266-5611/21/6/S09",
    ),
}
MANITOBA_ZIP = ".artifacts/z_alg_validation/manitoba/Tomographic_Dataset_1.zip"
MANITOBA_MEMBERS = {
    "polyethylene_e": "tomographic_e_phantom.txt",
    "nylon_large": "tomographic_nylon_4p0_inch_diam.txt",
}


def cohort_rows():
    return [
        dict(
            dataset=SYNTHETIC, origin="2016 NIE 文献 Austria 轮廓的 R8 项目复建及项目 SRAP 主队列",
            kind="二维跨网格仿真",
            population="7 个已曝光独立形状。Austria 3 个 εr 共用一形状。SRAP 六材料族各取编号最小对象。共 144 个配对观测。",
            contract=(
                "标量 TM、400 MHz、2 m 方域，等面积圆盘积分。Austria 150²、SRAP 96² 正演，32² 反演。"
                "每几何 20 个固定接收，嵌套 10/18/24/36 源。128² 空场参考总入射均方和固定为 10。"
                "10% 定范数配对复噪声。20 个同合同训练观测逐元素复用。"
            ),
            access="本地分目录的合成训练、留出和真值包。按 SYNTHETIC_INPUTS.md 用项目源码及 R8/LA/SRAP 父档重建。",
            online_fields="data/synthetic/train 仅提供 E、S、Y、mask、shape、kdx 与采集元数据。以训练原物理审计选材。",
            role="曝光形状的配对机制和初值敏感性比较。密度、几何和对比度按材料聚类。",
            workspace_dir=LOCAL, repo_dir=PUBLIC, reference="SYNTHETIC_INPUTS.md",
            offline_scoring="score_track3.py；封存后读 data/synthetic/eval；真值、同色标材料及独立端口",
            source=URL,
        ),
        dict(
            dataset=MEASURED, origin="Institut Fresnel / IOP 与 University of Manitoba EIGOR 实测，项目冻结派生视图",
            kind="二维实测回顾性留出",
            population="至多 6 个不同实物配置。Fresnel 2005 三件、Fresnel 2001 一件、Manitoba 两件。每件两个配对视图，共 12 个。",
            contract=(
                "32² 标量 TM、均匀空气背景、各采集的冻结 ROI。接收半环与带整列留出源的接收半环。"
                "实际通道保留逐源 mask，按端口共址和互易无序对去重。"
                "Fresnel 空场柱谐波照明，Manitoba 逐端口独立金属参考校准。"
            ),
            access="原始实测与派生端口文件仅在本地使用。原始数据按采集方条款取得，详见 MEASURED_INPUTS.md。",
            online_fields="data/measured/train 仅含合法复场及入射、接收、网格、源收坐标和掩码。目标留出复场仅由封存后评分读取。",
            role="已曝光实物的回顾性端口预测。分报未见接收及未见源。无逐像素真实材料评分。",
            workspace_dir=LOCAL, repo_dir=PUBLIC, reference="MEASURED_INPUTS.md",
            offline_scoring="score_track3.py；封存后读本地 data/measured/eval；各掩码分别归一化复场误差",
            source=URL,
        ),
    ]


def read_train_meta(data, domain):
    directory = data / domain / "train"
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as frozen:
            meta = json.loads(str(frozen["meta"]))
        if meta["case"] != path.stem:
            raise ValueError(f"Training metadata ID disagrees with basename: {path}")
        yield path, meta


def synthetic_parent(meta):
    object_id, observation = meta["object_id"], meta["old_observation_id"]
    if object_id == "austria":
        geometry = f"r8_austria 的未旋转 Austria 轮廓，εr={meta['eps']:g} 为配对条件。"
        if observation and observation.startswith("la180_"):
            family, folder = "la_legacy12", "research/limited_aperture_routed_dr_20261120/.runs/public"
        elif observation:
            family, folder = "srap_dev", "research/srap_cie_array_study_20261121/data/public"
    else:
        geometry = f"srap_main24/{object_id} 既有材料，保留原材料种子。"
        if observation:
            family, folder = "srap_main24", "research/srap_cie_array_study_20261121/data/public"
    if observation:
        transfer = ("逐元素复用 E、S、Y" if meta["training_observation_archived"]
                    else "复用旧十源列、接收阵与白噪声前缀定义，按本条件细网正演并重新定范数")
        return f"{geometry} {transfer}。父观测 {family}/{observation}，本地 {folder}/{observation}.npz。"
    if meta["geometry"] == "offset_txrx":
        return f"{geometry} 新偏置视图，共用原半环发射设计，接收角加 54°。"
    return f"{geometry} 新观测，反侧线阵沿用 SRAP LS_LINE_OPPOSITE_10x20 的基础布阵。"


def synthetic_rows(data):
    rows = []
    for path, meta in read_train_meta(data, "synthetic"):
        density = meta["n_sources"]
        if not path.stem.endswith(f"__s{density:02d}"):
            raise ValueError(f"Synthetic observation ID must carry source count: {path}")
        rows.append(dict(
            dataset=SYNTHETIC, object_id=meta["object_id"], observation_id=path.stem,
            version=f"20261129_400MHz_{meta['fine_side']}to32_{density}tx20rx_10pct",
            path=f"data/synthetic/train/{path.name}", parent_or_note=synthetic_parent(meta),
        ))
    expected = Counter({"austria": 48, **{f"s2d_{i:03d}": 16 for i in (1, 2, 3, 4, 7, 15)}})
    if Counter(r["object_id"] for r in rows) != expected:
        raise ValueError("Synthetic training directory differs from the frozen seven-object contract")
    return rows


def measured_parent(meta):
    acquisition, member = meta["acquisition"], meta["observation"]
    if acquisition in MEASURED_RAW:
        folder, source = MEASURED_RAW[acquisition]
        raw = f"{folder}/{member}.exp"
    else:
        raw = f"{MANITOBA_ZIP}!{MANITOBA_MEMBERS[member]}"
        source = "https://home.cc.umanitoba.ca/~lovetrij/EMILab/mwt_data.html"
    return f"父观测 {meta['observation_id']}。原档 {raw}。采集方 {source}。"


def measured_rows(data):
    rows = []
    for path, meta in read_train_meta(data, "measured"):
        n_tx = meta["n_sources"]
        tx = meta["train_source_ids"]
        held = meta["held_source_ids"]
        if len(tx) != n_tx or sorted(tx + held) != list(range(1, meta["n_sources_acquired"] + 1)):
            raise ValueError(f"Invalid one-based source IDs in {path}")
        split = meta["split"]
        count_note = (
            f"训练源一基 ID {','.join(map(str, tx))}。留出源一基 ID {','.join(map(str, held)) or '无'}。"
            f"实际复通道数为训练 {split['train_directed']}、未见接收 {split['hold_rx_directed']}、"
            f"未见发射 {split['hold_tx_directed']}。"
        )
        rows.append(dict(
            dataset=MEASURED, object_id=meta["object_id"],
            observation_id=f"{path.stem}__{n_tx}tx",
            version=f"20261129_{meta['geometry']}_{n_tx}tx_reciprocal_disjoint",
            path=f"data/measured/train/{path.name}", parent_or_note=f"{measured_parent(meta)} {count_note}",
        ))
    object_counts = Counter(r["object_id"] for r in rows)
    if len(object_counts) != 6 or set(object_counts.values()) != {2}:
        raise ValueError("Measured training directory differs from the frozen six-config contract")
    return rows


def operator_rows():
    description = [
        (
            "hc_cie_track3_soft_current", "invert", "run_track3.py",
            "32² 标量 TM 等面积圆盘 FFT 与原物理审计。训练逐源端口 mask、全局 PR+、软可见电流、四臂共享材料读出。",
            "共同阶段外单列初始化、正交表示、审计、物理 LU/RHS、材料内步、逐臂 CPU/墙钟及失败。等时间评分只选已完成付费审计。",
        ),
        (
            "hc_cie_track3_reciprocity_projection",
            "ThreeSpace, grow_spans, TimedReciprocity", "subspaces.py",
            "接收并集的可见空间 V、互易活跃暗空间 U、P⊥F 与嵌套 Fourier 表示。全电流正交投影保持表示，B2 永久锁、B3 粗级锁后保留电流解锁。",
            "公共表示含照明 SVD。另列互易投影器冷启动、各阶段投影次数、实际 CPU/墙钟。36 源单列。",
        ),
        (
            "hc_cie_track3_masked_rank_audit", "scale_audit, masked_constraint_spectrum", "subspaces.py",
            "分别计算全表示、接收并集暗空间与实测逐源掩码真核的互易约束秩和奇异谱。独立诊断 rank-15 弱可见余量，计算 Fourier 半径 3/4/5/10。",
            "audit_scale.py 按相同 S、E、mask 的哈希复用审计，输出秩阈值及归一化谱。只用训练物理量，费用不计入各臂反演。",
        ),
    ]
    return [
        dict(operator=name, entry=entry, device="CPU", workload=workload, accounting=accounting,
             workspace_file=f"{LOCAL}/{file}", repo_file=f"{PUBLIC}/{file}")
        for name, entry, file, workload, accounting in description
    ]


def write_delta(handbook, output, name, rows, id_fields):
    with (handbook / name).open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream))
    if any(set(row) != set(header) for row in rows):
        raise ValueError(f"Catalog schema differs from handbook header for {name}")
    keys = [tuple(row[key] for key in id_fields) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate registration key in {name}")
    target = output / name
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--handbook", type=Path, default=HERE.parents[2] / "research/experiment_handbook")
    parser.add_argument("--out", type=Path, default=HERE / "catalog_delta")
    args = parser.parse_args()
    if args.out.resolve() == args.handbook.resolve():
        parser.error("--out must point to a separate delta directory")
    observations = synthetic_rows(args.data) + measured_rows(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows, keys in [
        ("COHORTS.csv", cohort_rows(), ("dataset",)),
        ("OBSERVATIONS.csv", observations, ("dataset", "observation_id")),
        ("OPERATORS.csv", operator_rows(), ("operator",)),
    ]:
        write_delta(args.handbook, args.out, name, rows, keys)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
