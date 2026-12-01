"""Register Track 3's new observations and operators in the existing handbook."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RELATIVE = "research/carve_isp_20261201/track3_flow_topological_carving"
LOCAL = ".artifacts/carve_isp_20261201/track3_flow_topological_carving"
SITE = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/" + RELATIVE + "/"
DATASET = "carve_track3_fresh20"


def update(path, rows, identity):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        old, fields = list(reader), reader.fieldnames
    new_keys = {tuple(row[key] for key in identity) for row in rows}
    keep = [row for row in old if tuple(row[key] for key in identity) not in new_keys]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows((*keep, *rows))


def prose(path, heading, paragraph):
    original = path.read_text(encoding="utf-8")
    if heading not in original:
        path.write_text(original.rstrip()+"\n\n"+heading+"\n\n"+paragraph+"\n", encoding="utf-8")


def register(handbook, acquisition):
    qualified = set(acquisition["qualified"])
    update(handbook/"COHORTS.csv", [dict(
        dataset=DATASET, origin="Inv_SLAM Track 3，在最终反演算法冻结后独立生成",
        kind="二维各向同性介电 scalar TM 仿真",
        population=f"20 独立材料计划，{len(qualified)} 质量合格观测",
        contract="2–4λ 材料直径，96²→32² 或 144²→48²。训练20发×40收，交叉独立留出8×16。",
        access="Track 3 Release 或本轮外置盘档案。在线与评分分隔。",
        online_fields="粗网原算子 B,S,k0,centers，训练带噪 Y、掩码和端口编号，已知材料盒。",
        role="固定 D 变体和五对照的首次独立测试", workspace_dir=LOCAL, repo_dir=RELATIVE,
        reference="FRESH20_DESIGN_ZH.md", offline_scoring="inputs/reference_bundle 和 score_track3.py",
        source=SITE,
    )], ("dataset",))
    update(handbook/"OBSERVATIONS.csv", [
        dict(dataset=DATASET, object_id=key, observation_id=key, version="carve_track3_v1",
             path=f"inputs/fresh20/online/observations/{key}.npz" if key in qualified else "",
             parent_or_note=("算法后随机生成种子，粗细网分离，留出单独封存。" if key in qualified else
                             "计划内采集失败，保留账与原计划分母。"))
        for key in acquisition["planned"]
    ], ("dataset", "observation_id"))
    update(handbook/"OPERATORS.csv", [
        dict(operator=key, entry=entry, device="Mac CPU",
             workload=workload, accounting="实付 CPU/wall、复 RHS、稠密与稀疏因子、FFT 和原频截止。",
             workspace_file=f"{LOCAL}/{code}", repo_file=f"{RELATIVE}/{code}")
        for key, entry, workload, code in (
            ("carve3_tm_audit", "ExactTM.try_material / solve", "二维标量 TM 圆盘元。按逐源原方程与掩码复端口筛选。", "carve_physics.py"),
            ("carve3_finite_edit", "EditDictionary.evaluate", "原物理有限孔或核的局部 Schur 响应。先付原全波字典再审计复合电流。", "carve_physics.py"),
            ("carve3_classical_common", "run_control", "Hard/Soft-CIE、NIE、SOM 的共同逐源收方可见信息，以及 DBIM 真切向截断 GN。", "controls_track3.py"),
        )
    ], ("operator",))
    prose(handbook/"DATASETS_ZH.md", "## Track 3 独立闭环、空腔与梯度材料",
          f"本轮登记 20 件预先未知的 2–4λ 材料及各自末频训练观测。实际采集资格 {len(qualified)}/20。原复场在细网得到。32²/48² 反演和独立交叉端口评分分档。Austria、96 件历史回归、6/8λ 与五件 Fresnel 实物继承原登记。 [第三线数据及报告]({SITE})")
    prose(handbook/"OPERATORS_ZH.md", "### Track 3 有限孔核原端口更新",
          f"状态电流的稀疏更新和有限块端口损失由原 TM 传播复算。原频审计对各方法共用。保留成本和排序反转实例。 [第三线报告]({SITE})")
    prose(handbook/"BASELINES_AND_ERRATA_ZH.md", "### Track 3 剥膜时钟、历史清单与混网格评分",
          "两个半步的 Euler 若只接纳首步，剥膜时间只能推进该半步。初版还沿用含外围生成种子的历史清单。"
          "修订版用字节相同的训练 NPZ 和独立白名单重新执行。混合开发面板的 64² 覆盖仅给大尺寸 6λ 观测，"
          "七条其余观测的原反演格保持其归档值。旧结果和停止成本随研究保留，主确认使用修订后合同。"
          f" [完整错误及补救记录]({SITE})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handbook", type=Path, required=True)
    p.add_argument("--acquisition", type=Path, required=True)
    args = p.parse_args()
    register(args.handbook, json.loads(args.acquisition.read_text()))
