"""Register the observed arrays and new train-only operator in the owning handbook."""
import argparse
import csv
from pathlib import Path

from gate0_score import POSITIVE, negative_id

WORK = ".artifacts/isp_xudong_20261203/dir2_virtual_exp_nulling"
REPO = "research/ve_host_nulling_20261203"
PAGE = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/" + REPO + "/"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/ve-host-nulling-20261203"
SINGLE = "ve_host_nulling_tm_single_20261203"
MULTI = "ve_host_nulling_ld26_20261203"
FRESNEL = "ve_host_nulling_fresnel_20261203"


def append_rows(path, rows, id_column):
    with path.open(encoding="utf-8", newline="") as f:
        existing = {row[id_column] for index, row in enumerate(csv.reader(f)) if index and row}
    new = [row for row in rows if row[id_column] not in existing]
    if not new:
        return
    with path.open("rb") as f:
        f.seek(-1, 2)
        has_line_end = f.read() == b"\n"
    with path.open("a", encoding="utf-8", newline="") as f:
        if not has_line_end:
            f.write("\n")
        csv.writer(f, lineterminator="\n").writerows(new)


def append_section(path, section):
    marker = "<!-- VE_HOST_NULLING_20261203 -->"
    if marker not in path.read_text():
        with path.open("a", encoding="utf-8") as out:
            out.write(f"\n\n{marker}\n{section}\n")


def register(root):
    append_rows(root / "COHORTS.csv", [
        (SINGLE, "Inv_SLAM 矩形训练端口；复用宿主切空间父观测并新增一件独立围柱",
         "二维标量 TM 单频", "3 几何，10 个阳阴或孔径视图",
         "96² 方脉冲采集、32² 圆盘逆算、10% 复白噪、移位源/移位收",
         "本轮公共复现包，训练与评分分存", "Y_train、公开阵列、k 和噪声",
         "两个曝光几何和一件新解析几何，Gate-0 与半环 Gate-1",
         WORK, REPO, "REPRODUCE_ZH.md", "results/gate0_scores.json, gate1_single/scores.json", RELEASE),
        (MULTI, "ld26 多频损耗父观测及同格精确删核",
         "二维标量 TM 多频 FDFD", "1 解析闭壳几何，4 个损耗或删核配对",
         "五频 0.50/0.80/1.20/2.20/3.00 GHz，h50，9 发×18 收训练，10% 子观测",
         "本轮公共复现包", "Y_train、固定频率、公开端口和噪声",
         "曝光闭壳，按损耗配对，A 过 Gate-0；B_high 为机制反例",
         WORK, REPO, "REPRODUCE_ZH.md", "results/gate0_scores.json, gate1_multiband/SCORES.json", RELEASE),
        (FRESNEL, "Institut Fresnel 2005 官方 FoamDielIntTM / FoamTwinDielTM",
         "二维暗室 2/4 GHz TM", "2 件历史实物，3 个回顾性分折，各 2 频",
         "固定剔除训练无序边后的未见源、未见收及双留出，合法矩形训练右乘",
         "官方原观测恢复；发布结果和分割代码", "原始训练条目、空场校准、实际源和接收掩码",
         "Gate-1 实测迁移；无公开匹配去芯阴性",
         WORK, REPO, "REPRODUCE_ZH.md", "gate1_fresnel/held_port_scores.csv",
         "https://doi.org/10.1088/0266-5611/21/6/S09")
    ], 0)
    obs = []
    for group, ids, prefix in ((SINGLE, POSITIVE[:5], "raw"), (MULTI, POSITIVE[5:], "output/raw")):
        for obs_id in ids:
            for name in (obs_id, negative_id(obs_id)):
                parent = (obs_id.split("__")[0] if group == SINGLE else "ld26_closed_shell")
                obs.append((group, parent, f"ve_gate0_{name}", "ve_gate0_20261203", f"{WORK}/{prefix}/{name}.npz",
                            "匹配纯宿主，公共文件另存" if "_null" in name else "带噪阳性，公共文件另存"))
    for sample in ("FoamDielIntTM", "FoamTwinDielTM"):
        for fold in range(3):
            for frequency in (2, 4):
                name = f"{sample}__fold{fold}__{frequency}"
                obs.append((FRESNEL, sample, f"fresnel_2005_ve__{name}GHz", "ve_three_folds_20261203",
                            f"{WORK}/gate1_fresnel/online/{name}.npz", f"官方 {sample}.exp，原 {frequency} GHz"))
    append_rows(root / "OBSERVATIONS.csv", obs, 2)
    append_rows(root / "OPERATORS.csv", [
        ("ve_host_nulling_train_right_multiply", "gate0_score.py::design, beams", "Mac CPU",
         "在线宿主总场 Gram 广义谱、源功率归一薄 QR 与合法训练矩阵后验右乘",
         "曲谱、波束、原频审计、绝对与相对 SINR 及两个留出分别计；真掩码仅离线",
         f"{WORK}/gate0_score.py", f"{REPO}/gate0_score.py"),
        ("ve_host_nulling_bg_dbim_audit", "gate1_single.py::CommonData, Audits", "Mac CPU",
         "原频 DBIM+TV、合法源权重与已付原端口候选审计",
         "训练阶段、原始端口线搜索、虚拟组波、截止时刻及留出评分单列",
         f"{WORK}/gate1_single.py", f"{REPO}/gate1_single.py")
    ], 0)
    append_section(root / "README.md",
                   f"## 宿主消零虚拟实验\n\n查询 {SINGLE}、{MULTI} 和 {FRESNEL}。原端口右乘、逐符号 SINR 与闭壳/围柱物理上界配对，随后核验纯宿主和实物双留出。 [报告]({PAGE}) · [交接]({PAGE}handoff.html)")
    append_section(root / "OPERATORS_ZH.md",
                   f"## 训练端口 Rayleigh 消零\n\nve_host_nulling_train_right_multiply 只对原训练矩阵和合法实测矩形做线性组合。ve_host_nulling_bg_dbim_audit 用完全原始训练端口的状态方程为材料候选付费审计。 [复现]({PAGE}reproduce.html)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handbook", type=Path)
    register(parser.parse_args().handbook)
