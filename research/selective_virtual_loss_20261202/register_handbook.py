"""Register Stage 1 views and operators without replacing historical rows."""

import argparse
import csv
import json
from pathlib import Path


TAG = "selective_virtual_loss_20261202"
ID = "svl26_stage1_tm"
SRC = f"research/{TAG}"
ART = f".artifacts/{TAG}/stage1"
SITE = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{SRC}/"


def add_rows(path, rows, key):
    with path.open(encoding="utf-8", newline="") as r:
        present = {row[key] for row in csv.reader(r) if row}
    with path.open("a", encoding="utf-8", newline="") as w:
        csv.writer(w, lineterminator="\n").writerows(row for row in rows if row[key] not in present)


def add_entry(path, title, description):
    text = path.read_text(encoding="utf-8")
    marker = "<!-- SELECTIVE_VIRTUAL_LOSS_20261202 -->"
    if marker in text:
        return
    path.write_text(f"{text.rstrip()}\n\n{marker}\n\n## {title}\n\n{description}\n",
                    encoding="utf-8")


def register(handbook, manifest):
    add_rows(handbook/"COHORTS.csv", [[
        ID, "Inv_SLAM 六件 TM 病理、LD26 及本轮强度/孔径派生", "二维 TM 仿真",
        "5 个已曝光父标本，Austria 4 档介电，16 个满环和半环视图",
        "96² 方脉冲或 5 mm FDFD 造数，32² 圆盘逆网格，10% proper 复噪声，独立未见源/收。",
        "本轮 Release 保存冻结带噪拟合输入和离线清洁端口、真值。",
        "Y、n、width、k、收发坐标、公开材料盒、入射幅值、噪声标定",
        "固定无损 Y 的五臂同成本逆解；匹配数据和 25 起点仅作二维机制诊断",
        ART, SRC, "reproduce.html", "score_stage1.py；stage1/private", SITE,
    ]], 0)
    obs = []
    for r in manifest["observations"]:
        obs.append([ID, manifest["specimen_family"][r["case"]], f"svl26_{r['observation_id']}",
                    "svl26_stage1_v1", f"public/{r['observation_id']}.npz",
                    f"{r['parent']}，{r['aperture']}，{r['shape'][1]} 发 {r['shape'][0]} 收"])
    add_rows(handbook/"OBSERVATIONS.csv", obs, 2)
    specs = [
        ("svl26_stage1_integral", "StageTM.forward / jacobian",
         "固定原频圆盘核的复材料与全空间复波数。",
         "共同实频入射，记域内 LU、RHS、FFT/伴随、原频审计。",
         "stage_model.py"),
        ("svl26_stage1_cie_dbim", "CIE / DBIM；run_stage1.Trial",
         "共用原频电流表示、自由复投影、选择性射线与同成本重启。",
         "同机单线程付费 CPU，保存 raw、原频审计候选和停机。",
         "run_stage1.py"),
        ("svl26_stage1_known_shape", "Regions.grid / continuation",
         "二维物理已知形状，固定无损和匹配损耗的精确切面。",
         "正演加切线的付费调用及 CPU，独立极小和弱方向诊断。",
         "microscope.py"),
    ]
    add_rows(handbook/"OPERATORS.csv", [[name, call, "CPU", work, costs,
             f"{SRC}/{file}", f"{SRC}/{file}"] for name, call, work, costs, file in specs], 0)
    add_entry(handbook/"README.md", "材料选择性虚拟损耗",
              f"查询 `python3 research/experiment_handbook/lookup.py {ID} --list-views`。"
              f"五件父标本检验固定空气核的显微镜盆与盲解。 [研究报告]({SITE}) · [交接]({SITE}handoff.html)")
    add_entry(handbook/"DATASETS_ZH.md", "材料选择性虚损的固定无损观测",
              f"Austria 四档强度、全环与半环在父材料内配对。原频端口、噪声与阶段数据分开。"
              f" [数据与复现]({SITE}reproduce.html)")
    add_entry(handbook/"OPERATORS_ZH.md", "材料选择性虚损的二维对照",
              f"`svl26_stage1_integral` 支持固定空气核的正虚部及全空间复波数。"
              f"`svl26_stage1_cie_dbim` 保存各档原频审计。 [方法合同]({SITE}engine.html)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("handbook", type=Path)
    cli.add_argument("manifest", type=Path)
    args = cli.parse_args()
    register(args.handbook, json.loads(args.manifest.read_text(encoding="utf-8")))
