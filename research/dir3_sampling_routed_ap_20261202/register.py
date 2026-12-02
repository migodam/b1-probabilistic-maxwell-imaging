"""Register the released Direction 3 data and operators in the B1 experiment handbook."""

import argparse
import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATASET = "dir3_sampling_routed_ap_20261202"
WORK = ".artifacts/breakthrough_20261202/dir3_sampling_routed_ap"
REPO = "research/dir3_sampling_routed_ap_20261202"
SITE = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/" + REPO + "/"

COHORT = {
    "dataset": DATASET,
    "origin": "Inv_SLAM 的 VA Part 1、SRAP、历史半环及闭壳，Austria 回放，Institut Fresnel 原始暗室",
    "kind": "二维标量 TM 跨网格仿真与实测",
    "population": "215 条。Part 1 20 件、SRAP 24 件、历史半环 9 条、Austria 6 条、闭壳 2 合同、Fresnel 5 实物 22 条",
    "contract": "80/96/9/6/2/22 条。Fresnel 训练和双留出按无序物理边去互易，重复配置按父对象配对",
    "access": "公开模板及仿真释放包。Fresnel 由原作者 .exp 在本地重建",
    "online_fields": "B/S/Y、源掩码、原频 Green、实际训练轴、实材料盒与声明噪声标度",
    "role": "同频采样与 AP 四臂的冻结新运行。列明各父档案的历史暴露",
    "workspace_dir": WORK, "repo_dir": REPO, "reference": "DATA_CONTRACT_ZH.md",
    "offline_scoring": "score_campaign.py", "source": SITE + "reproduce.html",
}

OPERATORS = (
    {"operator": "dir3_sampling_native_gate", "entry": "samplers.sampling_maps, engine.run_sampling",
     "device": "Mac CPU", "workload": "逐源掩码 OSM、DSM、LSM、相干聚焦与原频标量门",
     "accounting": "分别记单次成图、候选验收、整条校准，包含原频状态求解", "workspace_file": WORK+"/engine.py",
     "repo_file": REPO+"/engine.py"},
    {"operator": "dir3_source_grouped_graph_ap", "entry": "router.propagation_modes, router.ap_step, engine.run_arm",
     "device": "Mac CPU", "workload": "逐源弱空间 FFT 谱、字典内图交替投影、Soft-Visible、原频复算",
     "accounting": "按路由、状态校验、实际 AP 和候选时间分别计费，封存独立端口预测", "workspace_file": WORK+"/router.py",
     "repo_file": REPO+"/router.py"},
)

NOTES = {
    "README.md": "\n## 原频采样起跳与逐源物理路由\n\n"
                 "215 条冻结观测比较定量采样、Soft-Visible CIE 与逐源路由 AP。闭壳原频两合同和暗室双留出复算已登记。"
                 f" [报告]({SITE}) · [交接]({SITE}handoff.html)\n",
    "DATASETS_ZH.md": "\n## 原频采样与路由的有限孔径回放\n\n"
                       "`dir3_sampling_routed_ap_20261202` 登记 215 个完整观测 ID。20 条 Part 1 的 120° 动用原细网洁净场与同向裁剪噪声。"
                       "暗室用五件实物的 22 套配置，按发收角色及物理端口去互易，源收双留出有原 `.exp` 的本地重建入口。"
                       f" [数据来源]({SITE}data.html) · [复现]({SITE}reproduce.html)\n",
    "OPERATORS_ZH.md": "\n## 逐源掩码的采样、标量门与图 AP\n\n"
                        "`dir3_sampling_native_gate` 与 `dir3_source_grouped_graph_ap` 以未填充的真实拟合端口生成初值和路由。"
                        "具体更新使用同一实盒、原频全波检查和 Mac 单 BLAS 线程。"
                        f" [方法与计费]({SITE}methods.html)\n",
    "BASELINES_AND_ERRATA_ZH.md": "\n## 历史半环路由的分母、对照与闭壳损耗\n\n"
                                   "旧 9/9 为半环胜场，+30.2%/+28.9% 取含两个窄弧平局的 11 条条件。"
                                   "旧 full DR 对照同时改变了路由和反射形式。新的同底座、同 PR 与同秩随机路由在本轮独立检验。"
                                   "2.5λ 旧严格局部极小的 0.05 材料损耗证书与同读数下新无损证书分别保留。"
                                   f" [理论]({SITE}theory.html) · [独立核验]({SITE}verification.html)\n",
}


def append_table(path, records, keys):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        indexed = {tuple(row[key] for key in keys) for row in reader}
    new = [row for row in records if tuple(row[key] for key in keys) not in indexed]
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writerows(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    handbook = args.checkout / "research/experiment_handbook"
    append_table(handbook / "COHORTS.csv", [COHORT], ("dataset",))
    source = HERE / "data/observations_registry.csv"
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    append_table(handbook / "OBSERVATIONS.csv", rows, ("dataset", "observation_id"))
    append_table(handbook / "OPERATORS.csv", OPERATORS, ("operator",))
    marker = "<!-- DIR3_SAMPLING_ROUTED_AP_20261202 -->"
    for name, note in NOTES.items():
        path = handbook / name
        if marker not in path.read_text(encoding="utf-8"):
            with path.open("a", encoding="utf-8") as stream:
                stream.write(f"\n{marker}\n" + note)
    index = args.checkout / "research/README.md"
    if marker not in index.read_text(encoding="utf-8"):
        with index.open("a", encoding="utf-8") as stream:
            stream.write(f"\n{marker}\n\n## 单频有限孔径采样与 Routed AP\n\n"
                         f"[研究报告]({SITE}) · [暗室盲图]({SITE}fresnel.html) · [复现]({SITE}reproduce.html) · [交接]({SITE}handoff.html)\n")
    home = args.checkout / "index.html"
    page = home.read_text(encoding="utf-8")
    anchor = "<!-- TM_INFORMATION_BOUNDARY_20261202 -->"
    if marker not in page and anchor in page:
        card = (f'{marker}<section class="card"><h2>单频有限孔径采样与 Routed AP</h2>'
                '<p>215 条观测的十臂全波盲测。两种闭壳模型的严格错误局部极小、按源物理路由与 Fresnel 双留出。</p>'
                f'<p><a href="{REPO}/">研究报告</a> · <a href="{REPO}/fresnel.html">暗室盲图</a> · '
                f'<a href="{REPO}/reproduce.html">复现</a> · <a href="{REPO}/handoff.html">交接</a></p></section>\n')
        home.write_text(page.replace(anchor, card + anchor, 1), encoding="utf-8")


if __name__ == "__main__":
    main()
