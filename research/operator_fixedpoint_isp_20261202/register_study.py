"""Register the derived observation folds, analytic controls, and new entry points."""
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
NAME="operator_fixedpoint_isp_20261202"
WORK=f".artifacts/{NAME}"
REPO=f"research/{NAME}"
WEB=f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{REPO}/"


def append_missing(path, rows, key):
    with path.open(encoding="utf-8",newline="") as handle:
        reader=csv.reader(handle)
        fields=next(reader)
        existing={tuple(row[i] for i in key) for row in reader if row}
    with path.open("a",encoding="utf-8",newline="") as handle:
        writer=csv.writer(handle,lineterminator="\n")
        for row in rows:
            uid=tuple(row[i] for i in key)
            if len(row)!=len(fields):
                raise ValueError("Study catalog row length differs from handbook")
            if uid not in existing:
                writer.writerow(row)
                existing.add(uid)


def add_section(p,file_id,section):
    old=p.read_text()
    mark=f"<!-- {file_id} -->"
    if mark not in old:
        p.write_text(old.rstrip()+f"\n\n{mark}\n"+section.strip()+"\n")


def main():
    handbook=Path(sys.argv[1])
    fold="cayley_fixedpoint_crucible_20261202"
    control="cayley_fixedpoint_analytic_20261202"
    fold_rows=[
        (fold,"Inv_SLAM 历史合成与 Institut Fresnel 官方 TM，派生折叠","二维标量 TM",
         "23 个候选条件，14 正式，2 补充，7 未资格；材料、频率、阵列和预算分列",
         "冻结 2.5λ 闭壳、Austria 400MHz、弱靶／阴性、官方暗室复场、Part 2 2/4/8λ",
         "公开代码、结果与来源；原数据按父存档及官方条款复建",
         "带噪训练 Y、B/S、实际源特有 mask、频率、网格、噪声与盒",
         "已曝光挑战、三种端口持出仅离线评分",
         WORK,REPO,"GATE0_GATE1_REPORT_ZH.md","gate1/scoring/metrics.csv",WEB),
        (control,"本轮解析传输矩阵、圆柱 Bessel 展开","二维 TM 及单通道板层",
         "两个母标本，每件 169 个成对初值","独立连续波形与同物理离散原核，同一有限耗时合同",
         "本轮公开复现资料","独立连续通道、B/S/G、已知有限参数盒",
         "Gate-0 解析盆地比较",WORK,REPO,"basin/REPORT_ZH.md",
         "basin/slab/continuum_endpoints.csv, basin/cylinder/continuum_endpoints.csv",WEB)]
    append_missing(handbook/"COHORTS.csv",fold_rows,(0,))
    manifest=json.loads((HERE/"gate1/manifest.json").read_text())["cases"]
    observations=[]
    for case in manifest:
        for band in case["bands"]:
            ident=f"{case['id']}--{band}"
            observations.append((fold,case["cluster"],ident,band,f"{WORK}/gate1/data/online/{ident}.npz",
                                 "原父观测 "+", ".join(case["originals"])))
    for geometry in ("slab","cylinder"):
        observations.append((control,geometry,f"cayley_fixedpoint_{geometry}_r01","analytic_r01",
                             f"{WORK}/basin/{geometry}/observation.npz","原连续与分区离散共同参照"))
    append_missing(handbook/"OBSERVATIONS.csv",observations,(0,2))
    op_rows=[
        ("cayley_fixedpoint_native","gate1/run.py::run_arm / cayley.py::Background, PortBall",
         "Mac arm64 SciPy 复双精度","固定 Green、紧材料弧与逐源掩码 Frobenius 球",
         "固定因子、接收准备、实际物理 Krylov、超时全部分列",
         f"{WORK}/gate1/cayley.py",f"{REPO}/gate1/cayley.py"),
        ("cayley_fixedpoint_spectrum","spectrum/audit.py, bounded_large.py","Mac CPU",
         "原有限窗 TM/TE 半正定体检，移位正演，KM/Anderson",
         "全谱、夹逼、移位建立、真值参照和循环分别计费",
         f"{WORK}/spectrum/audit.py",f"{REPO}/spectrum/audit.py")]
    append_missing(handbook/"OPERATORS.csv",op_rows,(0,))
    for file,section in {
      "README.md":f"## Cayley 波变量的等价性与门控\n\n查询 {fold} 和 {control} 得到完整观测 ID。闭壳真阴性、低频 Fresnel 双频、Part 2 上界均有原频复核。 [主报告]({WEB}) · [交接]({WEB}handoff.html)",
      "DATASETS_ZH.md":f"## 固定背景 Cayley 冻结配对\n\n{fold} 保留原证书闭壳、Austria、弱核和纯宿主对照、Fresnel 的来源和派生掩码。两个新低频实测视图从官方 2+4 GHz 读取相同端口折叠。 8λ 留在不可确认的资格记录。 [逐案表]({WEB}cases.html)",
      "OPERATORS_ZH.md":f"## 固定背景 Cayley 图投影和谱体检\n\n调用 cayley_fixedpoint_native 获取紧弧和带掩码原频球投影。cayley_fixedpoint_spectrum 分列全谱与角谱有界计算。 [复现]({WEB}reproduce.html)",
      "BASELINES_AND_ERRATA_ZH.md":f"## 圆盘自项加点非对角的 TM 虚部\n\n某盘点混合核有负虚部方向，32²、8λ 时使背景 Cayley 的 2 范数达 1.119。完整盘元、原档案 deconvolved 脉冲和 TE 横向度量各自验收。 [理论]({WEB}theory.html) · [谱数据]({WEB}spectrum/EXACT_SPECTRA.csv)"
    }.items():
        add_section(handbook/file,"CAYLEY_FIXEDPOINT_20261202",section)


if __name__=="__main__":
    main()
