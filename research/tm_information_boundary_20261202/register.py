"""Register sealed cohort IDs and operators in an isolated B1 publication checkout."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiment_io import ARTIFACT, HERE, SIZES, unpack_id


TAG = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-information-boundary-20261202"
SITE = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_information_boundary_20261202/"
MAIN = "tm_boundary_core4_20261202"
RELAY = "tm_boundary_relay4_20261202"
PROBE = "tm_boundary_low_start_probe_20261202"
STUDY = "research/tm_information_boundary_20261202"
ONLINE = ".artifacts/tm_information_boundary_20261202/online"


def append_rows(path, new, key):
    with path.open(newline="") as f:
        read=csv.DictReader(f)
        cols=read.fieldnames
        old={r[key] for r in read}
    values=[row for row in new if row[key] not in old]
    if not values:
        return
    if not path.read_bytes().endswith(b"\n"):
        with path.open("ab") as f:
            f.write(b"\n")
    with path.open("a",newline="") as f:
        csv.DictWriter(f,cols,lineterminator="\n").writerows(values)


def append_section(path, body):
    marker="<!-- TM_INFORMATION_BOUNDARY_20261202 -->"
    s=path.read_text(encoding="utf-8")
    if marker not in s:
        path.write_text(s.rstrip()+"\n\n"+marker+"\n\n"+body+"\n",encoding="utf-8")


def new_cohort(dataset,count,kind):
    return dict(
        dataset=dataset,origin="项目自建，本轮四个独立母几何",kind="二维 TM 仿真",population=f"四件，{count} 份{kind}观测",
        contract="同装置 E=exp(-ikx·s)，loss=.05，80/40/20 双轴同侧，定能量复场 1/10/25%，主测量 144²",
        access=f"本轮外置盘及 Release 源码和采集归档内 {ONLINE}", online_fields="Y、来向、k、宽度、RX 半径、损耗、噪声半径和逆网格",
        role="封存；频率、孔径和噪声为配对；真值与错位留出离线",workspace_dir=".",repo_dir=".",
        reference=f"{STUDY}/REPRODUCE.md",offline_scoring=f"{STUDY}/score_campaign.py 或 score_relay.py",source=TAG,
    )


def op_row(name,entry,source,workload,cost):
    file=f"{STUDY}/{source}"
    return dict(operator=name,entry=entry,device="Apple M4 CPU单线程对照",workload=workload,
                accounting=cost,workspace_file=file,repo_file=file)


def run(root,artifact):
    handbook=root/"research/experiment_handbook"
    data=[]
    for path in sorted((artifact/"online").glob("tm*.npz")):
        s,d,a,n=unpack_id(path.stem)
        dataset=MAIN if d in SIZES else PROBE if d in (.25,.35) else RELAY
        data.append(dict(dataset=dataset,object_id=s,observation_id=path.stem,version=f"{dataset}:v1",
                         path=f"{ONLINE}/{path.name}",parent_or_note=f"{s} 母几何；D/λ={d:g}；{a}°配对；{n}%噪声"))
    main=sum(d["dataset"]==MAIN for d in data)
    extra=sum(d["dataset"]==RELAY for d in data)
    exploratory=sum(d["dataset"]==PROBE for d in data)
    if (main,extra)!=(144,396):
        raise ValueError(f"Registry expects 144 main and 396 relay-only views; found {main}, {extra}")
    rows=[new_cohort(MAIN,main,"主相图"),new_cohort(RELAY,extra,"附加接力")]
    if exploratory:
        probe=new_cohort(PROBE,exploratory,"追加低频")
        probe["population"]=f"一件闭壳，{exploratory} 份观测，0.25λ 和 0.35λ"
        rows.append(probe)
    append_rows(handbook/"COHORTS.csv",rows,"dataset")
    append_rows(handbook/"OBSERVATIONS.csv",data,"observation_id")
    append_rows(handbook/"OPERATORS.csv",[
        op_row("tm_boundary_deconvolved_20261202","TMOperator.state / jacobian / jvp / jtp","physics.py",
               "2D TM 固定损耗比，校正方脉冲互易 Green，支持空气、有限幅材料对及留出。",
               "保留逐右端 VIE 残差、有限差分、细网与连续或独立PML对照。"),
        op_row("tm_boundary_relay_dbim_20261202","run_dbim / frequency_relay.stage","frequency_relay.py",
               "同频畸变切线回溯或实际单频材料继承。相同装置多频相图。",
               "各频记已付全波候选、单进程 CPU、墙钟、拟合端口和停因。"),
        op_row("tm_boundary_regional_jac_20261202","build_information_columns / spectrum_rows","info_spectrum.py",
               "细网真值的区域局部信噪比秩及角插值诊断。",
               "固定外区与可见外区消元分列，登记材料扰动 RMS 和数据白化。"),
    ],"operator")
    append_section(handbook/"README.md",f"## 二维 TM 电尺寸与限孔径相图\n\n"
                   f"按完整观测 ID 查询四件母材料的 144 份主观测和 396 份附加频点观测。"
                   f"[研究报告]({SITE}) · [交接]({SITE}handoff.html)")
    append_section(handbook/"DATASETS_ZH.md",f"## 电尺寸和同侧角度配对\n\n"
                   f"`{MAIN}` 为 1、2.5、4、6λ 的完整噪声和孔径交叉。"
                   f"`{RELAY}` 为同四件材料和同装置的 11 个附加频点。"
                   f"每件材料只计一次。主生成 144²，附加频点 96² 或 120²，错位源与接收只供评分。 [完整 ID 和来源]({SITE}reproduce.html)")
    append_section(handbook/"OPERATORS_ZH.md",f"## 电尺寸相界的校正方脉冲正演\n\n"
                   f"`tm_boundary_deconvolved_20261202` 提供既有方脉冲经对称低频反卷积后的标量 TM 核。"
                   f"`tm_boundary_regional_jac_20261202` 以细网实际总场计算真值处区域奇异谱。"
                   f"`tm_boundary_relay_dbim_20261202` 使用同频原场控制迭代、继承和终选。"
                   f"[代码和复现]({SITE}reproduce.html)")
    append_section(handbook/"BASELINES_AND_ERRATA_ZH.md",f"## 单侧来向符号与粗网色散的量级\n\n"
                   f"本轮同侧来向定义采用负指数。历史 SRAP 部分数据按正指数记传播方向。"
                   f"两种输入不能用同一个“半环”标签混比分辨率。连续闭壳的 6λ 核查中，"
                   f"普通方脉冲 72² 的特定端口差为约 30%，校正离散 144² 的全环复场差为 0.73%，"
                   f"窄扇区约 2.34%。处理 1% 观测时需单查模型差。 [核查实证]({SITE}physics.html)")
    root_page=root/"index.html"
    html=root_page.read_text(encoding="utf-8")
    marker="<!-- TM_INFORMATION_BOUNDARY_20261202 -->"
    if marker not in html:
        item=(marker+'<section class="card"><h2>二维 TM 如何失去材料信息，空气初值又在哪里失败</h2>'
              '<p>4 个母几何，1–6λ、360° / 180° / 90° 及 1–25% 复噪声的实际全波相图。'
              '含有限幅同观测材料对、六种方法的配对端点与可复算的多频起跳区间。</p>'
              f'<p><a href="{STUDY}/">研究报告</a> · <a href="{STUDY}/reproduce.html">复现</a> · '
              f'<a href="{STUDY}/handoff.html">交接</a></p></section>\n')
        at=html.index('<section class="card">')
        root_page.write_text(html[:at]+item+html[at:],encoding="utf-8")
    index=root/"research/README.md"
    append_section(index,f"## 二维 TM 的信息和收敛边界\n\n"
                   f"1λ 至 6λ 实际全波相图，含主物理信息、初值空窗及频率跳跃。"
                   f"[研究网页]({SITE}) · [复现]({SITE}reproduce.html) · [交接]({SITE}handoff.html)")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("--artifact",type=Path,default=ARTIFACT)
    a=p.parse_args(); run(a.checkout,a.artifact)


if __name__=="__main__":
    main()
