"""Write the new cohort/observation/operator rows, and merge them into an existing handbook."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

from part1_io import HERE, read_json

SITE="research/va_cie_tap_20261201/part1_current_space"
WORKSPACE=".artifacts/va_cie_tap_20261201/part1_current_space"
PUBLIC="https://migodam.github.io/b1-probabilistic-maxwell-imaging/"+SITE+"/"
COHORT_DATA = {
    "va_cie_part1_fresh20": ("本项目生成", "二维标量 TM 仿真", "20件独立材料，60带噪观测",
      "2.0/2.7/3.5/4.0λ，每档五物体。128²→32²、160²→48²，满环10/20%和180°半环10%。",
      "已评分的冻结主要检验", "sealed/primary"),
    "va_cie_part1_development7": ("本项目生成", "二维标量 TM 仿真", "7件独立开发材料",
      ".96–5.337λ，冻结剂量与原频审计路径。开发结果不计正式效应。",
      "独立开发", "sealed/development"),
    "va_cie_part1_austria6": ("Zhong 等设计，本项目 TOP 冻结观测", "二维标量 TM 仿真", "一个模板，六配对条件",
      "150²→32²；保留介电、400/600MHz、半环和8源的六原始Y。",
      "公开模板，多条件复验", "sealed/archive_truth.npz"),
    "va_cie_part1_legacy96": ("R13/R14/SRAP 冻结观测，本项目重建独立逆算子", "二维标量 TM 仿真", "96件材料，120套复场",
      "原始Y和端口完全一致。56件24²→16²；16件沿用36²→24²；SRAP两孔径复用细网格。",
      "已暴露历史回归", "sealed/archive_truth.npz"),
    "va_cie_part1_fresnel22": ("Institut Fresnel 1999/2004 暗室原测量", "实测 TM", "5实物配置，22训练视图",
      "2005原六的源留出去互易，2001四配平和2005十二配平分别留出未见源/收。",
      "盲复场留出，已公开实物", "HELDOUT_REPRODUCE_ZH.md"),
}

BY_GROUP={"development":"va_cie_part1_development7","primary":"va_cie_part1_fresh20",
          "austria":"va_cie_part1_austria6","history":"va_cie_part1_legacy96","fresnel":"va_cie_part1_fresnel22"}
OPERATORS = (
    ("va1_fft_tsom_factorial","engine.va_cie.run_timed","原版 GPU FFT-TSOM 加显式可见电流坐标，内部复波数圆盘核退火。",
     "逐源PR与系数门，真实原频逐候选审计，回读及同机墙钟前缀全计。","engine/va_cie.py","CUDA"),
    ("va1_comparator_som_csi","baselines.classical.run_timed","逐源实际掩码的 rank-5 SOM 与全像素 CSI。",
     "共同实盒和平滑/TV，原频同候选审计、墙钟前缀和已选留出。","baselines/classical.py","CUDA"),
    ("va1_independent_original_replay","audit/replay.py","原频足量训练状态的独立 FFT、逐源和真实掩码复核。",
     "逐候选复算物理状态、复场、原目标，回放满程和共同墙钟。","audit/replay.py","CPU"),
)


def csv_data(fields, rows, newline="\r\n"):
    stream=StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=fields,lineterminator=newline)
    writer.writerows(rows)
    return stream.getvalue().encode()


def add_rows(target, rows):
    data=target.read_bytes()
    fields=next(csv.reader(data.decode().splitlines()))
    existing=list(csv.DictReader(StringIO(data.decode())))
    keys={tuple(r[k] for k in fields[:(3 if fields[0]=="dataset" and "observation_id" in fields else 1)])
          for r in existing}
    nkeys=3 if fields[0]=="dataset" and "observation_id" in fields else 1
    new=[r for r in rows if tuple(r[k] for k in fields[:nkeys]) not in keys]
    newline="\r\n" if b"\r\n" in data.split(b"\n",1)[0]+b"\n" else "\n"
    if new:
        if not data.endswith(b"\n"):
            data+=newline.encode()
        target.write_bytes(data+csv_data(fields,new,newline))


def registry():
    folders=HERE/"registry"
    folders.mkdir(exist_ok=True)
    roster=read_json(HERE/"ROSTER.json")["observations"]
    archives={kind:read_json(HERE/"inputs"/kind/"manifest.json")["observations"]
              for kind in ("archive","primary","development")}
    cohorts=[]
    for name,(origin,kind,pop,contract,role,offline) in COHORT_DATA.items():
        cohorts.append(dict(dataset=name,origin=origin,kind=kind,population=pop,contract=contract,
            access="本轮报告与既有项目复现包，实测原件从 Fresnel 作者来源恢复。",
            online_fields="B,S,Y,mask,centers,k0,物理端口编号和共同m_init。",
            role=role,workspace_dir=WORKSPACE,repo_dir=SITE,reference="PROTOCOL_ZH.md",
            offline_scoring=offline,source=PUBLIC))
    observations=[]
    for obs in roster:
        bundle,key=obs["bundle"],obs["id"]
        archive=archives[bundle][key]
        view=dict(dataset=BY_GROUP[obs["group"]],object_id=obs["object_id"],observation_id=key,
            version="va_part1_v1_16_inverse" if archive["shape"]==[16,16] else "va_part1_v1",
            path=f"inputs/{bundle}/observations/{archive.get('stored_as',key)}.npz",
            parent_or_note=archive["metadata"].get("observation_path", "Part1 独立细网格新观测"))
        observations.append(view)
    operators=[dict(operator=name,entry=entry,device=device,workload=workload,accounting=clock,
                   workspace_file=f"{WORKSPACE}/{file}",repo_file=f"{SITE}/{file}")
               for name,entry,workload,clock,file,device in OPERATORS]
    contents={"COHORTS.csv":cohorts,"OBSERVATIONS.csv":observations,"OPERATORS.csv":operators}
    for fname,rows in contents.items():
        line=",".join(rows[0])+"\r\n"
        (folders/fname).write_bytes(line.encode()+csv_data(list(rows[0]),rows))
    return contents


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handbook",type=Path,action="append",default=[])
    args=parser.parse_args()
    generated=registry()
    for path in args.handbook:
        for file,rows in generated.items():
            add_rows(path/file,rows)
        updates={
            "DATASETS_ZH.md":"Part 1 新登记 20 件独立细网格材料、七件开发材料和 148 套祖传观测。历史 56 套仍使用原复场与端口，逆网格重建为 16²。实测按既定未见源及未见接收分别计分。",
            "OPERATORS_ZH.md":"Part 1 复用原 CUDA FFT-TSOM 更新，只对内部圆盘 Green 核引入复波数并退火。软可见通过扩展原坐标、保留同一逐源 PR 对照。全原频候选、电流、墙钟和复核入口已登记。",
            "BASELINES_AND_ERRATA_ZH.md":"Part 1 对照确认父档案 Soft 与 Hard 同时改变了 PR 耦合和坐标度量。因果四格使用显式可见块保留原投影 Fourier 坐标和逐源 PR。原生 NIE 参考列使用文献 β 与开方门并共用本轮弱先验。原版实测和统一墙钟候选条件见本轮协议。"}
        for file,content in updates.items():
            f=path/file
            old=f.read_text(encoding="utf-8")
            if "VA_CIE_PART1_20261201" not in old:
                f.write_text(old.rstrip()+"\n\n<!-- VA_CIE_PART1_20261201 -->\n"+content+
                             f" [Part 1 报告]({PUBLIC})\n",encoding="utf-8")


if __name__=="__main__":
    main()
