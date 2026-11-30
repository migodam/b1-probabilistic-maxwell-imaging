"""Register the exact Track D observations and the shared continuous projection."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ".artifacts/hc_cie_large_scale_20261130/track_D"
PUBLIC = "research/hc_cie_large_scale_20261130/track_D"
SITE = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/" + PUBLIC + "/"
D1 = "sub1_unified_operator"
SYNTH = "sub2_interleaved_hardware/synthetic"
FRESNEL = "sub2_interleaved_hardware/fresnel"
VECTOR = "sub2_interleaved_hardware/vector"
COHORT = "dataset,origin,kind,population,contract,access,online_fields,role,workspace_dir,repo_dir,reference,offline_scoring,source".split(",")
OBS = "dataset,object_id,observation_id,version,path,parent_or_note".split(",")
OP = "operator,entry,device,workload,accounting,workspace_file,repo_file".split(",")


def make_cohort(ident, sub, origin, kind, population, contract, online, reference, score):
    return (ident, origin, kind, population, contract, "外置盘冻结输入；公开复现与原始数据出处见报告", online,
            "已曝光父材料或档案实物；本轮配对；真值留给评估", f"{LOCAL}/{sub}", f"{PUBLIC}/{sub}",
            reference, score, SITE)


def read_json(path):
    return json.loads((ROOT/path).read_text())


def rows():
    a, b, c, d = ("hc_cie_d1_replay", "hc_cie_d2_scalar", "hc_cie_d2_fresnel", "hc_cie_d2_vector")
    cohort = [make_cohort(a, D1, "TAP Campaign 既有封存观测", "二维合成与暗室实测", "96 模拟材料、Austria 模板、2001/2005 五种实物设置",
                          "332 ID 指向 260 观测；旧路由与统一虚损/零损，对象内条件配对", "便携 B、Y、S、G0、mask、noise/init",
                          "REPORT_D1_ZH.md", "score_d1.py"),
              make_cohort(b, SYNTH, "SRAP Main24、Austria 父材料重放", "二维 TM 跨网格仿真", "12 SRAP + 1 Austria 模板，39 材料强度",
                          "96²/150²→32²，五布局 M=64，6 GHz，绝对噪声 5/10/20/30%，异半径额外配对", "E、Y、S、圆盘核、几何",
                          "RESULTS_ZH.md", "evaluate.py"),
              make_cohort(c, FRESNEL, "Institut Fresnel 原始 2001/2005", "二维真实暗室", "两件 2001 介质、四种 2005 装配，68 TM 频率观测",
                          "同独立无向边预算，校准分源掩码，共同未见源/收及双未见交集", "实际训练 Y、B、S、mask、k、source/rx IDs",
                          "REPRODUCE_ZH.md", "score.py"),
              make_cohort(d, VECTOR, "SRAP srap_vector12 继承", "三维矢量 DDA 仿真", "12 母材料 × 2 表面 × 2 布阵",
                          "24³→12³，128 无向位置边，512 极化复读数，等真空偶极发射能量与绝对噪声", "实际双极化带噪训练视图及几何",
                          "REPORT_D2_VECTOR_ZH.md", "score.py")]
    with (ROOT/D1/"OBSERVATION_LEDGER.csv").open(newline="") as inp:
        d1 = [(a,r["object_id"],r["observation_id"],"track_D_exact_replay",r["source_path"],r["canonical_id"]+" · "+r["provenance"])
              for r in csv.DictReader(inp)]
    synth = [(b,r["object"],o["id"],"track_D_K6_M64",f"run/source_arrays/data/public/{o['id']}.npz",
              r["lineage"]["parent_family"]+"/"+r["lineage"]["parent"]) for r in read_json(SYNTH+"/run/MANIFEST.json")["rows"]
             for o in r["observations"]]
    fresnel = [(c,r["cluster"],f"{r['case']}__{layout}","Fresnel_Track_D_retro_mask",r["file"],
                f"{r['year']} · {r['frequency_GHz']}GHz · {r['tier']} · CASES_AND_MASKS.json")
               for r in read_json(FRESNEL+"/CASES_AND_MASKS.json") for layout in ("continuous","interleaved")]
    vg = read_json(VECTOR+"/FREEZE.json")
    vector = [(d,f"srap_vector_{obj:02d}",f"{surface}_{layout}_{obj:02d}","Track_D_DDA_polarized",
               "acquisition/ · 查看本轮 README",f"srap_vector12/hemi_{obj:02d} / plane_grid_{obj:02d}")
              for obj in vg["objects"] for surface in vg["surfaces"] for layout in vg["layouts"]]
    operators = [("hc_cie_d1_smooth_dr", "unified.solve, unified.SoftProjection", "CUDA/CPU",
                  "软数据近端的实盒场流 DR；同实现连续和零剂量；原频审计",
                  "固定 300 更新和共同原频复审，计源掩码投影、阶段建算子、审计、出盘和失败。",
                  f"{LOCAL}/{D1}/unified.py", f"{PUBLIC}/{D1}/unified.py"),
                 ("hc_cie_d2_reciprocal_ewald", "hardware_metrics.ewald_metrics, realified_spectrum", "CPU",
                  "无向物理端口计数、固定 ROI Ewald 箱、空场近场实材料白化谱；二维或三维",
                  "公开几何离线开销分列。实际反演另计。", f"{LOCAL}/sub2_interleaved_hardware/hardware_metrics.py",
                  f"{PUBLIC}/sub2_interleaved_hardware/hardware_metrics.py")]
    return {"COHORTS.csv":(COHORT,cohort), "OBSERVATIONS.csv":(OBS,d1+synth+fresnel+vector), "OPERATORS.csv":(OP,operators)}


def write_local(path, fields, entries):
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        writer.writerows(entries)


def append_remote(path, fields, entries):
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        if next(reader) != fields:
            raise ValueError(f"Handbook format changed: {path}")
        indexes = (0,2) if fields == OBS else (0,)
        known = {tuple(row[i] for i in indexes) for row in reader if row}
    old = path.read_bytes()
    newline = "\r\n" if old.count(b"\r\n") > old.count(b"\n") / 2 else "\n"
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator=newline)
    writer.writerows(row for row in entries if tuple(row[i] for i in indexes) not in known)
    if buffer.tell():
        with path.open("ab") as handle:
            if not old.endswith(b"\n"):
                handle.write(newline.encode())
            handle.write(buffer.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handbook", type=Path)
    args = parser.parse_args()
    folder = ROOT/"registry"
    folder.mkdir(exist_ok=True)
    for name,(fields,entries) in rows().items():
        write_local(folder/name, fields, entries)
        if args.handbook:
            append_remote(args.handbook/name, fields, entries)
        print(name, len(entries))


if __name__ == "__main__":
    main()
