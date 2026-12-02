"""Register the frozen observation views and new operator in the handbook."""

import argparse
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.relative_to(ROOT).as_posix()
PREVIOUS = ".artifacts/operator_fixedpoint_isp_20261202/gate1/data"
PUBLIC = "research/isp_xudong_20261203/dir3_em_irwri_tv"
URL = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{PUBLIC}"
DATASET = "em_irwri_tv_gate01_20261203"
BASIN = "em_irwri_tv_basin_20261203"
MARKER = "<!-- EM_IRWRI_TV_GATE01_20261203 -->"


def append_records(file, rows, key_length=1):
    with file.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        existing = {tuple(row[:key_length]) for row in reader if row}
    fresh = [row for row in rows if tuple(row[:key_length]) not in existing]
    if any(len(row) != len(header) for row in fresh):
        raise ValueError(f"Registry schema mismatch for {file}")
    if fresh:
        with file.open("a", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(fresh)


def append_section(file, entry):
    text = file.read_text()
    if MARKER not in text:
        file.write_text(text.rstrip() + "\n\n" + MARKER + "\n" + entry.strip() + "\n")


def load(path):
    return json.loads(path.read_text())


def observations():
    rows = []
    primary = {file.parent.name for file in (HERE / "gate1/runs").glob("*/irwri_tv.json")}
    for case in load(ROOT / PREVIOUS / "manifest.json")["cases"]:
        if case["id"] not in primary:
            continue
        for band in case["bands"]:
            ident = f"{case['id']}--{band}"
            rows.append((DATASET, case["cluster"], ident, band, f"../../operator_fixedpoint_isp_20261202/gate1/data/online/{ident}.npz",
                         "复用父轮原资格和观测。原观测 " + ", ".join(case["originals"])))
    for case in load(HERE / "gate1_probes/data/manifest.json")["cases"]:
        for band in case["bands"]:
            ident = f"{case['id']}--{band}"
            rows.append((DATASET, case["cluster"], ident, band, f"gate1_probes/data/online/{ident}.npz",
                         "父 Part 2 观测重新作发收折。探针退出正式组胜统计。"))
    rows.extend([
        (BASIN, "slab", "cfp0_slab__k2pi_p3_sides_both_full", "continuous",
         "../../operator_fixedpoint_isp_20261202/basin/slab/observation.npz", "原双层平板，13×13 起点"),
        (BASIN, "cylinder", "cfp0_cyl__k2pi_m0to14_ring_full", "continuous",
         "../../operator_fixedpoint_isp_20261202/basin/cylinder/observation.npz", "原分层同心圆柱，13×13 起点"),
    ])
    return rows


def register(handbook):
    append_records(handbook / "COHORTS.csv", [
        (DATASET, "Inv_SLAM 冻结合成与 Institut Fresnel 官方 TM", "二维标量 TM",
         "14 个父资格视图、三条大电尺寸附加视图", "固定噪声、同墙钟、源／收／双留出；已曝光",
         "原数据在父轮工作区和原来源，附加折由 part2_probe_prepare.py 从保存观测导出",
         "B/S/Y、源与接收几何、冻结 mask/Green/材料盒", "已评分；已知材正演与门控诊断",
         BASE, PUBLIC, "REPRODUCE_ZH.md", "gate1/scoring", URL + "/"),
        (BASIN, "Inv_SLAM 父轮两件解析连续标本", "分片解析全波", "两件标本，每件 169 个配对起点",
         "双层平板及分层同心圆柱，冻结连续物理和原计时", "复现包 basin_reference 或父工作区",
         "父轮冻结复场、Green-20 和初点", "已评分；受控吸引盆比较",
         BASE, PUBLIC, "basin/REPRODUCE.md", "basin", URL + "/basin/"),
    ])
    append_records(handbook / "OBSERVATIONS.csv", observations(), key_length=3)
    append_records(handbook / "OPERATORS.csv", [
        ("em_irwri_nine_point", "OpenHelmholtz, Wavefield.update, material_step", "Mac CPU 复双精度",
         "九点 PML、直接环或等效边界，训练掩码接收消元与非负各向同性 TV",
         "稀疏 LU、接收回代及 Gram、每个材料内步、对偶、截止前原 VIE 重解分列",
         BASE + "/irwri_pixel.py", PUBLIC + "/irwri_pixel.py"),
        ("em_mr_csi_box", "mr_csi", "Mac CPU 复双精度", "原 VIE 上实盒和加权二次 TV 乘性因子",
         "电流步、材料评估与原频候选资格共计", BASE + "/mr_csi.py", PUBLIC + "/mr_csi.py"),
    ])
    append_section(handbook / "README.md", f"""
## 九点 EM IR-WRI 的原 VIE 门控

用 `python3 research/experiment_handbook/lookup.py {DATASET} --list-views` 查询完整观测。原生 PML 与 Huygens 对照、双留出入选材料和解析吸引盆一并登记。 [主报告]({URL}/) · [交接]({URL}/handoff.html)
""")
    append_section(handbook / "OPERATORS_ZH.md", f"""
九点 EM IR-WRI 使用 `OpenHelmholtz` 和逐源掩码的接收空间消元。紧域等效边界读取场和法向通量。固定背景空气修正作为单独分支。正演、稀疏 LU、接收投影、凸材料内步及实际原 VIE 验收分别计时。 [实现与结果]({URL}/reproduce.html)
""")
    append_section(handbook / "BASELINES_AND_ERRATA_ZH.md", f"""
## 九点 Helmholtz 的舍入残差与跨算子回归

固定材料可在九点 PDE 上取得近舍入误差的自洽解，原 VIE 的复场仍可能不同。真材料、零对偶且固定正 TV 时，非恒定真材沿收缩方向的一阶 TV 下降超过二次项变化。闭壳弱核的材料梯度在 32 步均指向负对比度，解释了非负盒内的空气锁定。 [原频审计和裁决]({URL}/verdict.html)
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handbook", type=Path)
    register(parser.parse_args().handbook)
