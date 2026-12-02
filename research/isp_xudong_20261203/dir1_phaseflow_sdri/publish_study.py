"""Prepare the project's existing Pages site and a reproducibility release."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
import re
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZipFile

import markdown
from latex2mathml.converter import convert


ROOT = Path(__file__).resolve().parent
SLUG = "isp_xudong_20261203/dir1_phaseflow_sdri"
WORK = f".artifacts/{SLUG}"
PROJECT = f"research/{SLUG}"
REPOSITORY = "https://github.com/migodam/b1-probabilistic-maxwell-imaging"
BASE = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{PROJECT}/"
TAG = "phaseflow-rytov-dbim-20261203"
PAGES = {
    "GATE0_GATE1_REPORT_ZH.md": ("index.html", "主报告"),
    "THEORY_PHASEFLOW_ZH.md": ("theory.html", "理论"),
    "ASTRA_VERDICT_ZH.md": ("verdict.html", "独立裁决"),
    "GATE1_CASES_ZH.md": ("cases.html", "逐案结果"),
    "GALLERY_ZH.md": ("gallery.html", "图库"),
    "EXPERIMENT_CONTRACT_ZH.md": ("contract.html", "实验合同"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "CHAT_HANDOFF_ZH.md": ("handoff.html", "交接"),
    "NEON_AUDIT_ZH.md": ("neon.html", "Neon 复核"),
}
TICK = chr(96)
MATH_OR_CODE = re.compile(
    rf"(?P<code>{TICK*3}[\s\S]*?{TICK*3}|~~~[\s\S]*?~~~|{TICK}[^{TICK}\n]*{TICK})|"
    r"(?P<block>\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])|"
    r"(?P<paren>\\\([^\n]+?\\\))|(?P<inline>\$[^\n$]+\$)"
)
STYLE = """
:root{color-scheme:light;--ink:#1e3441;--line:#d7e1e5;--paper:#f3f7f7;--link:#00597a}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:17px/1.72 system-ui,"PingFang SC",sans-serif}
header{border-bottom:1px solid var(--line);background:var(--paper)}
nav,main,footer{width:min(1080px,calc(100% - 2rem));margin-inline:auto}
nav{padding:.9rem 0;display:flex;flex-wrap:wrap;gap:.25rem 1.12rem}nav [aria-current]{font-weight:700}
main{padding:2rem 0 2.6rem}footer{border-top:1px solid var(--line);padding:1rem 0 2rem}
h1,h2,h3{line-height:1.3}h1{font-size:clamp(1.82rem,4vw,2.65rem);margin-top:0}
h2{margin-top:1.85rem}p,li{max-width:94ch}a{color:var(--link);text-underline-offset:.2em}
code{font-size:.9em}pre{overflow:auto;padding:.8rem 1rem;background:var(--paper)}
math[display=block]{margin:1rem auto;max-width:100%;overflow:auto}
img{width:100%;height:auto;display:block;border:1px solid var(--line);margin-top:.6rem}
.table-scroll{width:100%;overflow:auto;margin:.6rem 0 1.3rem}
table{border-collapse:collapse;width:100%;font-size:.89rem;font-variant-numeric:tabular-nums}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:.5rem .6rem}
th{background:var(--paper)}@media(max-width:650px){body{font-size:16px}td,th{min-width:7rem}main{padding-top:1.5rem}}
"""


def write_gallery():
    gallery = [
        "# 吸引盆、相移与同色标材料",
        "蓝色格为连续解析原频复场与材料同时通过。十字标出真值。每个标本的材料图共享同一非负对比度色标。",
        "## 双层平板",
        "![两档预算的平板材料吸引盆](basin/slab/basin_wall.png)",
        "![平板的三个配对起点与终点](basin/slab/same_scale_materials.png)",
        "![平板三个入射角的透射相位路径](astra_check_slab_winding.png)",
        "## 同心高对比 TM 圆柱",
        "![两档预算的圆柱材料吸引盆](basin/cylinder/basin_wall.png)",
        "![圆柱的配对增益、反例与空气起点](basin/cylinder/same_scale_materials.png)",
        "## 各 Gate-1 标本",
        "上排为各方法原始终点，下排为墙钟内按原频复场审计入选的材料。实测参考格留给已知实物标记。"
    ]
    names = [
        ("Austria εr=7 半环", "gate1/scoring/figures/austria_eps7_400MHz__half_fold.png"),
        ("闭壳弱核阳性", "gate1/scoring/figures/closed_shell__full.png"),
        ("Fresnel Twin 2+4 GHz", "gate1/scoring/figures/fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01.png"),
        ("Part 2 多环体 0012", "gate1/part2/scoring/figures/part2_main_0012__6l.png"),
    ]
    for name, rel in names:
        if (ROOT / rel).is_file():
            gallery += ["### " + name, f"![{name}的原始与入选终点]({rel})"]
    gallery += ["[20 个观测的逐案图链接](GATE1_CASES_ZH.md) · [主报告](GATE0_GATE1_REPORT_ZH.md)"]
    (ROOT / "GALLERY_ZH.md").write_text("\n\n".join(gallery) + "\n")


def render(source):
    formulas = {}

    def latex(match):
        if match["code"]:
            return match[0]
        block = match["block"] is not None
        border = 2 if block or match["paren"] else 1
        formula = match[0][border:-border].strip()
        key = f"PHASEMATH{len(formulas)}END"
        try:
            converted = convert(formula, display="block" if block else "inline")
        except (ValueError, KeyError):
            converted = f"<code>{escape(formula)}</code>"
        formulas[f"<p>{key}</p>" if block else key] = converted
        return f"\n\n{key}\n\n" if block else key

    fragment = markdown.markdown(MATH_OR_CODE.sub(latex, source), extensions=("tables", "fenced_code"))
    for needle, formula in formulas.items():
        fragment = fragment.replace(needle, formula)
    for file, (html, _) in PAGES.items():
        fragment = fragment.replace(f'href="{file}"', f'href="{html}"')
    return fragment.replace("<table>", '<div class="table-scroll"><table>').replace(
        "</table>", "</table></div>")


def site_sources():
    allowed = [*PAGES, "gradient_check_ZH.md", "COST_LEDGER.json", "GATE1_COMPARISON.json",
        "gradient_check_results.json", "astra_check_phaseflow.json", "astra_check_gate0.json",
        "astra_check_gate1.json", "astra_check_literature_verify.json", "astra_check_slab_winding.png",
        "gate1/INPUT_QUALIFICATION_ZH.md", "gate1/RESULTS_ZH.md", "gate1/PART2_CONTRACT_ZH.md",
        "gate1/online_registry.json", "gate1/input_audit.json", "gate1/preserved_previews_cost.json",
        "gate1/observed_shadow.json",
        "gate1/scoring/gate1_comparisons.json", "basin/SUMMARY.json", "basin/diagnostic/summary.json",
        "gate1/part2/online_eligibility.json", "gate1/part2/scoring/recovery_cost.json"]
    for key in ("gate1", "gate1/part2"):
        allowed.extend([key + "/scoring/metrics.csv", key + "/scoring/coverage.csv"])
    files = [ROOT / f for f in allowed]
    files += sorted(ROOT.glob("*.py"))
    files += sorted((ROOT / "gate1").glob("*.py"))
    files += sorted((ROOT / "basin").glob("*/*.png"))
    files += sorted((ROOT / "gate1").glob("**/scoring/figures/*.png"))
    files += sorted((ROOT / "gate1/part2").glob("*_upper.json"))
    files += [ROOT / f"astra_check_part2.{ext}" for ext in ("py", "json")]
    files += sorted((ROOT / "gate1/part2/scoring_initial").glob("*.csv"))
    return files


def compression_inputs():
    paths = site_sources() + [ROOT / "RELEASE_NOTES.md"]
    for pattern in ("basin/*/*/*", "basin/diagnostic/*.csv",
                    "gate1/runs/*/*", "gate1/part2/runs/*/*",
                    "gate1/part2/upper_material/*.npy", "gate1/part2/scoring/*cost.json"):
        paths.extend(root_path for root_path in ROOT.glob(pattern)
                     if root_path.is_file() and not root_path.name.endswith(".tmp"))
    return sorted(set(paths))


def pack():
    target = ROOT / (TAG + ".zip")
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as zip_file:
        for path in compression_inputs():
            zip_file.write(path, arcname=str(Path(SLUG) / path.relative_to(ROOT)))
    print(target)


def site(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for path in site_sources():
        target = directory / path.relative_to(ROOT)
        target.parent.mkdir(exist_ok=True, parents=True)
        if path.suffix == ".csv":
            target.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        else:
            copy2(path, target)
    for file, (html, label) in PAGES.items():
        nav = " ".join('<a href="{}"{}>{}</a>'.format(href,
                         ' aria-current="page"' if href == html else '', escape(title))
                       for href, title in PAGES.values())
        source = render((ROOT / file).read_text())
        (directory / html).write_text(
            '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(label)} · Phase-Flow 全波反演</title><style>{STYLE}</style></head>'
            f'<body><header><nav aria-label="研究章节">{nav}</nav></header><main>{source}</main>'
            '<footer><a href="../../experiment_handbook/">Maxwell 逆散射实验手册</a> · '
            f'<a href="{REPOSITORY}/releases/tag/{TAG}">源码、计时轨迹和复算资料</a></footer></body></html>\n')


def append_csv(path, rows, indices):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        registered = {tuple(row[i] for i in indices) for row in reader if row}
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for row in rows:
            if len(row) != len(columns):
                raise ValueError(f"{path.name} columns: expected {len(columns)}, got {len(row)}.")
            key = tuple(row[i] for i in indices)
            if key not in registered:
                writer.writerow(row)
                registered.add(key)


def append_note(path, content):
    source = path.read_text()
    mark = "<!-- phaseflow_rytov_dbim_20261203 -->"
    if mark not in source:
        path.write_text(source.rstrip() + "\n\n" + mark + "\n\n" + content.rstrip() + "\n")


def register(handbook):
    basin, physical = "phaseflow_analytic_20261203", "phaseflow_gate1_20261203"
    append_csv(handbook / "COHORTS.csv", [
        (basin, "Cayley 门控封存的连续解析观测与 Green 算子", "二维 TM 与层状传播",
         "两件独立已知层界材料，每件 169 个起点和两墙钟预算", "原连续散射场及原频 VIE",
         "数据按上一轮的公开资料包取得", "原散射复场、入射场、G/R、参数盒",
         "配对吸引盆、稳定核和原频终点核验", WORK, PROJECT, "GATE0_GATE1_REPORT_ZH.md",
         "basin/SUMMARY.json", BASE),
        (physical, "既有合成、Fresnel 官方 TM 和 Part 2 的 TAP 冻结折", "二维标量 TM 派生视图",
         "20 个物理观测视图，孔径与损耗律按物体配对",
         "复用带噪道、两轴留出、2→6λ 的 96² 频差、固定 Mac CPU 墙钟",
         "公开代码及派生指标，官方观测按源资料取得", "训练掩码、复场、空场和源收位置",
         "Gate-1 已曝光物理挑战，三个留出折离线重解", WORK, PROJECT, "REPRODUCE_ZH.md",
         "gate1/scoring/metrics.csv, gate1/part2/scoring/metrics.csv", BASE),
    ], (0,))
    rows = [
        (basin, "双层平板", "cfp0_slab__k2pi_p3_sides_both_full", "r01",
         "../../operator_fixedpoint_isp_20261202/basin/slab/observation.npz",
         "归档两个出射侧的散射幅度，目标上界和墙钟合同见复现"),
        (basin, "同心圆柱", "cfp0_cyl__k2pi_m0to14_ring_full", "r01",
         "../../operator_fixedpoint_isp_20261202/basin/cylinder/observation.npz",
         "15 个非负模式按 sqrt(2) 还原 29 实体接收角"),
    ]
    registry = json.loads((ROOT / "gate1/input_audit.json").read_text())["cases"]
    for ident, row in registry.items():
        for band in row["bands"]:
            if row["source"] == "legacy":
                path = f"../../operator_fixedpoint_isp_20261202/gate1/data/online/{ident}--{band}.npz"
                note = "Cayley 父轮原观测与训练掩码，官方空场仅训练通道"
            else:
                path = f"../../part2_tap_ready_20261202/inputs/paired/online/{ident}.npz"
                note = "2→6λ 两端采用 TAP 96² 训练折，原 Part 2 观测与三留出折"
            rows.append((physical, row["cluster"], f"{ident}--{band}", band, path, note))
    append_csv(handbook / "OBSERVATIONS.csv", rows, (0, 2))
    append_csv(handbook / "OPERATORS.csv", [
        ("phaseflow_vie_port_metric", "phaseflow_metric.py::PhaseFlowMetric 与 gate1/continuation.py",
         "Mac arm64 复双精度", "端点平滑相干与 log 包络，只连接同源合法角或同实体收发频边",
         "原频审计、变换迭代、线搜和阶段切换收费", WORK + "/phaseflow_metric.py",
         PROJECT + "/phaseflow_metric.py"),
    ], (0,))
    append_note(handbook / "README.md",
        f"## Phase-Flow 免解缠复相干\n\n查询 {basin} 与 {physical} 定位两件解析盆和 20 个物理视图。"
        f"平板增益集中在所检未严重跳周格点，圆柱同预算未扩大。 [报告]({BASE}) · [交接]({BASE}handoff.html)")
    append_note(handbook / "DATASETS_ZH.md",
        f"## Phase-Flow 冻结观测\n\n{physical} 复用官方 Fresnel 全带与真实掩码、Cayley 合成与 "
        f"Part 2 的 6λ／96² TAP 训练折。 [条件与逐案图]({BASE}cases.html)")
    append_note(handbook / "OPERATORS_ZH.md",
        f"## 原频 VIE 的复相干切线\n\nphaseflow_vie_port_metric 在共享掩码上提供实线性 JVP 和 VJP，"
        f"原频留出通过付费材料重解。 [数学与复算]({BASE}theory.html)")
    append_note(handbook / "BASELINES_AND_ERRATA_ZH.md",
        f"## 间隔留出与相位邻接\n\n四个 Fresnel 单频间隔留出在真正相邻的同源接收角上没有合法边。"
        f"把剩余端口重新当相邻会改变允许的角范围。端点平滑复积在一端真零仍有有界导数。"
        f" [边数及门控]({BASE}cases.html)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worktree", type=Path)
    args = parser.parse_args()
    write_gallery()
    site(args.worktree / PROJECT)
    register(args.worktree / "research/experiment_handbook")
    pack()


if __name__ == "__main__":
    main()
