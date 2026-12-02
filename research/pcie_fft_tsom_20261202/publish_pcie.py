"""Stage the P-CIE report and reproducibility archive in the existing Maxwell project."""
from __future__ import annotations

import argparse
import csv
import html
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


HERE = Path(__file__).resolve().parent
PART2 = HERE.parent/"va_cie_tap_20261201/part2_large_scale_engine"
SITE_NAME = "pcie_fft_tsom_20261202"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pcie-fft-tsom-20261202"
RENDER = HERE.parent/"hc_cie_large_scale_20261130/track_D/render_site.py"
PAGES = {
    "REPORT_PCIE_ZH.md": ("index.html","报告"),
    "THEORY_PCIE_ZH.md": ("theory.html","谱与公式"),
    "TABLES_PCIE_ZH.md": ("tables.html","实验表"),
    "DATA_SOURCES_ZH.md": ("data.html","观测合同"),
    "REPRODUCE_ZH.md": ("reproduce.html","复现"),
    "FIGURES_ZH.md": ("figures.html","图集"),
    "CHAT_HANDOFF.md": ("handoff.html","交接"),
}


def copy(source, destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,destination)


def publishable():
    accepted = {".md",".txt",".json",".csv",".py",".pdf",".png"}
    for source in sorted(HERE.iterdir()):
        if source.is_file() and source.suffix in accepted and source.name not in {"TASK_RESUME.md"}:
            yield source
    for directory in ("spectrum","verification","data","figures"):
        for source in sorted((HERE/directory).glob("*")):
            if source.is_file() and source.suffix in accepted:
                yield source


def archive_one(root, files):
    part = root.with_suffix(".tmp.zip")
    with ZipFile(part,"w",ZIP_DEFLATED,compresslevel=2) as dest:
        for source, name in files:
            kind = ZIP_STORED if source.suffix in (".npz",".png",".pdf") else ZIP_DEFLATED
            dest.write(source,name,compress_type=kind)
    part.replace(root)
    return root


def stage_archives(out):
    out.mkdir(parents=True,exist_ok=True)
    base=[(source,source.relative_to(HERE).as_posix()) for source in publishable()]
    for source in sorted((HERE/"dispatch").glob("*.py")):
        base.append((source,source.relative_to(HERE).as_posix()))
    for parent in ("scoring","scoring_reconciled","scoring_fresnel_coarse","score_large",
                   "fixed_current","development","spectrum","frozen_single_source"):
        for source in sorted((HERE/parent).rglob("*")):
            if source.is_file() and source.suffix in {".csv",".json",".npz",".py"}:
                base.append((source,source.relative_to(HERE).as_posix()))
    for source in (HERE/"data").glob("*.py"):
        base.append((source,source.relative_to(HERE).as_posix()))
    return archive_one(out/"pcie-evidence.zip",dict((label,(source,label)) for source,label in base).values())


def link_catalog(root, site):
    index=root/"research/index.html"
    content=index.read_text(encoding="utf-8")
    marker="<!-- PCIE_FFT_TSOM_20261202 -->"
    if marker not in content:
        where=content.find("<!-- VA_CIE_PART2_PUBLICATION -->")
        if where<0:
            where=content.index('<section class="card">')
        route=site.relative_to(root/"research").as_posix()+"/"
        entry=(f'{marker}<section class="card"><h2>九点 Helmholtz 逆与 FFT-TSOM 受限电流</h2>'
               '<p>复测谱、精确 FFT Gram 费用和多频暖电流交接。</p>'
               f'<p><a href="{route}">中文报告</a> · <a href="{route}theory.html">推导</a>'
               f' · <a href="{route}handoff.html">交接</a></p></section>\n')
        index.write_text(content[:where]+entry+content[where:],encoding="utf-8")
    operator=root/"research/experiment_handbook/OPERATORS.csv"
    with operator.open(newline="",encoding="utf-8") as stream:
        recorded={row["operator"] for row in csv.DictReader(stream)}
    if "pcie_fft_tsom_r2" not in recorded:
        with operator.open("a",newline="",encoding="utf-8") as stream:
            csv.writer(stream,lineterminator="\n").writerow([
                "pcie_fft_tsom_r2","CurrentStep, RestrictedMetric","Mac CPU / RTX4060 cuDSS",
                "原 FFT-TSOM 坐标的九点/精确 FFT Gram，按训练端口及原状态作二次线步。",
                "按外部实付墙钟、静态/动态 LU、FFT、缓存 RHS、小 Cholesky 和原 Maxwell 资格计费。",
                ".artifacts/pcie_fft_tsom_20261202/pcie_core.py",
                f"research/{SITE_NAME}/pcie_core.py"])
    handbook=root/"research/experiment_handbook/README.md"
    if handbook.is_file() and marker not in handbook.read_text(encoding="utf-8"):
        with handbook.open("a",encoding="utf-8") as stream:
            stream.write(f"\n{marker}\n## FFT-TSOM 受限电流的九点与精确 FFT Gram\n\n"
                         f"固定材料谱、逐案反演及实际计费复用原无损圆盘核。 "
                         f"[报告](../{SITE_NAME}/) · [复现](../{SITE_NAME}/reproduce.html)\n")


def stage_site(root, *, release):
    site=root/"research"/SITE_NAME
    site.mkdir(parents=True,exist_ok=True)
    for source in publishable():
        if source.stat().st_size<25_000_000:
            copy(source,site/source.relative_to(HERE))
    files=["# 同色标图集","", "重建图使用 χ 从 0 到 20 的共同色标。",""]
    for source in sorted((site/"figures").glob("*.pdf")):
        label=source.stem.replace("_"," ")
        files.append(f"- [{label} · PDF](figures/{source.name}) · [PNG](figures/{source.with_suffix('.png').name})")
    (site/"FIGURES_ZH.md").write_text("\n".join(files)+"\n",encoding="utf-8")
    for container in ("scoring","scoring_reconciled","scoring_fresnel_coarse","score_large"):
        for source in sorted((HERE/container).rglob("*")):
            if source.is_file() and (source.suffix==".csv" or source.name in {"summary.json","SCORE_SUMMARY.json"}):
                if source.stat().st_size<10_000_000:
                    copy(source,site/source.relative_to(HERE))
    p = site/"CHAT_HANDOFF.md"
    if release:
        with p.open("a",encoding="utf-8") as handle:
            handle.write(f"\n[归档发布]({RELEASE})\n")
    pages={filename: meta for filename,meta in PAGES.items() if (site/filename).is_file()}
    spec=spec_from_file_location("pcie_report_renderer",RENDER)
    library=module_from_spec(spec)
    spec.loader.exec_module(library)
    library.PAGES,library.DETAIL_PAGES=pages.copy(),{}
    for filename,(page,title) in pages.items():
        doc=(site/filename).read_text(encoding="utf-8")
        doc=doc.replace("[谱数组](spectrum/)","[谱测量回执](spectrum/austria_eps4_400MHz.json)")
        markup=library.render(doc,filename,page,site)
        nav=" ".join(f'<a href="{dest}">{label}</a>' for dest,label in pages.values())
        document=f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · FFT-TSOM 受限电流</title><style>{library.STYLES}</style>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body><header><a href="../index.html">Maxwell 研究</a><nav>{nav}</nav></header>
<main>{markup}</main><footer><a href="{filename}">Markdown 原文</a></footer></body></html>"""
        (site/page).write_text(document,encoding="utf-8")
    link_catalog(root,site)
    return site


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site-root",type=Path)
    p.add_argument("--archives",type=Path)
    p.add_argument("--release-link",action="store_true")
    args=p.parse_args()
    if args.archives:
        print(stage_archives(args.archives))
    if args.site_root:
        print(stage_site(args.site_root,release=args.release_link))


if __name__=="__main__":
    main()
