"""Stage the verified Route B evidence in the existing Maxwell research site."""
from __future__ import annotations

import argparse
import csv
import html
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

HERE=Path(__file__).resolve().parent
REPOSITORY="migodam/b1-probabilistic-maxwell-imaging"
SLUG="pde_response_tsom_20261202"
MARKER="<!-- PDE_RESPONSE_TSOM_20261202 -->"
RELEASE="https://github.com/"+REPOSITORY+"/releases/tag/pde-response-tsom-20261202"
RENDER=HERE.parent/"hc_cie_large_scale_20261130/track_D/render_site.py"
PAGES={"REPORT_ROUTE_B_ZH.md":("index.html","报告"),
       "THEORY_REFINEMENT_B_ZH.md":("theory.html","理论"),
       "ROUTE_B_TABLES_ZH.md":("tables.html","实验大表"),
       "DATA_SOURCES_ZH.md":("data.html","观测"),
       "REPRODUCE_ZH.md":("reproduce.html","复现"),
       "FIGURES_ZH.md":("figures.html","图集"),
       "CHAT_HANDOFF.md":("handoff.html","交接")}
OPERATOR=["pde_response_tsom_route_b","StageSpace, MatchedCurrent","Mac CPU / RTX4060 cuDSS",
          "固定宏阶段参考，九点物理响应保护 Fourier 结构，逐源掩码共用 Hard 与 Soft 增量秩与仿射锚。",
          "原方程付费资格、FFT、LU与三角、QR/SVD、缓存、接收投影及双精度独立重解分别计费。",
          f".artifacts/{SLUG}/routeb_online.py",f"research/{SLUG}/routeb_online.py"]


def pathcopy(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    copyfile(source,dest)


def metadata():
    for p in HERE.iterdir():
        if p.is_file() and p.suffix in (".py",".md",".csv",".json",".txt") and p.name not in (
                "TASK_RESUME.md","NEON_BRIEF_ZH.md"):
            yield p
    for directory in ("data","verification","figures","dispatch"):
        for p in (HERE/directory).glob("*"):
            if p.is_file() and p.suffix in (".md",".csv",".json",".png",".pdf",".py"):
                if p.name not in ("PERSISTENT_WORKERS.json","OFFLINE_SCORING_WATCHER.json"):
                    yield p


def register(project, prefix):
    operator=project/"research/experiment_handbook/OPERATORS.csv"
    with operator.open(newline="",encoding="utf-8") as handle:
        exists={r["operator"] for r in csv.DictReader(handle)}
    if OPERATOR[0] not in exists:
        with operator.open("a",newline="",encoding="utf-8") as handle:
            csv.writer(handle,lineterminator="\n").writerow(OPERATOR)
    handbook=project/"research/experiment_handbook/README.md"
    if MARKER not in handbook.read_text(encoding="utf-8"):
        with handbook.open("a",encoding="utf-8") as handle:
            handle.write("\n"+MARKER+"\n\n## PDE 响应增量空间的四层判别\n\n"
                         f"使用 `python3 research/experiment_handbook/lookup.py --operator {OPERATOR[0]}` 定位。"
                         f"固定秩、仿射锚和原方程，复测九点响应的材料效应。 [报告]({prefix}) · [复现]({prefix}reproduce.html)\n")


def stage_site(project):
    destination=project/"research"/SLUG
    destination.mkdir(parents=True,exist_ok=True)
    for f in metadata():
        pathcopy(f,destination/f.relative_to(HERE))
    for d in ("scoring","development/layer1","development/angles","development/full_schur",
              "development/layer2_protected_residual","development/layer2_protected_residual_full",
              "development/rolling_score","development/tq_weighted_identity","development/tq_transfer",
              "verification/scorer_parent_replay","score_large"):
        for f in (HERE/d).rglob("*"):
            if f.is_file() and f.suffix in (".json",".csv") and f.stat().st_size<16_000_000:
                pathcopy(f,destination/f.relative_to(HERE))
    body=["# 同色标图集","","每组重建使用同一对比度色标。PDF 适合核对图中文字和轨迹。",""]
    for f in sorted((HERE/"figures").glob("*.pdf")):
        label=f.stem.replace("_"," ")
        body.append(f"- [{label} · PDF](figures/{f.name}) · [PNG](figures/{f.with_suffix('.png').name})")
    (destination/"FIGURES_ZH.md").write_text("\n".join(body)+"\n",encoding="utf-8")
    spec=spec_from_file_location("routeb_report_render",RENDER)
    render=module_from_spec(spec)
    spec.loader.exec_module(render)
    render.PAGES,render.DETAIL_PAGES=PAGES,{}
    for md,(page,navtitle) in PAGES.items():
        text=(destination/md).read_text(encoding="utf-8")
        content=render.render(text,md,page,destination)
        nav=" ".join(f'<a href="{url}"'+(' aria-current="page"' if page==url else '')+f'>{label}</a>' for url,label in PAGES.values())
        title=html.escape(navtitle)
        page_content=f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · PDE 响应 FFT-TSOM</title><style>{render.STYLES}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script></head>
<body><header><a href="../index.html">Maxwell 逆散射研究</a><nav>{nav}</nav></header>
<main>{content}</main><footer><a href="{md}">Markdown 原文</a> · <a href="{RELEASE}">封存回执与数组</a></footer></body></html>'''
        (destination/page).write_text(page_content,encoding="utf-8")
    index=project/"research/index.html"
    old=index.read_text(encoding="utf-8")
    if MARKER not in old:
        where=old.find("<!-- PCIE_FFT_TSOM_20261202 -->")
        if where<0:
            where=old.index('<section class="card">')
        prefix=SLUG+"/"
        card=(MARKER+'<section class="card"><h2>九点 PDE 响应与同秩 FFT-TSOM</h2>'
              '<p>四层物理判别、错参考材料反例、同付费盲测。</p>'
              f'<p><a href="{prefix}">中文报告</a> · <a href="{prefix}theory.html">公式</a>'
              f' · <a href="{prefix}handoff.html">交接</a></p></section>\n')
        index.write_text(old[:where]+card+old[where:],encoding="utf-8")
    register(project,"../"+SLUG+"/")


def stage_archives(out):
    out.mkdir(parents=True,exist_ok=True)
    payload=set(metadata())
    for layer in ("development","scoring","score_large","online","dispatch/returned"):
        for f in (HERE/layer).rglob("*"):
            if f.is_file() and f.suffix in (".json",".npz",".csv",".md") and not f.name.endswith(".error.json"):
                if "mpl" not in f.relative_to(HERE).parts:
                    payload.add(f)
    name=out/"routeb-evidence.zip"
    temp=name.with_suffix(".partial")
    with ZipFile(temp,"w",ZIP_DEFLATED,compresslevel=2) as bundle:
        for source in sorted(payload):
            bundle.write(source,source.relative_to(HERE).as_posix(),
                         compress_type=ZIP_STORED if source.suffix in (".npz",".pdf",".png") else ZIP_DEFLATED)
    temp.replace(name)
    return name


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--site-root",type=Path)
    cli.add_argument("--archives",type=Path)
    cli.add_argument("--register-local",action="store_true")
    args=cli.parse_args()
    if args.register_local:
        register(HERE.parents[1],"https://migodam.github.io/"+REPOSITORY.split("/")[-1]+"/research/"+SLUG+"/")
    if args.archives:
        print(stage_archives(args.archives))
    if args.site_root:
        stage_site(args.site_root.resolve())


if __name__=="__main__":
    main()
