"""Package verified Part 2 evidence and stage pages in the existing project checkout."""
from __future__ import annotations

import argparse
import html
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import assets
from register_part2 import SITE


HERE = Path(__file__).resolve().parent
ARCHIVE_PREFIX = "va-cie-part2"
PAGES = {
    "REPORT_PART2_ZH.md": ("index.html", "报告"),
    "FROZEN_SOLVER_ZH.md": ("solver.html", "求解合同"),
    "FROZEN_INVERSE_ZH.md": ("inverse.html", "多频合同"),
    "DATA_CONTRACT_ZH.md": ("data.html", "数据"),
    "BATCH_PARALLELISM_ZH.md": ("parallel.html", "并行与计时"),
    "FOLLOWUP_RESTART_ZH.md": ("pressure.html", "极限压力复核"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复算"),
    "CHAT_HANDOFF.md": ("handoff.html", "交接"),
}
TRACK  = ("large_helmholtz.py", "cudss_factor.py", "large_data.py", "benchmark_a2.py", "fh_cie.py")
TAP = ("gpu_solver.py", "physics_avl_cie.py", "campaign_inputs.py", "cpu_reference.py",
       "cuda_loop.py", "repair_physics.py")
PUBLIC_SUFFIXES = {".md", ".txt", ".py", ".json", ".csv", ".pdf", ".png"}
CONFIGS = ("FROZEN_INVERSE.json", "registry/COHORTS.csv", "registry/OBSERVATIONS.csv", "registry/OPERATORS.csv")
FILTER = {"__pycache__", ".git", "contended", ".acquisition", "tmp"}
MAX_WEB_BYTES = 25_000_000
STUDY_TABLES = ("SOLVER_TABLES_ZH.md", "INVERSE_TABLES_ZH.md", "INVERSE_BOUNDARIES_ZH.md")


def mkdir_copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def inside(path):
    return not any(part in FILTER for part in path.relative_to(HERE).parts)


def archive_files(root):
    if not root.is_dir():
        raise FileNotFoundError(root)
    return (p for p in sorted(root.rglob("*")) if p.is_file() and inside(p))


def zip_path(directory, name, entries):
    target = directory/f"{ARCHIVE_PREFIX}-{name}.zip"
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=4, allowZip64=True) as archive:
        for item, label in entries:
            stored = item.suffix in (".npz", ".png", ".pdf", ".zip")
            archive.write(item, label, compress_type=ZIP_STORED if stored else ZIP_DEFLATED)
    return target


def stage_archives(revision, destination):
    destination.mkdir(parents=True, exist_ok=True)
    result = {}
    root = HERE/"results"
    names = ("6_96", "6_128", "8_128")
    for name in names:
        sources = (root/f"inverse_{revision}"/name, root/f"score_{revision}_{name}")
        entries = [(p, p.relative_to(HERE).as_posix()) for folder in sources for p in archive_files(folder)]
        result[name] = zip_path(destination, name, entries)
    acquisitions = [(p, p.relative_to(HERE).as_posix()) for p in archive_files(HERE/"dataset_multiband")]
    result["acquisitions"] = zip_path(destination, "acquisitions", acquisitions)
    solver = root/f"solver_{revision}"
    result["solver"] = zip_path(destination, "solver", ((p, p.relative_to(HERE).as_posix())
                                                           for p in archive_files(solver)))
    report_dirs = [root/f"analysis_{revision}", root/f"inverse_{revision}"/"shared_1lambda", HERE/"figures"]
    report_dirs.extend(p for p in root.iterdir() if p.is_dir() and
                       (p.name.endswith("_dev_r05") or p.name.startswith(("development_", "analysis_first_")) or
                        p.name in ("defect_dev_shorter_r05", f"inverse_dev_dense_{revision}",
                                   f"score_dev_dense_{revision}", f"score_dev_dense_stage_{revision}")))
    report_sources = [p for folder in report_dirs for p in archive_files(folder)]
    result["analysis"] = zip_path(destination, "analysis", ((p, p.relative_to(HERE).as_posix())
                                                             for p in report_sources))
    local = [*HERE.glob("*.py"), *(p for p in HERE.glob("*.md") if p.name != "TASK_RESUME.md"), HERE/"ORIGINAL_REQUEST.txt",
             *(HERE/p for p in CONFIGS), *(HERE/"verification").glob("*.py"),
             *(HERE/"verification").glob("*.json")]
    source_entries = [(p, p.relative_to(HERE).as_posix()) for p in local if p.is_file()]
    source_entries += [(assets.TRACK_A_SOURCE/name, "inherited/track_a/"+name) for name in TRACK]
    source_entries += [(assets.TAP_SOURCE/name, "inherited/tap/"+name) for name in TAP]
    revisions = (revision, "r08p16", "r10source", "r11phase")
    code_archives = (HERE/"dispatch"/f"code_{number}.zip" for number in revisions)
    source_entries.extend((path, "frozen/"+path.name) for path in code_archives if path.is_file())
    inherited = assets.TRACK_A.parent/"track_D"/"render_site.py"
    if inherited.is_file():
        source_entries.append((inherited, "inherited/site_support/render_site.py"))
    result["source"] = zip_path(destination, "source", source_entries)
    return result


def load_renderer():
    renderer = HERE/"inherited"/"site_support"/"render_site.py"
    if not renderer.is_file():
        renderer = assets.TRACK_A.parent/"track_D"/"render_site.py"
    spec = spec_from_file_location("maxwell_report_renderer", renderer)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load the existing report renderer: {renderer}")
    lib = module_from_spec(spec)
    spec.loader.exec_module(lib)
    lib.PAGES, lib.DETAIL_PAGES = PAGES.copy(), {}
    return lib


def staged_text(src, site):
    return (site/src).read_text(encoding="utf-8")


def figures_index(site):
    root = site/"figures"
    names = {"development_dense_cuda": "RTX 4060 密接力开发例",
             "development_sparse_routes": "稀疏接力开发例",
             "development_8lambda_dense_warm": "8λ Mac 暖启配对",
             "async_schedule_fixed": "RTX 4060 四对象异步时序",
             "async_schedule_dbim": "RTX 4060 DBIM 异步时序"}
    entries = ["# 论文图集", "", "重建图共用介电对比度 χ 的色标。每个确认对象的图保留两种接力和全部六臂。"]
    for heading, files in (
        ("求解器、开发与边界图", [p for p in root.rglob("*.pdf") if p.parent.name != "reconstruction"]),
        ("正式逐对象多频重建", list((root/"reconstruction").glob("*.pdf"))),
    ):
        entries.extend(("", "## "+heading, ""))
        for file in sorted(files):
            name = names.get(file.stem, file.stem)
            path = file.relative_to(site).as_posix()
            preview = file.with_suffix(".png")
            png = f" · [PNG]({preview.relative_to(site).as_posix()})" if preview.is_file() else ""
            entries.append(f"- [{name} PDF]({path})"+png)
    (site/"FIGURES_ZH.md").write_text("\n".join(entries)+"\n", encoding="utf-8")


def link_study_in_index(site):
    research = site.parents[1]
    index = research/"index.html"
    markup = index.read_text(encoding="utf-8")
    marker = "<!-- VA_CIE_PART2_PUBLICATION -->"
    if marker in markup:
        return
    anchor = "<!-- VA_CIE_PART1_PUBLICATION -->"
    position = markup.find(anchor)
    if position < 0:
        position = markup.index('<section class="card">')
    studies = site.relative_to(research).as_posix()+"/"
    entry = (marker+'<section class="card"><h2>6λ–10λ 全波求解与高对比多频成像</h2>'
             '<p>同卡核对支撑消元、单分解摊销和强对比失效，按原无损方程比较六法的密集与三频反演。</p>'
             f'<p><a href="{studies}">中文报告</a> · <a href="{studies}figures.html">同色标图集</a>'
             f' · <a href="{studies}handoff.html">研究交接</a></p></section>\n')
    index.write_text(markup[:position]+entry+markup[position:], encoding="utf-8")


def stage_site(revision, site, release_url, archives):
    site = site.resolve()
    site.mkdir(parents=True, exist_ok=True)
    analysis = HERE/"results"/f"analysis_{revision}"
    static = [*HERE.glob("*.md"), *HERE.glob("*.py"), HERE/"ORIGINAL_REQUEST.txt",
              *(HERE/p for p in CONFIGS), *(analysis.glob("*.csv")), *(analysis.glob("*.json"))]
    for src in static:
        if src.is_file() and src.name != "TASK_RESUME.md":
            target = site/src.relative_to(HERE) if src.parent != analysis else site/src.name
            mkdir_copy(src, target)
    for tree in (HERE/"figures", analysis/"figures"):
        for src in archive_files(tree):
            if src.suffix in (".png", ".pdf"):
                mkdir_copy(src, site/"figures"/src.relative_to(tree))
    for name in STUDY_TABLES:
        mkdir_copy(analysis/name, site/name)
    figures_index(site)
    pages = dict(PAGES, **{"SOLVER_TABLES_ZH.md": ("solver_tables.html", "求解大表"),
                           "INVERSE_TABLES_ZH.md": ("inverse_tables.html", "成像大表"),
                           "INVERSE_BOUNDARIES_ZH.md": ("inverse_boundaries.html", "成像边界"),
                           "FIGURES_ZH.md": ("figures.html", "图集")})
    listing = ["# 原始归档", "", f"[正式发布页]({release_url})", ""]
    listing.extend(f"- [{name}]({release_url.replace('/tag/', '/download/')}/{archive.name})，"
                   f"{archive.stat().st_size/1_000_000:.1f} MB。" for name, archive in archives.items())
    (site/"ARCHIVES.md").write_text("\n".join(listing)+"\n", encoding="utf-8")
    pages["ARCHIVES.md"] = ("archives.html", "原始归档")

    lib = load_renderer()
    lib.PAGES = pages.copy()
    for filename, (html_name, title) in pages.items():
        source = staged_text(filename, site)
        if filename == "REPORT_PART2_ZH.md":
            source = source.replace("(TASK_RESUME.md)", "(CHAT_HANDOFF.md)")
            for name in STUDY_TABLES:
                source = source.replace(f"(results/analysis_{revision}/{name})", f"({name})")
            source = source.replace(f"(results/analysis_{revision}/figures/", "(figures/")
        body = lib.render(source, filename, html_name, site)

        def link(match):
            value = html.unescape(match.group(1))
            path = urlsplit(value)
            if path.scheme or path.netloc or not path.path:
                return match.group(0)
            relative = Path(unquote(path.path))
            local = (site/relative).resolve()
            if local.is_relative_to(site) and local.is_file():
                return match.group(0)
            candidate = (HERE/relative).resolve()
            if (local.is_relative_to(site) and candidate.is_relative_to(HERE) and candidate.is_file() and
                    candidate.suffix in PUBLIC_SUFFIXES and candidate.stat().st_size < MAX_WEB_BYTES):
                mkdir_copy(candidate, local)
                return match.group(0)
            return 'href="archives.html"'

        body = re.sub(r'href="([^"]+)"', link, body)
        nav = " ".join(f'<a href="{file}"'+(' aria-current="page"' if file == html_name else '')+f'>{label}</a>'
                       for file, label in pages.values())
        page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · Maxwell 大电尺寸引擎</title><style>{lib.STYLES}</style>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body><header><a href="../../index.html">Maxwell 研究索引</a><nav>{nav}</nav></header>
<main>{body}</main><footer><a href="{filename}">Markdown 原文</a></footer></body></html>"""
        (site/html_name).write_text(page, encoding="utf-8")
    link_study_in_index(site)
    print(site, len(pages), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--site-checkout", type=Path)
    parser.add_argument("--release-url")
    args = parser.parse_args()
    verified = HERE/"verification"/f"full_{args.revision}.json"
    proof = json.loads(verified.read_text(encoding="utf-8"))
    if proof["status"] != "complete_matrix_verified":
        raise ValueError("The full research verification has not passed")
    archives = stage_archives(args.revision, args.out)
    for name, path in archives.items():
        print(name, path.stat().st_size, path, flush=True)
    if args.site_checkout:
        if not args.release_url:
            parser.error("The Pages archive index requires the existing project's release URL.")
        stage_site(args.revision, args.site_checkout/SITE, args.release_url, archives)


if __name__ == "__main__":
    main()
