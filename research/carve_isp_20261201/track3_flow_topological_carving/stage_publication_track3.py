"""Prepare publication files in the isolated existing project worktree."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re
import shutil
import sys

from register_track3 import RELATIVE


HERE = Path(__file__).resolve().parent
DOCS = {
    "REPORT_TRACK3_ZH.md": "index.html",
    "CARVE_THEORY_DISCOVERY_ZH.md": "theory.html",
    "REPRODUCE_ZH.md": "reproduce.html",
    "INDEPENDENT_AUDIT_ZH.md": "audit.html",
    "CHAT_HANDOFF.md": "handoff.html",
    "INPUTS_TRACK3_ZH.md": "inputs.html",
}
TITLES = {
    "index.html": "有限孔核更新与原频散射",
    "theory.html": "代数、变分推导与原创性",
    "reproduce.html": "第三线复现",
    "audit.html": "独立核验",
    "handoff.html": "研究交接",
    "inputs.html": "观测与数据登记",
}
CONTRACTS = (
    "STAGE1_FROZEN_ZH.md", "STAGE2_FROZEN_ZH.md", "FRESH20_DESIGN_ZH.md",
    "CONTROLS_CONTRACT_ZH.md", "PORTABLE_DEPENDENCIES_ZH.md",
    "ANALYSIS_REPRODUCE_ZH.md", "PACKAGE_TRACK3_RELEASE_ZH.md",
    "VOXEL_ATTRIBUTION_ADDENDUM_ZH.md", "PHYSICAL_QUESTIONS_ZH.md",
)


def render(source, filename):
    import markdown

    formulae = []

    def protect(match):
        formulae.append(escape(match.group()))
        return f"CARVEFORMULA{len(formulae)-1:05d}END"

    source = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)", protect, source, flags=re.S)
    for name, target in DOCS.items():
        source = source.replace(f"]({name})", f"]({target})")
    body = markdown.markdown(source, extensions=["tables","fenced_code","toc"])
    for i, formula in enumerate(formulae):
        body = body.replace(f"CARVEFORMULA{i:05d}END", formula)
    nav = [
        ("index.html", "研究报告"), ("theory.html", "理论"), ("reproduce.html", "复现"),
        ("audit.html", "核验"), ("inputs.html", "输入"), ("handoff.html", "交接"),
        ("../../experiment_handbook/", "实验手册"),
    ]
    links = "".join(f'<a href="{target}"'+(' aria-current="page"' if target == filename else '')+
                    f'>{title}</a>' for target,title in nav)
    title = TITLES[filename]
    return """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="track3.css">
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<title>""" + escape(title) + """ · Track 3</title></head>
<body><header><nav>""" + links + """</nav></header><main>""" + body + """</main></body></html>
"""


CSS = """
:root{color-scheme:light;--text:#162b36;--accent:#006776;--line:#cfdee2;--bg:#fbfdfd}
*{box-sizing:border-box}body{margin:0;color:var(--text);background:var(--bg);font:16px/1.68 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
header{background:#082c37;padding:.65rem 1rem}nav{display:flex;gap:.9rem 1.35rem;flex-wrap:wrap;max-width:69rem;margin:auto}
nav a{color:#e9fbfa;font-size:.92rem;font-weight:650;text-decoration:none}nav a[aria-current=page]{text-decoration:underline;text-underline-offset:.35em}
main{max-width:71rem;margin:auto;padding:2.3rem 1rem 4rem}h1{font-size:clamp(1.7rem,4vw,2.5rem);line-height:1.22;margin:.2rem 0 1.1rem}
h2{margin-top:2.1rem;border-bottom:1px solid var(--line);padding-bottom:.35rem}h3{margin-top:1.5rem}
a{color:var(--accent);text-underline-offset:.17em}table{max-width:100%;display:block;overflow:auto;border-collapse:collapse;margin:1.2rem 0}
td,th{padding:.45rem .65rem;text-align:left;border:1px solid var(--line);font-variant-numeric:tabular-nums}
th{background:#eaf3f3}tr:nth-child(even){background:#f2f7f8}
img{max-width:100%;height:auto}pre{overflow:auto;background:#eaf3f3;padding:1rem;border:1px solid var(--line);border-radius:.2rem}
code{font-family:ui-monospace,SFMono-Regular,monospace;font-size:.87em}mjx-container[display]{overflow-x:auto;overflow-y:hidden}
"""


def stage(worktree):
    target = worktree / RELATIVE
    target.mkdir(parents=True, exist_ok=True)
    for markdown_name, rendered_name in DOCS.items():
        source = HERE / markdown_name
        text = source.read_text(encoding="utf-8")
        if any(marker in text for marker in ("<!-- CONFIRMATION_", "<!-- FINAL_TAP_", "<!-- HANDOFF_")):
            raise ValueError("The research conclusion is still pending")
        (target / rendered_name).write_text(render(text, rendered_name), encoding="utf-8")
    (target / "track3.css").write_text(CSS.strip()+"\n", encoding="utf-8")
    source_files = sorted(HERE.glob("*.py"))
    documents = [HERE/name for name in (*DOCS, *CONTRACTS)]
    copy = source_files + documents + [HERE/"STAGE2_CONFIG.json",
                                       HERE/"controls_smoke_common.json", HERE/"controls_smoke_dense.json"]
    copy.extend(sorted(HERE.glob("audit*.json")))
    table_directories = ("confirmation_tables", "fresh_only_summary", "analysis_fresh_attribution")
    directories = [HERE/"figures", *(HERE/"results"/name for name in table_directories),
                   HERE/"verification", HERE/"theory_sources"]
    for directory in directories:
        for file in directory.rglob("*"):
            rel = file.relative_to(directory)
            if not file.is_file() or any(piece.startswith(".") for piece in rel.parts):
                continue
            if directory.name == "verification":
                if len(rel.parts) != 1 or file.suffix not in (".json", ".npz") or file.stat().st_size > 8_000_000:
                    continue
            elif file.suffix not in (".png", ".pdf", ".json", ".csv", ".md"):
                continue
            copy.append(file)
    for directory in (HERE/"results").glob("score_*"):
        if directory.name in ("score_screen_preflight","score_screen_v2"):
            continue
        copy.extend(file for file in (directory/"scores.csv", directory/"OFFLINE_COST.json") if file.is_file())
    for directory in (HERE/"results").glob("confirm_score_*"):
        copy.extend(file for file in (directory/"scores.csv", directory/"OFFLINE_COST.json") if file.is_file())
    for file in copy:
        dest = target / file.relative_to(HERE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worktree", type=Path, required=True)
    p.add_argument("--markdown-runtime", type=Path, required=True)
    opts = p.parse_args()
    sys.path.insert(0, str(opts.markdown_runtime.resolve()))
    print(stage(opts.worktree))
