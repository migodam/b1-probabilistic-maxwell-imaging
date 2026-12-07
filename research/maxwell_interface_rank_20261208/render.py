"""Render the research notes as static HTML with mathematical notation."""

from html import escape
from pathlib import Path
import re

import markdown


HERE=Path(__file__).resolve().parent
PAGES={
    "REPORT_ZH.md":("index.html","主报告"),
    "THEORY_ZH.md":("theory.html","定理"),
    "bulk_REPORT_ZH.md":("bulk.html","三维归因"),
    "te_REPORT_ZH.md":("te.html","TE 盲测"),
    "VECTOR_ZH.md":("vector.html","三维盲测"),
    "REPRODUCE_ZH.md":("reproduce.html","复现"),
}


def write(source,output,label):
    md=(HERE/source).read_text()
    live={a:b for a,b in PAGES.items() if (HERE/a).exists()}
    for target,(href,_) in live.items():
        md=re.sub(r"\]\("+re.escape(target)+r"(?=\)|#)",f"]({href}",md)
    chunks=re.split(r"(\\\(.+?\\\)|\\\[.+?\\\]|\$\$.+?\$\$)",md,flags=re.S)
    for k in range(1,len(chunks),2):
        chunks[k]=escape(chunks[k],quote=False).replace("\\","&#92;").replace("_","&#95;")
    text=markdown.markdown("".join(chunks),extensions=["extra","toc","sane_lists"])
    nav=" ".join(f'<a href="{href}">{escape(title)}</a>' for href,title in live.values())
    (HERE/output).write_text(f"""<!doctype html>
<html lang="zh-Hans"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(label)} | 共享传输迹与 Port–Maxwell</title>
<link rel="stylesheet" href="report.css">
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head><body><header><div class="frame"><a class="project" href="../../">Inv_SLAM</a>
<nav aria-label="报告导航">{nav}</nav></div></header><main class="frame">{text}</main></body></html>
""")


if __name__=="__main__":
    for source,(href,label) in PAGES.items():
        if (HERE/source).exists():
            write(source,href,label)
