"""Render the research report and its audit pages."""

from html import escape
from pathlib import Path
import re

import markdown


HERE = Path(__file__).resolve().parent
REPOSITORY = "https://github.com/migodam/b1-probabilistic-maxwell-imaging"
PAGES = {
    "REPORT_ZH.md": ("index.html", "主报告"),
    "te_report_ZH.md": ("te.html", "锐边 TE"),
    "oed_REPORT_ZH.md": ("oed.html", "三维采集"),
    "PROTOCOL_ZH.md": ("protocol.html", "盲测协议"),
    "HANDOFF_ZH.md": ("handoff.html", "复现"),
}


def render(source, destination, label):
    body = (HERE / source).read_text(encoding="utf-8")
    for md_file, (html, _) in PAGES.items():
        body = re.sub(r"\]\(" + re.escape(md_file) + r"(?=\)|#)", f"]({html}", body)
    body = re.sub(r"\]\(([a-z0-9_]+\.(?:py|sh))\)",
                  rf"]({REPOSITORY}/blob/main/research/{HERE.name}/\1)", body)
    parts = re.split(r"(\\\(.+?\\\)|\\\[.+?\\\]|\$\$.+?\$\$)", body, flags=re.S)
    for index in range(1, len(parts), 2):
        parts[index] = escape(parts[index], quote=False).replace("\\", "&#92;").replace("_", "&#95;")
    body = markdown.markdown("".join(parts), extensions=["extra", "toc", "sane_lists"])
    nav = " ".join(f'<a href="{href}">{escape(title)}</a>' for href, title in PAGES.values())
    text = f"""<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(label)} | 界面状态与采集设计</title>
<link rel="stylesheet" href="report.css">
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head>
<body>
<header><div class="frame"><a class="project" href="../../">Inv_SLAM</a>
<nav aria-label="研究目录">{nav}</nav></div></header>
<main class="frame">{body}</main>
</body>
</html>
"""
    (HERE / destination).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    for source, (destination, label) in PAGES.items():
        render(source, destination, label)
