"""Render the Chinese report and companion pages for the existing B1 site."""

import argparse
from html import escape
from pathlib import Path
import re

import markdown


PAGES = (
    ("REPORT_ZH.md", "index.html", "研究报告"),
    ("DESIGN_ZH.md", "design.html", "冻结合同"),
    ("REPRODUCE.md", "reproduce.html", "复现与数据"),
    ("HANDOFF_ZH.md", "handoff.html", "研究交接"),
)
TITLE = "多频微波逆散射中的损耗与 Debye 色散"


def render(folder):
    urls = {src: target for src, target, _ in PAGES}
    for source, target, label in PAGES:
        md = (folder/source).read_text(encoding="utf8")
        content = markdown.markdown(md, extensions=["tables", "fenced_code", "toc"])
        content = re.sub(r'href="([A-Z_]+\.md)(#[^"]*)?"',
                         lambda x: f'href="{urls.get(x[1],x[1])}{x[2] or ""}"', content)
        content = content.replace("<table>", '<div class="table-scroll"><table>').replace(
            "</table>", "</table></div>")
        current = ' aria-current="page"'
        nav = "".join(f'<a href="{url}"{current if url==target else ""}>{name}</a>'
                      for _,url,name in PAGES)
        page = f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>{escape(label)} · {escape(TITLE)}</title>
<link rel="stylesheet" href="site.css">
</head><body>
<header><div class="shell top"><a class="brand" href="../experiment_handbook/">Maxwell 逆散射研究</a>
<nav aria-label="研究导航">{nav}</nav></div></header>
<main class="shell"><article>{content}</article></main>
<footer><div class="shell">{escape(TITLE)} · Inv_SLAM · 2026-12-02</div></footer>
</body></html>
"""
        (folder/target).write_text(page,encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent)
    render(p.parse_args().folder)
