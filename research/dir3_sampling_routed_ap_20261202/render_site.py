"""Build linkable study pages in the existing B1 Maxwell research site."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re

import markdown


HERE = Path(__file__).resolve().parent
REPO = "https://github.com/migodam/b1-probabilistic-maxwell-imaging"
STUDY = "dir3_sampling_routed_ap_20261202"
TAG = "dir3-sampling-routed-ap-20261202"
PAGES = {
    "REPORT_DIR3_ZH.md": ("index.html", "研究报告"),
    "THEORY_SAMPLING_ROUTED_AP_ZH.md": ("theory.html", "理论与反例"),
    "METHODS_DIR3_ZH.md": ("methods.html", "方法"),
    "TABLES_ZH.md": ("tables.html", "完整统计"),
    "FRESNEL_GALLERY_ZH.md": ("fresnel.html", "暗室盲图"),
    "DATA_CONTRACT_ZH.md": ("data.html", "数据合同"),
    "INDEPENDENT_VERIFICATION_ZH.md": ("verification.html", "独立核验"),
    "ASTRA_VERDICT_ZH.md": ("review.html", "Astra 裁决"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "HANDOFF_ZH.md": ("handoff.html", "交接"),
}


def rendered(source):
    text = source.read_text(encoding="utf-8")
    formulas = []
    def stash(match):
        formulas.append(escape(match.group(0)))
        return f"DIRTHREEMATH{len(formulas)-1}CLOSE"
    match = re.compile(r"\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|(?<!\$)\$[^$\n]+?\$(?!\$)", re.DOTALL)
    text = match.sub(stash, text)
    html = markdown.markdown(text, extensions=["extra", "toc", "sane_lists"])
    for index, value in enumerate(formulas):
        html = html.replace(f"DIRTHREEMATH{index}CLOSE", value)
    html = html.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    html = re.sub(r"<img (?![^>]*\bloading=)", '<img loading="lazy" decoding="async" ', html)
    def remap(match):
        target = match.group(1)
        name, sep, section = target.partition("#")
        if name in PAGES:
            target = PAGES[name][0] + sep + section
        return f'href="{target}"'
    return re.sub(r'href="([^\"]+)"', remap, html)


def page(file, label, body, name):
    links = []
    for destination, title in PAGES.values():
        active = ' aria-current="page"' if destination == file else ''
        links.append(f'<a href="{destination}"{active}>{escape(title)}</a>')
    nav = "".join(links)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="二维单频 Maxwell 有限孔径、采样幅度校准、Routed AP 与 Fresnel 双留出的全波复核。">
<title>{escape(label)} · 采样与 Routed AP</title>
<link rel="stylesheet" href="study.css">
<script>window.MathJax={{tex:{{inlineMath:[['$','$'],['\\\\(','\\\\)']]}},options:{{skipHtmlTags:['script','noscript','style','textarea','pre','code']}}}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body>
<header><div><a href="../" class="project">B1 Maxwell 研究</a><nav aria-label="研究章节">{nav}</nav></div></header>
<main>{body}</main>
<footer><div><a href="{REPO}/blob/main/research/{STUDY}/{name}">本页源码</a>
<a href="{REPO}/releases/tag/{TAG}">实验发布包</a><a href="../experiment_handbook/">实验手册</a></div></footer>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    args = parser.parse_args()
    for md, (html, label) in PAGES.items():
        (args.directory / html).write_text(page(html, label, rendered(args.directory / md), md), encoding="utf-8")


if __name__ == "__main__":
    main()
