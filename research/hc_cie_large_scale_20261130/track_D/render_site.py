"""Render the Track D reports and their navigation for the existing research site."""
from __future__ import annotations

import argparse
import html
import os
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import markdown

HERE = Path(__file__).resolve().parent
PAGES = {
    "START_HERE.md": ("index.html", "总览"),
    "sub1_unified_operator/REPORT_D1_ZH.md": ("sub1_unified_operator/index.html", "D1 连续算子"),
    "sub2_interleaved_hardware/REPORT_D2_ZH.md": ("sub2_interleaved_hardware/index.html", "D2 布阵"),
    "sub2_interleaved_hardware/THEORY_ZH.md": ("sub2_interleaved_hardware/theory.html", "布阵公式"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "ASTRA_DESIGN_ZH.md": ("design.html", "开分前复核"),
    "ASTRA_FINAL_ZH.md": ("audit.html", "结果复核"),
    "TASK_RESUME.md": ("handoff.html", "交接"),
}
DETAIL_PAGES = {
    "sub2_interleaved_hardware/synthetic/RESULTS_ZH.md": ("sub2_interleaved_hardware/synthetic/index.html", "二维合成"),
    "sub2_interleaved_hardware/fresnel/REPORT_FRESNEL_ZH.md": ("sub2_interleaved_hardware/fresnel/index.html", "Fresnel"),
    "sub2_interleaved_hardware/fresnel/long30/REPORT_LONG30_ZH.md": ("sub2_interleaved_hardware/fresnel/long30/index.html", "Fresnel 30 秒"),
    "sub2_interleaved_hardware/vector/REPORT_D2_VECTOR_ZH.md": ("sub2_interleaved_hardware/vector/index.html", "三维 DDA"),
}
MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$([^\n$]+?)\$(?!\$)", re.S)
CODE = re.compile(r"(^[~\x60]{3}.*?^[~\x60]{3}[ \t]*$)", re.M | re.S)
STYLES = """
:root{font-family:system-ui,"PingFang SC",sans-serif;color:#172427;background:#f6f7f5;line-height:1.72}
*{box-sizing:border-box}body{margin:0}header,main,footer{width:min(100% - 36px,1120px);margin:auto}
header{padding:18px 0;border-bottom:1px solid #cad5d1;font-size:14px}nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin-top:5px}
a{color:#006d71;text-underline-offset:.2em}a[aria-current]{color:#172427;font-weight:680}
main{padding:22px 0 40px}p,li{max-width:82ch}h1,h2,h3{line-height:1.27}h1{font-size:clamp(27px,4vw,42px);margin:.25em 0 .65em}
h2{border-top:1px solid #cad5d1;padding-top:19px;margin-top:34px}h3{margin-top:1.5em}
pre{white-space:pre;overflow:auto;padding:13px;background:#e9efed}code{font-size:.89em}
.scroll{overflow-x:auto;margin:15px 0}table{border-collapse:collapse;width:100%;font-size:14px;background:#fff}
td,th{padding:7px 10px;border:1px solid #d2ddda;vertical-align:top;font-variant-numeric:tabular-nums;text-align:left}th{background:#e7efeb}
img{max-width:100%;height:auto;background:white;border:1px solid #d2ddda;display:block;margin-block:.5em}
footer{border-top:1px solid #cad5d1;padding:13px 0 27px;font-size:13px}
"""


def render(source, page, target, root):
    saved = []

    def math(match):
        value = html.escape(next(group for group in match.groups() if group is not None))
        marker = f"TRACKDMATH{len(saved)}END"
        saved.append((marker, (r"\["+value+r"\]") if match.group(1) or match.group(2) else (r"\("+value+r"\)")))
        return marker

    parts = CODE.split(source)
    for i in range(0, len(parts), 2):
        parts[i] = MATH.sub(math, parts[i])
    out = markdown.markdown("".join(parts), extensions=["fenced_code", "tables", "sane_lists", "toc"])
    for marker, value in saved:
        out = out.replace(marker, value)

    def reference(match):
        link = urlsplit(html.unescape(match.group(1)))
        if link.scheme or link.netloc or not link.path or link.path.startswith("/"):
            return match.group(0)
        absolute = (root / Path(page).parent / unquote(link.path)).resolve()
        if absolute.is_relative_to(root):
            relative = absolute.relative_to(root).as_posix()
            all_pages = PAGES | DETAIL_PAGES
            if relative in all_pages:
                uri = os.path.relpath(root / all_pages[relative][0], root / Path(target).parent)
                return f'href="{html.escape(uri + (chr(35)+link.fragment if link.fragment else ""))}"'
        return match.group(0)

    out = re.sub(r'href="([^"]+)"', reference, out)
    return out.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    root = args.root.resolve()
    show = {src:target for src, target in (PAGES | DETAIL_PAGES).items() if (root/src).is_file()}
    for src, (target, _title) in show.items():
        path = root / target
        source = (root/src).read_text()
        rel = lambda reference: os.path.relpath(root/reference, path.parent)
        nav = " ".join(f'<a href="{rel(dest)}"' + (' aria-current="page"' if dest == target else '') + f'>{label}</a>'
                       for key,(dest,label) in show.items() if key in PAGES)
        title = html.escape(source.splitlines()[0].removeprefix("# "))
        path.write_text(f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{STYLES}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script></head>
<body><header><a href="https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/">Maxwell 逆散射实验手册</a>
<nav aria-label="Track D 报告">{nav}</nav></header>
<main>{render(source, src, target, root)}</main>
<footer><a href="{rel(src)}">Markdown 原文</a> · 2026-11-30</footer></body></html>
''')


if __name__ == "__main__":
    main()
