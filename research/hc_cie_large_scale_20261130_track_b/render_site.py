"""Render track report, evidence links and handoff for the established Pages site."""
from __future__ import annotations

from pathlib import Path
import html
import re

import markdown


HERE = Path(__file__).resolve().parent
PAGES = {
    "REPORT_B_ZH.md": ("index.html", "中文报告"),
    "PROTOCOL_ZH.md": ("protocol.html", "冻结合同"),
    "INPUT_PROTOCOL_ZH.md": ("inputs.html", "输入与盲法"),
    "REGISTRY_ZH.md": ("registry.html", "实验登记"),
    "ASTRA_DESIGN_B_ZH.md": ("numerics.html", "算子与聚焦"),
    "PHASE_WRAP_DIAGNOSTIC_ZH.md": ("phase.html", "相位诊断"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "TASK_RESUME.md": ("handoff.html", "交接"),
}
MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$([^\n$]+?)\$(?!\$)", re.S)
CODE = re.compile(r"(^[~\x60]{3}.*?^[~\x60]{3}[ \t]*$)", re.M | re.S)
STYLE = """
:root{font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;
color:#172431;background:#f6f8f9;line-height:1.75}
*{box-sizing:border-box}body{margin:0}main,header,footer{width:min(100% - 36px,1120px);margin:auto}
header{padding:19px 0;border-bottom:1px solid #d8e0e6}
nav{display:flex;flex-wrap:wrap;gap:8px 20px;margin-top:7px}
a{color:#215d86;text-underline-offset:.19em}a[aria-current]{color:#172431;font-weight:680}
main{padding:28px 0 44px}main p,main li{max-width:98ch}
h1,h2,h3{line-height:1.3;margin:1.15em 0 .55em}h1{font-size:clamp(26px,4vw,43px);margin:.2em 0 .6em}
h2{border-top:1px solid #d8e0e6;padding-top:19px;margin-top:36px}
.scroller{overflow-x:auto;margin:16px 0}
table{width:100%;border-collapse:collapse;background:#fff;font-size:14px}
th,td{padding:7px 10px;border:1px solid #d8e0e6;white-space:nowrap;text-align:left;
font-variant-numeric:tabular-nums}th{background:#e9f1f8;font-weight:650}
img{max-width:100%;height:auto;border:1px solid #d8e0e6;background:#fff}
code{font-family:ui-monospace,monospace;font-size:.9em}
pre{overflow:auto;padding:13px;background:#e9f1f8}
mjx-container[display="true"]{max-width:100%;overflow-x:auto;overflow-y:hidden}
footer{border-top:1px solid #d8e0e6;padding:14px 0 25px;font-size:13px}
"""


def render(source):
    equations = []

    def token(match):
        group = next(index for index, value in enumerate(match.groups()) if value is not None)
        string = html.escape(match.group(group + 1))
        brackets = (r"\[", r"\]") if group < 2 else (r"\(", r"\)")
        mark = f"TRACKBMATHEQ{len(equations)}END"
        equations.append((mark, brackets[0] + string + brackets[1]))
        return mark

    fragments = CODE.split(source)
    for index in range(0, len(fragments), 2):
        fragments[index] = MATH.sub(token, fragments[index])
    body = markdown.markdown("".join(fragments), extensions=["fenced_code", "tables", "sane_lists"])
    for mark, math in equations:
        body = body.replace(mark, math)
    for filename, (page, _) in PAGES.items():
        body = body.replace(f'href="{filename}"', f'href="{page}"')
    return body.replace("<table>", '<div class="scroller"><table>').replace("</table>", "</table></div>")


def main():
    for source, (target, _) in PAGES.items():
        md = (HERE / source).read_text(encoding="utf8")
        title = html.escape(md.splitlines()[0].removeprefix("# "))
        links = []
        for page, label in PAGES.values():
            selected = ' aria-current="page"' if page == target else ""
            links.append(f'<a href="{page}"{selected}>{label}</a>')
        markup = f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{STYLE}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body>
<header><a href="https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/">Maxwell 逆散射实验手册</a>
<nav aria-label="报告与证据">{" ".join(links)}</nav></header>
<main>{render(md)}</main>
<footer><a href="{source}">Markdown 原文</a> · 单频大电尺寸 Track B · 2026-11-30</footer>
</body></html>
"""
        (HERE / target).write_text(markup, encoding="utf8")


if __name__ == "__main__":
    main()
