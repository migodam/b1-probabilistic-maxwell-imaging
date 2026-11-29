"""Render the report and handoff for the existing B1 GitHub Pages site."""
from html import escape
from pathlib import Path
import re

import markdown


ROOT = Path(__file__).resolve().parent
MATH = re.compile(r"\$\$[\s\S]*?\$\$|\$(?!\s)[^$\n]+\$")
FILES = {"REPORT_ZH.md": "index.html", "CHAT_HANDOFF.md": "handoff.html"}


def render(path):
    slots = []

    def save_math(match):
        slots.append(match.group())
        return f"TRACKTHREEMATH{len(slots) - 1:04d}END"

    raw = MATH.sub(save_math, path.read_text(encoding="utf-8"))
    body = markdown.markdown(raw, extensions=("tables", "fenced_code", "toc"))
    for i, expression in enumerate(slots):
        body = body.replace(f"TRACKTHREEMATH{i:04d}END", escape(expression, quote=False))
    for md, html in FILES.items():
        body = body.replace(f'href="{md}"', f'href="{html}"')
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    title = escape(path.read_text(encoding="utf-8").splitlines()[0].lstrip("# "))
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · B1 Maxwell 逆散射</title>
<style>
:root {{ color-scheme: light; color: #1d2938; background: #f7f9fc; }}
body {{ margin: 0; font: 16px/1.7 system-ui, sans-serif; }}
main, nav {{ box-sizing: border-box; width: min(100% - 2rem, 70rem); margin: auto; }}
nav {{ padding: .9rem 0; display: flex; gap: 1.2rem; flex-wrap: wrap; }}
header {{ border-bottom: 1px solid #dce4ed; background: #fff; }}
main {{ padding: 1rem 0 3rem; }}
h1, h2, h3 {{ line-height: 1.3; color: #12223a; }}
h1 {{ font-size: clamp(1.75rem, 4vw, 2.65rem); }}
h2 {{ font-size: 1.55rem; margin-top: 2.3rem; }}
a {{ color: #155c97; text-underline-offset: .18em; }}
p, li {{ overflow-wrap: anywhere; }}
img {{ max-width: 100%; height: auto; display: block; }}
table {{ border-collapse: collapse; min-width: 100%; font-size: .94rem; background: white; }}
th, td {{ text-align: left; padding: .44rem .66rem; border-bottom: 1px solid #dce4ed; }}
th {{ background: #ecf1f8; }}
.table, pre {{ overflow-x: auto; }}
pre {{ padding: 1rem; background: #edf2f8; }}
</style>
<script>window.MathJax = {{tex: {{inlineMath: [['$', '$']]}}}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head><body><header><nav aria-label="研究页面">
<a href="../../experiment_handbook/">实验手册</a>
<a href="index.html">Track 3 报告</a>
<a href="handoff.html">交接</a>
<a href="REPRODUCE.md">复现</a>
</nav></header><main>{body}</main></body></html>
"""
    (ROOT / FILES[path.name]).write_text(document, encoding="utf-8")


if __name__ == "__main__":
    for name in FILES:
        render(ROOT / name)
