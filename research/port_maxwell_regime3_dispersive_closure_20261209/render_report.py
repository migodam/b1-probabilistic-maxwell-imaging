"""Render the report and method notes for the existing research site."""

from html import escape
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/migodam/b1-probabilistic-maxwell-imaging"
RELEASE = REPO + "/releases/tag/port-maxwell-regime3-dispersive-closure-20261209"
PAGES = {
    "REPORT_ZH.md": ("index.html", "主报告"),
    "THEORY_ZH.md": ("theory.html", "Patch B"),
    "BRANCH_ZH.md": ("branch.html", "宽带消歧"),
    "TAIL_ZH.md": ("tail.html", "尾部诊断"),
    "IMAGING_ZH.md": ("imaging.html", "成像闭环"),
    "FREEZE_ZH.md": ("freeze.html", "实验合同"),
    "INDEPENDENT_REVIEW_ZH.md": ("review.html", "独立复核"),
    "HANDOFF_ZH.md": ("handoff.html", "复现与交接"),
}
STYLES = """
:root{color-scheme:light;--ink:#182d3b;--dim:#4d6371;--line:#d5e1e6;--wash:#eef4f6;--link:#075c73}
*{box-sizing:border-box}
body{margin:0;background:var(--wash);color:var(--ink);font:16px/1.75 system-ui,-apple-system,"PingFang SC",sans-serif}
main,nav,footer{width:min(1120px,100%);margin:auto;padding:18px clamp(16px,4vw,48px)}
main{background:#fff;padding-bottom:42px}
nav{display:flex;flex-wrap:wrap;gap:5px 18px}
nav [aria-current]{font-weight:700}
h1,h2,h3{line-height:1.34}
h1{font-size:clamp(1.8rem,4vw,2.75rem)}
h2{border-top:1px solid var(--line);padding-top:16px;margin-top:31px}
a{color:var(--link);text-underline-offset:3px}
a:focus-visible{outline:3px solid #de891d;outline-offset:2px}
img{display:block;height:auto;max-width:100%;margin:16px auto 9px}
pre,.wide,.arithmatex{overflow:auto}
pre{background:var(--wash);padding:14px}
table{width:100%;min-width:525px;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.92em}
th,td{padding:.43rem .52rem;border:1px solid var(--line);text-align:left;vertical-align:top}
th{background:var(--wash)}
footer{color:var(--dim);font-size:.88em}
"""


def render(name, filename, title):
    source = HERE / name
    text = source.read_text(encoding="utf-8")
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "toc", "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    )
    for original, (destination, _) in PAGES.items():
        body = body.replace(f'href="{original}"', f'href="{destination}"')
        body = body.replace(f'href="{original}#', f'href="{destination}#')
    body = body.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")
    nav = []
    for dest, label in PAGES.values():
        current = ' aria-current="page"' if filename == dest else ""
        nav.append(f'<a href="{dest}"{current}>{escape(label)}</a>')
    nav.append(f'<a href="{RELEASE}">原始数组与代码</a>')
    page = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Regime III 宽带与 3D 容差</title><link rel="icon" href="data:,"><style>{STYLES}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script></head>
<body><nav aria-label="研究报告">{''.join(nav)}</nav><main>{body}</main>
<footer><a href="{REPO}/blob/main/research/{HERE.name}/{name}">查看 Markdown 源文件</a></footer>
</body></html>
"""
    (HERE / filename).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    for entry, (file, label) in PAGES.items():
        render(entry, file, label)
