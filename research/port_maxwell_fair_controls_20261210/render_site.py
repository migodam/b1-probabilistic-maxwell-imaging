"""Render the Chinese reports as pages on the existing project site."""

from html import escape
from pathlib import Path

import markdown


HERE = Path(__file__).resolve().parent
REPO = "https://github.com/migodam/b1-probabilistic-maxwell-imaging"
RELEASE = REPO + "/releases/tag/port-maxwell-fair-controls-20261210"
PAGES = {
    "REPORT_ZH.md": ("index.html", "审计报告"),
    "HANDOFF_ZH.md": ("handoff.html", "交接与复现"),
    "FREEZE_ZH.md": ("freeze.html", "冻结合同"),
    "INDEPENDENT_REVIEW_ZH.md": ("review.html", "独立复核"),
    "timing_METHODS_ZH.md": ("timing.html", "计时实现"),
    "r3_METHODS_ZH.md": ("equal-time.html", "等时实现"),
}
STYLE = """
:root{color-scheme:light;--ink:#153547;--dim:#536975;--line:#d6e1e6;--paper:#fff;--wash:#f2f6f7;--link:#12678b}
*{box-sizing:border-box}
body{margin:0;background:var(--wash);color:var(--ink);font:16px/1.72 system-ui,-apple-system,"PingFang SC",sans-serif}
nav,main,footer{width:min(1160px,100%);margin:auto;padding:19px clamp(16px,4vw,52px)}
nav{display:flex;flex-wrap:wrap;gap:8px 22px;align-items:center}
nav [aria-current]{font-weight:700}
main{background:var(--paper);padding-block:32px 44px}
h1,h2,h3{line-height:1.34}
h1{margin-top:0;font-size:clamp(1.8rem,4vw,2.7rem)}
h2{border-top:1px solid var(--line);padding-top:17px;margin-top:34px}
a{color:var(--link);text-underline-offset:3px}
a:focus-visible{outline:3px solid #aa5827;outline-offset:2px}
img{display:block;height:auto;max-width:100%;margin:18px auto 8px}
pre,.wide,.arithmatex{overflow:auto}
pre{background:var(--wash);padding:15px}
table{width:100%;min-width:560px;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.9em}
th,td{padding:.44rem .52rem;border:1px solid var(--line);text-align:left;vertical-align:top}
th{background:var(--wash)}
footer{color:var(--dim);font-size:.88em}
"""


def render(markdown_name, page_name, title):
    raw = (HERE / markdown_name).read_text(encoding="utf-8")
    body = markdown.markdown(
        raw, extensions=["tables", "fenced_code", "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    )
    nav = []
    for source, (dest, label) in PAGES.items():
        body = body.replace(f'href="{source}"', f'href="{dest}"')
        active = ' aria-current="page"' if dest == page_name else ""
        nav.append(f'<a href="{dest}"{active}>{escape(label)}</a>')
    body = body.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")
    nav.append(f'<a href="{RELEASE}">原始数组与脚本</a>')
    page = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · Port–Maxwell 公平对照</title><link rel="icon" href="data:,"><style>{STYLE}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script></head>
<body><nav aria-label="研究报告">{''.join(nav)}</nav><main>{body}</main>
<footer><a href="{REPO}/blob/main/research/{HERE.name}/{markdown_name}">查看 Markdown 源文件</a></footer>
</body>
</html>
"""
    (HERE / page_name).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    for name, (filename, label) in PAGES.items():
        render(name, filename, label)
