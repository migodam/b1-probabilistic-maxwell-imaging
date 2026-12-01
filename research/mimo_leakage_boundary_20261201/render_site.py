"""Build the static research pages from their Markdown sources."""

from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

HERE = Path(__file__).resolve().parent

STYLE = """
:root {color-scheme: light; --ink: #20334a; --muted: #4c6075; --line: #cfdbe5;
--paper: #fff; --field: #f0f5f8; --accent: #006d6e;}
* {box-sizing:border-box}
body {margin:0; color:var(--ink); background:var(--paper);
font-family:"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
line-height:1.75; font-size:16px; }
a {color:var(--accent); text-decoration-thickness:1px; text-underline-offset:.2em; }
a:hover,a:focus-visible {text-decoration-thickness:2px;}
header {background:var(--field); border-bottom:1px solid var(--line);}
header div {max-width:68rem; padding:1.1rem 1.6rem; margin:auto; display:flex;
align-items:baseline; justify-content:space-between; gap:.7rem 1.5rem; flex-wrap:wrap;}
header span {font-weight:650; letter-spacing:.025em;}
nav {display:flex; gap:1.1rem; flex-wrap:wrap; font-size:.93rem;}
nav a[aria-current="page"] {font-weight:700;}
main {max-width:68rem; padding:2rem 1.6rem 3rem; margin:auto; overflow-wrap:anywhere;}
h1 {line-height:1.25; font-size:clamp(1.95rem,5vw,3rem); margin:.2em 0 .62em; letter-spacing:-.025em;}
h1+p {font-size:1.10em;}
h2 {margin:2.45rem 0 .65rem; padding-top:.9rem; border-top:1px solid var(--line);
line-height:1.35;font-size:1.52rem;}
h3 {margin:1.75rem 0 .6rem; font-size:1.16rem;}
p,ul,ol {margin:.6rem 0 1.06rem;}
li {margin-bottom:.45rem;}
strong {font-weight:720}
img {display:block; margin:1.25rem auto 1.55rem; max-width:100%; height:auto;
border:1px solid var(--line); border-radius:.25rem;}
.table-scroll {max-width:100%; overflow-x:auto;}
table {border-collapse:collapse; width:100%; margin:.45rem 0 1.25rem; font-size:.92rem;
font-variant-numeric:tabular-nums; }
th,td {border-bottom:1px solid var(--line); padding:.56rem .72rem; vertical-align:top; text-align:left;}
th {background:var(--field); font-weight:700;}
pre,.math.block {overflow-x:auto;}
pre {padding:1rem 1.16rem; background:var(--field); border:1px solid var(--line);
border-radius:.25rem; font-size:.88rem;}
code {font-family:ui-monospace,SFMono-Regular,Consolas,monospace; overflow-wrap:normal;}
p code,li code {color:#325368;background:var(--field);padding:.1em .25em;}
footer {border-top:1px solid var(--line); color:var(--muted);font-size:.90rem; padding:1rem 1.6rem;}
footer div {max-width:65rem;margin:auto;}
@media(max-width:40rem) {
main {padding:1.3rem 1.05rem 2rem;}
header div {padding:.8rem 1.05rem;}
table {min-width:29rem}
}
@media print {
header,footer {display:none}main{padding:0;max-width:none}img{break-inside:avoid;}
}
"""

PAGES = (
    ("REPORT_ZH.md", "index.html", "加载阵列的局域去耦边界与盲预警", "研究报告"),
    ("HANDOFF_ZH.md", "handoff.html", "局域去耦边界研究交接", "研究交接"),
    ("REPRODUCE.md", "reproduce.html", "加载阵列研究的复现入口", "复现入口"),
    ("theory/THEORY_ZH.md", "theory/index.html", "阻抗变换、误差界与被动反例", "详细推导"),
)


def main():
    md = MarkdownIt("commonmark", {"html": True}).enable("table").use(
        dollarmath_plugin, renderer=lambda s, opts: r"\[" + escape(s) + r"\]"
        if opts.get("display_mode") else r"\(" + escape(s) + r"\)"
    )
    for source, target, title, label in PAGES:
        prefix = "../" if "/" in target else ""
        nav = "".join(f'<a href="{prefix}{page}"' +
                      (' aria-current="page"' if target == page else '') +
                      f'>{name}</a>' for _, page, _, name in PAGES)
        content = md.render((HERE/source).read_text())
        content = content.replace("<table>", '<div class="table-scroll"><table>').replace("</table>", "</table></div>")
        document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="八端口 50 Ω 加载阵列、Virtual VNA、漏测振子与有限厚度介质的数值研究">
<title>{escape(title)}</title>
<style>{STYLE}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head>
<body>
<header><div><span>Maxwell 逆散射研究</span><nav aria-label="研究资料">{nav}</nav></div></header>
<main id="content">{content}</main>
<footer><div>MIMO 局域边界研究 · 2026-12-01</div></footer>
</body>
</html>
"""
        (HERE/target).write_text(document)


if __name__ == "__main__":
    main()
