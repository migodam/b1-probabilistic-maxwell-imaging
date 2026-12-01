"""Render the research documents as static HTML for the existing Pages site."""
from html import escape
from pathlib import Path
import re

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin


ROOT = Path(__file__).resolve().parent
PAGES = {
    "REPORT_ZH.md": ("index.html", "研究报告"),
    "THEORY_ZH.md": ("theory.html", "理论推导"),
    "REPRODUCE_ZH.md": ("reproduce.html", "完整复现"),
    "HANDOFF_ZH.md": ("handoff.html", "研究交接"),
}

STYLE = """
:root{color-scheme:light;--ink:#172a36;--muted:#4b6371;--line:#d7e1e5;--paper:#f4f7f8;
--link:#075a76}
*{box-sizing:border-box}
body{background:var(--paper);margin:0;color:var(--ink);
font:16px/1.72 system-ui,-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
.shell{max-width:1120px;margin:0 auto;padding:0 28px}
header{border-top:5px solid #0a647b;border-bottom:1px solid var(--line);background:#fff}
header .shell{display:flex;justify-content:space-between;align-items:center;gap:.5rem 2rem;flex-wrap:wrap;padding-block:14px}
header strong{letter-spacing:.03em}
nav{display:flex;gap:1rem;flex-wrap:wrap;font-size:.94rem}
a{color:var(--link);text-underline-offset:.18em}
nav a[aria-current=page]{font-weight:700;text-decoration-thickness:2px}
main{padding:3.2rem 56px;background:#fff;border:1px solid var(--line);border-top:0;min-height:60vh}
article{min-width:0}
h1{font-size:clamp(1.85rem,4vw,3.25rem);line-height:1.18;letter-spacing:-.02em;max-width:900px;margin:.15em 0 .6em}
h2{font-size:1.5rem;margin:2.1rem 0 .55rem;border-top:1px solid var(--line);padding-top:1rem}
h3{margin:1.55rem 0 .4rem;font-size:1.14rem}
p{margin:.65rem 0 1rem}
img{display:block;max-width:100%;height:auto;margin:.75rem auto;border:1px solid var(--line)}
pre,.table,.math.block{overflow-x:auto}
pre{padding:1rem;background:#eaf1f3}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.92em;color:#143b4a}
p code,li code,td code{background:#edf3f5;padding:0 .15rem}
.table{margin:1rem 0}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{padding:.52rem .62rem;border-bottom:1px solid var(--line);vertical-align:top}
th{text-align:left;background:#edf3f5;white-space:nowrap}
tr:nth-child(even){background:#f7fafb}
li{margin:.2rem 0}
blockquote{margin:1rem 0;padding:.2rem .9rem;border-left:3px solid #6b9daf;color:var(--muted)}
footer{padding:1rem 0 1.8rem;font-size:.85rem;color:var(--muted)}
@media(max-width:640px){.shell{padding-inline:12px}main{padding:1.5rem 16px}
header .shell{padding-inline:15px}h2{font-size:1.24rem}th,td{padding:.37rem .48rem}}
@media print{main{padding:0;border:0}header,footer{display:none}body{background:#fff}}
"""


def formula(content, settings):
    if settings["display_mode"]:
        return r"\[" + escape(content) + r"\]"
    return r"\(" + escape(content) + r"\)"


def rewrite_local_link(renderer, tokens, index, options, env):
    token = tokens[index]
    href = token.attrGet("href") or ""
    name, separator, fragment = href.partition("#")
    if name in PAGES:
        token.attrSet("href", PAGES[name][0] + separator + fragment)
    return renderer.renderToken(tokens, index, options, env)


def normalize_math(source):
    paragraphs = re.split(r"(^[ \t]*\x60{3,}.*?$)", source, flags=re.M)
    for i in range(0, len(paragraphs), 4):
        paragraphs[i] = re.sub(r"\\\((.*?)\\\)", lambda match: "$" + match[1] + "$", paragraphs[i])
        paragraphs[i] = re.sub(r"\\\[(.*?)\\\]", lambda match: "\n$$\n" + match[1] + "\n$$\n",
                               paragraphs[i], flags=re.S)
    return "".join(paragraphs)


def render_page(md, name, label, page):
    source = (ROOT / name).read_text(encoding="utf-8")
    nav = " ".join(
        f'<a href="{target}"{" aria-current=page" if target == page else ""}>{title}</a>'
        for target, title in PAGES.values()
    )
    body = md.render(normalize_math(source)).replace("<table>", '<div class="table"><table>')
    body = body.replace("</table>", "</table></div>")
    body = re.sub(r"<h([1-6])>(.*?) \{#([a-z][a-z0-9_-]*)\}</h\1>",
                  r'<h\1 id="\3">\2</h\1>', body)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="电通量收缩积分方程与二维 TE 强散射盲成像的配对实验">
<title>{label} · D-CIE</title>
<style>{STYLE}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head>
<body>
<header><div class="shell"><strong>Maxwell 逆散射 · 电通量</strong><nav aria-label="研究文档">{nav}</nav></div></header>
<div class="shell"><main><article>
{body}
</article></main><footer>Inv_SLAM · D-CIE · 2026-12-01</footer></div>
</body></html>
"""


if __name__ == "__main__":
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    md.use(dollarmath_plugin, renderer=formula)
    md.add_render_rule("link_open", rewrite_local_link)
    for name, (destination, label) in PAGES.items():
        (ROOT / destination).write_text(render_page(md, name, label, destination), encoding="utf-8")
