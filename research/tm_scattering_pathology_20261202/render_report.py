"""Render the research documents into the existing GitHub Pages directory."""

from html import escape
from pathlib import Path
import re

from latex2mathml.converter import convert
import markdown


ROOT = Path(__file__).resolve().parent
PAGES = {
    "REPORT_ZH.md": ("index.html", "研究报告"),
    "FROZEN_DESIGN.md": ("protocol.html", "实验合同"),
    "METHOD_CONTRACT_ZH.md": ("methods.html", "方法合同"),
    "REPRODUCE.md": ("reproduce.html", "复现"),
    "CHAT_HANDOFF.md": ("handoff.html", "研究交接"),
}
GRAVE = chr(96)
MATH = re.compile(
    rf"(?P<code>{GRAVE * 3}[\s\S]+?{GRAVE * 3}|{GRAVE}[^{GRAVE}\n]+{GRAVE})|"
    r"(?P<block>\$\$[\s\S]+?\$\$)|(?P<inline>(?<!\\)\$[^\n$]+\$)"
)
STYLE = """
:root{color-scheme:light;--ink:#172940;--line:#d6e0eb;--accent:#145a82;--paper:#f1f6fb}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:17px/1.7 system-ui,"PingFang SC","Noto Sans CJK SC",sans-serif}
header{background:var(--paper);border-bottom:1px solid var(--line)}
nav,main,footer{width:min(1100px,calc(100% - 2.5rem));margin-inline:auto}main{padding:2.5rem 0}
nav{display:flex;gap:.35rem 1.5rem;flex-wrap:wrap;padding:.9rem 0}
a{color:var(--accent);text-underline-offset:.18em}nav [aria-current]{font-weight:750;text-decoration-thickness:2px}
h1,h2,h3{line-height:1.28;letter-spacing:-.02em}h1{font-size:clamp(2rem,5vw,3.2rem);margin:0 0 .75em}h2{margin:1.9em 0 .65em}
p,li{max-width:82ch}li{margin:.25em 0}img{display:block;width:100%;height:auto;background:#fcfdff}
.wide{overflow-x:auto;margin:1rem 0}figure{margin:1.5rem 0}figcaption{font-size:.93rem;margin:.6rem 0 0;max-width:85ch}
table{width:100%;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}
td,th{text-align:left;border-bottom:1px solid var(--line);padding:.55rem .65rem;vertical-align:top}th{background:var(--paper)}
tr:nth-child(even) td{background:#f8fafc}pre{padding:1rem;background:var(--paper);overflow:auto}
code{font-size:.88em;font-family:ui-monospace,monospace}math[display=block]{margin-block:1rem;overflow:auto}
footer{padding:1rem 0 2.5rem;border-top:1px solid var(--line)}
@media(max-width:640px){body{font-size:16px}main{padding:1.5rem 0}td,th{padding:.45rem}}
"""


def markdown_html(source):
    formulas = []

    def replace(match):
        if match["code"]:
            return match[0]
        display = bool(match["block"])
        token = f"TMPATHMATH{len(formulas):03d}END"
        span = 2 if display else 1
        tex = match[0][span:-span]
        formulas.append((f"<p>{token}</p>" if display else token, convert(tex, display="block" if display else "inline")))
        return f"\n\n{token}\n\n" if display else token

    html = markdown.markdown(MATH.sub(replace, source), extensions=["fenced_code", "tables", "toc"])
    for token, formula in formulas:
        html = html.replace(token, formula)
    for source_name, (output, _) in PAGES.items():
        html = html.replace(f'href="{source_name}', f'href="{output}')
    return html.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")


def render():
    for source, (filename, label) in PAGES.items():
        links = []
        for file, name in PAGES.values():
            selected = ' aria-current="page"' if file == filename else ""
            links.append(f'<a href="{file}"{selected}>{escape(name)}</a>')
        nav = " ".join(links)
        title = f"{label} · 六件二维 TM 逆散射病理"
        content = markdown_html((ROOT / source).read_text(encoding="utf-8"))
        html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{STYLE}</style>
<body><header><nav aria-label="研究章节">{nav}</nav></header>
<main>{content}</main>
<footer><a href="../experiment_handbook/">Maxwell 逆散射实验手册</a></footer></body></html>
"""
        (ROOT / filename).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    render()
