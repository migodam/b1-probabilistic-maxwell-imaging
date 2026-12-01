"""Render the Chinese research report and handoff for the existing Pages site."""

from html import escape
from pathlib import Path
from posixpath import relpath
import re

import markdown
from latex2mathml.converter import convert


ROOT = Path(__file__).resolve().parent
PAGES = {
    "REPORT_ZH.md": ("index.html", "研究报告"),
    "THEORY_ZH.md": ("theory.html", "理论"),
    "FROZEN_PROTOCOL.md": ("protocol.html", "冻结协议"),
    "REPRODUCE.md": ("reproduce.html", "复现"),
    "CHAT_HANDOFF.md": ("handoff.html", "交接"),
    "FORWARD_CONTRACT_ZH.md": ("forward.html", "正演"),
    "INVERSE_CONTRACT_ZH.md": ("inverse.html", "反演"),
    "SCIENTIFIC_DECISION_ZH.md": ("decision.html", "科学裁决"),
    "NEON_ADVICE_ZH.md": ("neon.html", "Neon 复核"),
    "review/REVIEW_ZH.md": ("review/index.html", "独立复核"),
}
NAVIGATION = ("REPORT_ZH.md", "THEORY_ZH.md", "FROZEN_PROTOCOL.md", "REPRODUCE.md", "CHAT_HANDOFF.md")
MATH = re.compile(
    r"(?P<code>```[\s\S]+?```|`[^`\n]+`)|"
    r"(?P<block>\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])|"
    r"(?P<inline>(?<!\\)\$[^\n$]+\$|\\\([^\n]+?\\\))"
)
THEME = """
:root{color-scheme:light;--ink:#17242b;--accent:#15596b;--line:#d9e2e6;--tint:#f3f7f8}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:var(--ink);font:17px/1.68 system-ui,"PingFang SC","Noto Sans CJK SC",sans-serif}
a{color:var(--accent);text-underline-offset:.17em}a:focus-visible{outline:2px solid currentColor;outline-offset:3px}
header{border-bottom:1px solid var(--line);background:var(--tint)}
nav,main,footer{width:min(1100px,calc(100% - 2.5rem));margin-inline:auto}
nav{display:flex;flex-wrap:wrap;gap:.25rem 1.6rem;padding-block:.9rem;font-size:.96rem}
nav [aria-current=page]{font-weight:700;text-decoration-thickness:2px}main{padding-block:2.3rem 3rem}
h1,h2,h3{line-height:1.28;letter-spacing:-.02em;margin:1.8em 0 .65em}
h1{margin:.1em 0 .6em;font-size:clamp(2rem,4.5vw,3rem)}h2{font-size:1.62rem}h3{font-size:1.2rem}
p,li{max-width:80ch}li{margin-block:.2em}ul,ol{padding-inline-start:1.35em}
table{width:100%;border-collapse:collapse;font-size:.92rem;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:.55rem .6rem;text-align:left;vertical-align:top}
th{background:var(--tint)}tr:nth-child(even) td{background:#fafcfc}.wide{overflow-x:auto;margin-block:1.2rem}
img{max-width:100%;height:auto;display:block;background:white}figure{margin:1.5rem 0}figcaption{max-width:80ch;font-size:.91rem}
pre,blockquote{background:var(--tint);border:1px solid var(--line);padding:.85rem 1rem;overflow:auto}
blockquote{margin-inline:0;border-left:4px solid var(--accent)}code{font-family:ui-monospace,monospace;font-size:.88em;overflow-wrap:anywhere}
pre code{overflow-wrap:normal}math[display=block]{margin-block:1rem;overflow-x:auto;max-width:100%}
footer{border-top:1px solid var(--line);padding-block:1rem 2.4rem;font-size:.91rem}
@media(max-width:600px){main{padding-top:1.4rem}body{font-size:16px}th,td{padding:.4rem}}
@media print{body{font-size:10pt}header,footer{display:none}main{width:100%;padding:0}figure,table{break-inside:avoid}}
"""


def math_markup(match):
    block = match.lastgroup == "block"
    delimiter = 2 if block or match[0].startswith("\\") else 1
    source = match[0][delimiter:-delimiter].strip()
    try:
        return convert(source, display="block" if block else "inline")
    except (ValueError, KeyError, IndexError, RuntimeError):
        return f"<code>{escape(source)}</code>"


def markdown_with_math(source):
    formulas = []

    def reserve(match):
        if match["code"]:
            return match[0]
        block = match.lastgroup == "block"
        token = f"MIMOMATHPLACEHOLDER{len(formulas)}END"
        key = f"<p>{token}</p>" if block else token
        formulas.append((key, math_markup(match)))
        return f"\n\n{token}\n\n" if block else token

    protected = MATH.sub(reserve, source)
    markup = markdown.markdown(protected, extensions=["tables", "fenced_code", "toc"])
    for placeholder, formula in formulas:
        markup = markup.replace(placeholder, formula)
    return markup


def target_markup(match, page_dir):
    path, separator, fragment = match[1].partition("#")
    if path in PAGES:
        path = relpath(PAGES[path][0], page_dir)
    return f'href="{path}{separator}{fragment}"'


def render():
    for source, (filename, title) in PAGES.items():
        page_dir = Path(filename).parent.as_posix()
        links = []
        for entry in NAVIGATION:
            target, name = PAGES[entry]
            current = ' aria-current="page"' if filename == target else ""
            links.append(f'<a href="{relpath(target, page_dir)}"{current}>{name}</a>')
        navigation = "\n".join(links)
        handbook = relpath("../experiment_handbook", page_dir) + "/"
        content = markdown_with_math((ROOT / source).read_text(encoding="utf-8"))
        content = re.sub(r'href="([^"]+)"', lambda m: target_markup(m, page_dir), content)
        content = content.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")
        doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · 无逆对角消元与欠采样 CIE</title><style>{THEME}</style></head>
<body><header><nav aria-label="研究章节">{navigation}</nav></header>
<main>{content}</main><footer><a href="{handbook}">Maxwell 逆散射实验手册</a></footer></body></html>
"""
        (ROOT / filename).write_text("\n".join(line.rstrip() for line in doc.splitlines()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    render()
