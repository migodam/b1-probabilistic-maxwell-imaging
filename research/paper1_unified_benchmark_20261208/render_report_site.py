"""Render the report and its linked tables in the existing research site."""

import argparse
from html import escape
from pathlib import Path
import posixpath
import re
from urllib.parse import urlsplit, urlunsplit

import markdown
from latex2mathml.converter import convert


HERE = Path(__file__).resolve().parent
BASE = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/"
PAGES = {
    "REPORT_ZH.md": ("index.html", "主报告"),
    "tables/UNIFIED_MAIN_TABLE.md": ("results.html", "统一总表"),
    "FAILURE_MECHANISMS_ZH.md": ("mechanisms.html", "失效机制"),
    "tables/FAILURE_MODE_TAXONOMY.md": ("conditions.html", "工况对照"),
    "tables/RF_MECHANISMS.md": ("rf-mechanisms.html", "射频误差"),
    "tables/JOINT_RF_DIAGNOSTICS.md": ("joint-updates.html", "联合射频更新"),
    "engineering_results.md": ("engineering.html", "工程比较"),
    "REPRODUCE_ZH.md": ("handoff.html", "复算"),
    "FIGURE_CAPTIONS.md": ("figures.html", "图注"),
}
FIRST_PAGE = {"FIRST_RESULTS_ZH.md": ("first-results.html", "首批结果")}
CSS = """
:root{--ink:#182d42;--sub:#425a70;--accent:#0b5cad;--line:#dbe5ee;--soft:#f2f7fc}
*{box-sizing:border-box}body{margin:0;background:white;color:var(--ink);font-family:system-ui,'PingFang SC',sans-serif;
  font-size:16px;line-height:1.75}nav{background:var(--soft);border-bottom:1px solid var(--line)}
nav>div{display:flex;gap:.6rem 1.1rem;align-items:center;flex-wrap:wrap;max-width:1160px;margin:auto;padding:13px 24px}
nav a{font-size:.91rem;color:var(--sub);text-decoration:none}nav a[aria-current=page]{color:var(--accent);font-weight:700}
nav .home{font-weight:720;color:var(--ink);margin-right:.65rem}
main{max-width:900px;margin:0 auto;padding:32px 24px 54px}main.wide-main{max-width:1320px}
h1,h2,h3{line-height:1.28;font-weight:720}h1{font-size:clamp(2rem,5vw,3.05rem);margin:18px 0 20px}
h2{font-size:1.46rem;margin:2.35rem 0 .75rem}h3{font-size:1.13rem;margin:1.9rem 0 .65rem}
p{margin:.65rem 0 1rem}a{color:var(--accent);text-decoration-thickness:.08em;text-underline-offset:.18em}
img{display:block;max-width:100%;height:auto;margin:1.7rem auto;border:1px solid var(--line);border-radius:8px}
.wide{overflow-x:auto;margin:1rem 0 1.6rem}table{width:100%;border-collapse:collapse;font-size:.86rem;line-height:1.53}
th,td{padding:.55rem .63rem;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
thead{background:var(--soft)}tbody tr:nth-child(even){background:#f9fbfd}td[style*=right],th[style*=right]{text-align:right}
pre{padding:1rem;background:var(--soft);overflow:auto;border:1px solid var(--line);border-radius:6px;line-height:1.55}
code{font-family:ui-monospace,monospace;font-size:.86em}p code,li code{padding:.08rem .2rem;background:var(--soft);overflow-wrap:anywhere}
.equation{overflow-x:auto;padding:.35rem 0}footer{border-top:1px solid var(--line);padding:1rem 0;margin-top:2.7rem;color:var(--sub);font-size:.9em}
@media print{nav{display:none}main{max-width:none;padding:0}img{break-inside:avoid;max-height:594pt}h2{break-after:avoid}}
"""
MATH = re.compile(r"\$\$(.*?)\$\$|\\\[(.*?)\\\]|\\\((.*?)\\\)|(?<!\$)\$([^$\n]+?)\$(?!\$)", re.S)
FENCE = re.compile(r"(^```.*?^```|`[^`\n]+`)", re.M | re.S)


def convert_body(text, source):
    tokens = {}

    def protect(match):
        contents = next(group for group in match.groups() if group is not None)
        inline = match[3] is not None or match[4] is not None
        key = f"PMCEXPRESSION{len(tokens):05}TOKEN"
        tokens[key] = convert(contents.strip(), display="inline" if inline else "block")
        return key if inline else f'<div class="equation">{key}</div>'

    components = FENCE.split(text)
    for i in range(0, len(components), 2):
        components[i] = MATH.sub(protect, components[i])
    body = markdown.markdown("".join(components), extensions=["fenced_code", "tables", "toc"])
    for key, formula in tokens.items():
        body = body.replace(key, formula)
    body = body.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")
    def rewrite(match):
        attribute, value = match.groups()
        url = urlsplit(value)
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            return match.group(0)
        path = posixpath.normpath(posixpath.join(posixpath.dirname(source), url.path))
        page = PAGES.get(path, (path, None))[0]
        moved = urlunsplit(url._replace(path=page))
        return f'{attribute}="{moved}"'

    return re.sub(r'(href|src)="([^"]+)"', rewrite, body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-results", action="store_true", help="Render the completed first-results report.")
    pages = FIRST_PAGE if parser.parse_args().first_results else PAGES
    for source, (path, label) in pages.items():
        if not (HERE/source).exists():
            raise FileNotFoundError(HERE/source)
        contents = (HERE/source).read_text()
        if "_NUMERICAL_READING -->" in contents:
            raise ValueError("Insert the completed independent scores and conclusions before rendering")
        nav = "".join(f'<a href="{p}"' + (' aria-current="page"' if p == path else '') + f'>{t}</a>'
                      for p, t in pages.values())
        wide = ' class="wide-main"' if path in ("results.html", "engineering.html", "mechanisms.html", "conditions.html",
                                               "rf-mechanisms.html", "joint-updates.html") else ""
        page = f'''<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(label)} · Port–Maxwell</title><style>{CSS}</style></head>
<body><nav><div><a class="home" href="{BASE}">Port–Maxwell</a>{nav}</div></nav>
<main{wide}>{convert_body(contents, source)}<footer><a href="{source}">Markdown 原稿</a></footer></main>
</body></html>
'''
        (HERE/path).write_text(page)


if __name__ == "__main__":
    main()
