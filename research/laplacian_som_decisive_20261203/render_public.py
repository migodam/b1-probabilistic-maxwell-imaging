"""Render the public plain-HTML citable report with local figures and results."""
from html import escape
from pathlib import Path
import re
import sys

import markdown


ROOT = Path(__file__).resolve().parent
ROUTES = {
    "VERDICT_ZH.md": "index.html",
    "THEORY_AND_BASELINES.md": "theory.html",
    "REPRODUCE.md": "reproduce.html",
    "CHAT_HANDOFF.md": "handoff.html",
    "NEXT_THEOREM.md": "next-theorem.html",
}
CSS = """
  :root { color-scheme: light; --text: #222a32; --muted: #4d5e6b; --accent: #155b64; --bg: #f6f7f6; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 16px/1.75 system-ui, sans-serif; }
  header { background: #15313a; color: #f5fcfb; padding: 1rem max(1.25rem, calc((100vw - 65rem)/2)); }
  nav { display: flex; flex-wrap: wrap; gap: .35rem 1.25rem; }
  nav a { color: #d4ede9; }
  main { padding: 1.5rem clamp(1rem, 4vw, 3rem) 3.5rem; margin: 0 auto; max-width: 68rem; background: white; min-height: 92vh; }
  h1 { line-height: 1.3; font-size: clamp(1.85rem, 4vw, 2.6rem); letter-spacing: -.025em; }
  h2 { border-top: 1px solid #dfe6e6; margin-top: 2rem; padding-top: 1rem; line-height: 1.4; }
  a { color: var(--accent); text-underline-offset: .18em; }
  img { max-width: 100%; height: auto; display: block; }
  table { width: 100%; border-collapse: collapse; font-size: .91rem; margin: .85rem 0 1rem; }
  th, td { border-bottom: 1px solid #dee5e6; padding: .6rem .7rem; text-align: left; vertical-align: top; }
  th { background: #e9f3f1; }
  pre, .equation { background: #f2f6f5; padding: .8rem 1rem; overflow-x: auto; border-radius: .35rem; }
  code { font-size: .87em; }
  @media (max-width: 640px) { table { display: block; overflow-x: auto; } }
"""


def transform_math(text):
    expression = re.compile(r"\\\[(.*?)\\\]|\\\((.*?)\\\)", re.S)

    def math(match):
        if match[2] is not None:
            return '<span class="math">\\(' + escape(match[2]) + '\\)</span>'
        return '\n\n<div class="equation">\\[' + escape(match[1]) + '\\]</div>\n\n'

    return expression.sub(math, text)


def render(destination):
    top_links = [("报告", "index.html"), ("方法", "theory.html"), ("复现", "reproduce.html"),
                 ("交接", "handoff.html"), ("待证问题", "next-theorem.html")]
    nav = " ".join(f'<a href="{href}">{name}</a>' for name, href in top_links)
    for filename, page in ROUTES.items():
        source = (ROOT / filename).read_text()
        for slug, route in ROUTES.items():
            source = source.replace(f"]({slug})", f"]({route})")
        title = source.splitlines()[0].removeprefix("# ")
        body = markdown.markdown(transform_math(source), extensions=["tables", "fenced_code"])
        html = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>{CSS}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<header><nav aria-label="研究文档">{nav}</nav></header>
<main>{body}</main>
</html>
"""
        (destination / page).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
    dest.mkdir(parents=True, exist_ok=True)
    render(dest)
