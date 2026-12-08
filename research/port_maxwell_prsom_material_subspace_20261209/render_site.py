"""Render study pages using the existing Port–Maxwell research layout."""

from html import escape
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper1_unified_benchmark_20261208"))
import render_report_site as site


PAGES = {
    "REPORT_ZH.md": ("index.html", "报告"),
    "METHODS_ZH.md": ("methods.html", "推导与算法"),
    "RESULTS_ZH.md": ("results.html", "逐件结果"),
    "REPRODUCE_ZH.md": ("handoff.html", "复现与交接"),
}
site.PAGES = PAGES


def main():
    for source, (target, title) in PAGES.items():
        body = site.convert_body((HERE / source).read_text(encoding="utf-8"), source)
        nav = []
        for name, label in PAGES.values():
            selected = ' aria-current="page"' if name == target else ""
            nav.append(f'<a href="{name}"{selected}>{label}</a>')
        layout = ' class="wide-main"' if target == "results.html" else ""
        page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · PR–SOM 与材料子空间</title><style>{site.CSS}</style></head>
<body><nav><div><a class="home" href="{site.BASE}">Port–Maxwell</a>{''.join(nav)}</div></nav>
<main{layout}>{body}<footer><a href="{source}">Markdown 原稿</a></footer></main>
</body></html>
"""
        (HERE / target).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
