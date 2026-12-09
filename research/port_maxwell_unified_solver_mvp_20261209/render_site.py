"""Render the report, hardware handoff and ledger on the existing research site."""

from html import escape
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper1_unified_benchmark_20261208"))
import render_report_site as site


PAGES = {
    "REPORT_ZH.md": ("index.html", "总报告"),
    "RESULTS_ZH.md": ("results.html", "求解器结果"),
    "MVP_HARDWARE_ZH.md": ("bench.html", "双支柱台架"),
    "MASTER_LEDGER_ZH.md": ("ledger.html", "跨实验总账"),
    "REPRODUCE_ZH.md": ("handoff.html", "复现"),
    "PROTOCOL_ZH.md": ("protocol.html", "配对合同"),
    "SOLVER_CONTRACT_ZH.md": ("solver.html", "求解器实现"),
    "CROSSOVER_ZH.md": ("crossover.html", "线性步边界"),
}
site.PAGES = PAGES


def main():
    for source, (target, title) in PAGES.items():
        manuscript = (HERE / source).read_text(encoding="utf-8")
        manuscript = re.sub(r"\b(US|S)\$(?=\s*\d)", r"\1&#36;", manuscript)
        body = site.convert_body(manuscript, source)
        nav = []
        for url, label in PAGES.values():
            mark = ' aria-current="page"' if url == target else ""
            nav.append(f'<a href="{url}"{mark}>{label}</a>')
        wide = ' class="wide-main"' if target in ("ledger.html", "results.html") else ""
        page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Port–Maxwell 求解器与台架</title><style>{site.CSS}</style></head>
<body><nav><div><a class="home" href="{site.BASE}">Port–Maxwell</a>{''.join(nav)}</div></nav>
<main{wide}>{body}<footer><a href="{source}">Markdown 原稿</a></footer></main>
</body></html>
"""
        (HERE / target).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()

