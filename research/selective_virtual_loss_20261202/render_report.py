"""Render the report, theory, and documented experiment into the existing site."""

import argparse
from html import escape
from pathlib import Path
import re

from latex2mathml.converter import convert
import markdown


PAGES = {
    "REPORT_ZH.md": ("index.html", "研究报告"),
    "THEORY_ZH.md": ("theory.html", "理论与先例"),
    "FROZEN_GATES_ZH.md": ("design.html", "冻结判据"),
    "STAGE1_ENGINE_ZH.md": ("engine.html", "方法合同"),
    "INDEPENDENT_REVIEW_ZH.md": ("audit.html", "独立复算"),
    "REPRODUCE.md": ("reproduce.html", "数据与复现"),
    "HANDOFF_ZH.md": ("handoff.html", "交接"),
    "NEON_REVIEW_ZH.md": ("neon.html", "Neon CLI 复核"),
    "ASTRA_ADJUDICATION_ZH.md": ("adjudication.html", "Astra 科研裁决"),
    "USER_REQUEST.md": ("request.html", "任务范围"),
}
TITLE = "材料选择性虚拟损耗"
CODE = chr(96)
MATH = re.compile(
    rf"(?P<code>{CODE*3}[\s\S]+?{CODE*3}|{CODE}[^{CODE}\n]+{CODE})|"
    r"(?P<block>\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])|"
    r"(?P<inline>\\\([^\n]+?\\\)|(?<!\\)\$[^\n$]+?\$)"
)


def article(text):
    formulas = {}

    def replace(match):
        if match["code"]:
            return match[0]
        display = bool(match["block"])
        length = 2 if display or match[0].startswith("\\(") else 1
        token = f"SVLFORMULA{len(formulas):05d}TOKEN"
        locator = f"<p>{token}</p>" if display else token
        formulas[locator] = convert(match[0][length:-length], display="block" if display else "inline")
        return f"\n\n{token}\n\n" if display else token

    body = markdown.markdown(MATH.sub(replace, text), extensions=["tables", "fenced_code", "toc"])
    for locator, mathml in formulas.items():
        body = body.replace(locator, mathml)
    for name, (url, _) in PAGES.items():
        body = body.replace(f'href="{name}"', f'href="{url}"')
        body = body.replace(f'href="{name}#', f'href="{url}#')
    return body.replace("<table>", '<div class="table-scroll"><table>').replace("</table>", "</table></div>")


def render(folder):
    for file, (url, label) in PAGES.items():
        links = []
        for page, name in PAGES.values():
            if page not in {"adjudication.html", "neon.html", "request.html"}:
                current = ' aria-current="page"' if page == url else ""
                links.append(f'<a href="{page}"{current}>{escape(name)}</a>')
        nav = "".join(links)
        body = article((folder/file).read_text(encoding="utf-8"))
        html = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>{escape(label)} · {TITLE}</title>
<link rel="stylesheet" href="site.css"></head>
<body><header><div class="shell top"><a class="brand" href="../experiment_handbook/">Maxwell 逆散射研究</a>
<nav aria-label="研究章节">{nav}</nav></div></header>
<main class="shell"><article>{body}</article></main>
<footer><div class="shell">Inv_SLAM · {TITLE} · 2026-12-02</div></footer></body></html>
"""
        (folder/url).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=Path(__file__).parent, nargs="?")
    render(parser.parse_args().folder)
