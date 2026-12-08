"""Render the Chinese report and Chat handoff on the existing research site."""

from html import escape
from pathlib import Path
import re

from markdown import markdown

HERE = Path(__file__).resolve().parent
MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.DOTALL)


def latex(match):
    if match[1] is not None:
        return r'<span class="math">\(' + escape(match[1]) + r'\)</span>'
    return '\n\n<div class="wide math">\\[' + escape(match[2]) + '\\]</div>\n\n'


def make(source, file, title):
    content = MATH.sub(latex, (HERE/source).read_text())
    body = markdown(content, extensions=["tables","fenced_code","toc"])
    body = body.replace("<table>",'<div class="wide"><table>').replace("</table>","</table></div>")
    body = re.sub(r'src="(figures/[^"\n]+\.png)"', r'src="\1" loading="lazy" decoding="async"', body)
    html = f'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><link rel="stylesheet" href="../experiment_handbook/handbook.css">
<style>main img {{ display:block; max-width:100%; height:auto; border:1px solid var(--rule); background:white; }}
nav a {{ white-space:nowrap; }} .math {{ font-family: serif; }} .wide.math {{ padding: .45rem 0; }}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script></head>
<body><header><a href="../experiment_handbook/">Maxwell 逆散射研究</a>
<nav><a href="index.html">实验报告</a><a href="handoff.html">给 GPT Pro</a><a href="reproduce.html">复现</a>
<a href="results_summary.csv">逐运行数据</a><a href="https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/transient-growth-tm-20261209">原始轨迹</a></nav></header>
<main>{body}</main><footer><a href="{source}">本页 Markdown 源文</a></footer></body></html>
'''
    (HERE/file).write_text(html)


if __name__ == "__main__":
    make("TRANSIENT_GROWTH_REPORT_ZH.md", "index.html", "二维逆散射瞬态噪声增益")
    make("GPT_PRO_PROMPT.md", "handoff.html", "给 GPT Pro 的逆散射瞬态增益问题")
    make("REPRODUCE.md", "reproduce.html", "瞬态增益实验的复现入口")
