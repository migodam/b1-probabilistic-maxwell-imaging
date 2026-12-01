"""Render the Chinese Markdown report, derivation, and handoff as static pages."""

from html import escape
from pathlib import Path
import re

import markdown


HERE = Path(__file__).resolve().parent
STUDY = 'research/subcell_interface_inversion_20261202'
REMOTE = f'https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/{STUDY}'
PAGES = {
    'REPORT_ZH.md': ('index.html', '32² 可微亚像元界面全波反演'),
    'THEORY_ZH.md': ('theory.html', '有效张量与全波伴随'),
    'LITERATURE_ZH.md': ('literature.html', '文献对照'),
    'STAGE_GATES_ZH.md': ('gates.html', '门槛与配对统计'),
    'REFINE_FREEZE_ZH.md': ('refine.html', '正演修正合同'),
    'REPRODUCE_ZH.md': ('reproduce.html', '复现'),
    'HANDOFF_ZH.md': ('handoff.html', '研究交接'),
    'FORWARD_METHODS_ZH.md': ('operator.html', '前向实现与数值校验'),
    'INVERSE_METHODS_ZH.md': ('inverse.html', '盲反演实现与计费'),
}


def render(filename, title, destination):
    text = (HERE / filename).read_text(encoding='utf-8')
    for source, (html, _) in PAGES.items():
        text = re.sub(r'\]\((?:\./)?' + re.escape(source) + r'(?=\)|#)', f']({html}', text)
    text = re.sub(r'\]\((?:\./)?([a-zA-Z0-9_]+\.py|CONFIG_STAGE1B\.json|ORIGINAL_REQUEST\.md|'
                  r'NEON_SUMMARY_ZH\.md|REVIEW_(?:ASTRA|SOL)_ZH\.md)(?=\)|#)', rf']({REMOTE}/\1', text)
    engine = markdown.Markdown(extensions=['extra', 'toc', 'sane_lists'])
    segments = re.split(r'(\\\(.+?\\\)|\\\[.+?\\\]|\$\$.+?\$\$)', text, flags=re.S)
    for index in range(1, len(segments), 2):
        segments[index] = segments[index].replace('\\', '&#92;').replace('<', '&lt;')
    body = engine.convert(''.join(segments))
    nav = [('index.html', '报告'), ('theory.html', '推导'), ('operator.html', '算子'), ('gates.html', '门槛'),
           ('literature.html', '文献'), ('reproduce.html', '复现'), ('handoff.html', '交接')]
    navigation = []
    for href, label in nav:
        marker = ' aria-current="page"' if href == destination else ''
        navigation.append(f'<a href="{href}"{marker}>{label}</a>')
    header = '\n'.join(navigation)
    page = f"""<!DOCTYPE html>
<html lang="zh-Hans">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{escape(title)} | Inv_SLAM</title>
  <link rel="stylesheet" href="report.css">
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head>
<body>
  <header><div class="frame"><a class="project" href="../../">Inv_SLAM</a><nav aria-label="研究资料">{header}</nav></div></header>
  <main class="frame">{body}</main>
</body>
</html>
"""
    (HERE / destination).write_text(page, encoding='utf-8')


if __name__ == '__main__':
    for source, (file, label) in PAGES.items():
        render(source, label, file)
