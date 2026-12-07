"""Render the new research report with the project's existing static style."""

from html import escape
from pathlib import Path
import re
import shutil

import markdown


HERE=Path(__file__).resolve().parent
PAGES={'REPORT_ZH.md':('index.html','论文主报告'),'THEORY_ZH.md':('theory.html','理论'),
       'TABLES_ZH.md':('tables.html','逐体结果'),'DATA_ZH.md':('data.html','观测与参考'),
       'FRONT_ZH.md':('forward.html','精确前端'),'REPRODUCE_ZH.md':('reproduce.html','复现'),
       'reference_ambiguity_ZH.md':('witness.html','两体证据'),'PROTOCOL_ZH.md':('protocol.html','冻结协议')}


def render():
    shutil.copyfile(HERE.parent/'maxwell_interface_rank_20261208/report.css',HERE/'report.css')
    live={src:dst for src,dst in PAGES.items() if (HERE/src).exists()}
    nav=' '.join(f'<a href="{p}">{label}</a>' for p,label in live.values())
    for source,(target,label) in live.items():
        content=(HERE/source).read_text()
        for name,(dest,_) in live.items():
            content=content.replace(f']({name})',f']({dest})')
        chunks=re.split(r'(\\\(.+?\\\)|\\\[.+?\\\]|\$\$.+?\$\$)',content,flags=re.S)
        for k in range(1,len(chunks),2):
            chunks[k]=escape(chunks[k],quote=False).replace('\\','&#92;').replace('_','&#95;')
        result=markdown.markdown(''.join(chunks),extensions=['extra','toc','sane_lists'])
        (HERE/target).write_text(f'''<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{label} | 三维非球壳的厚度辨识</title><link rel="stylesheet" href="report.css">
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head><body><header><div class="frame"><a class="project" href="../experiment_handbook/">Inv_SLAM</a>
<nav aria-label="研究导航">{nav}</nav></div></header><main class="frame">{result}</main></body></html>
''')


if __name__=='__main__':
    render()
