"""Render Markdown and local data for B1 Pages; no analytics or hidden data requests."""
from pathlib import Path
import markdown,re,html
HERE=Path(__file__).resolve().parent
files={'REPORT_ZH.md':'index.html','FREEZE_ZH.md':'protocol.html','THEORY_ZH.md':'theory.html',
       'FOCUS_ZH.md':'focus.html','HANDOFF_ZH.md':'handoff.html','TABLES_ZH.md':'tables.html','METHODS_ZH.md':'methods.html','EXTENSION_ZH.md':'extension.html'}
NAV=[("index","结论"),("viewer","三维查看器"),("tables","配对数据"),("focus","场与方差"),("theory","理论"),
     ("protocol","冻结合同"),("cavity/index","闭腔"),("handoff","复现")]
def render(p):
    nested=p.parent!=HERE
    root='../' if nested else ''
    q=p.with_name(files[p.name])
    active=q.relative_to(HERE).as_posix()
    src=p.read_text()
    # Protect LaTeX from Markdown, except inside code fences.
    formulas={}
    def keep(m):
        if m[0].startswith(chr(96)*3):return m[0]
        name='LATEXBLOCK'+str(len(formulas))+'END'
        formulas[name]=html.escape(m[0],quote=False)
        return name
    raw=re.sub(r'[\x60]{3}[\s\S]*?[\x60]{3}|\$\$[\s\S]+?\$\$|(?<!\$)\$[^$\n]+?\$(?!\$)',keep,src)
    body=markdown.markdown(raw,extensions=['fenced_code','tables','toc','sane_lists'])
    for k,v in formulas.items():body=body.replace(k,v)
    for name,page in files.items():
        body=re.sub(r'href="((?:\.\./|cavity/)?)'+re.escape(name)+r'(?=["#])',lambda m:'href="'+m[1]+page,body)
    body=body.replace('<table>','<div class="grid"><table>').replace('</table>','</table></div>')
    title=html.escape(src.splitlines()[0].lstrip('# '))
    links=''.join(f'<a href="{root}{k}.html"'+(' aria-current="page"' if k+'.html'==active else '')+'>'+lbl+'</a>' for k,lbl in NAV)
    gh='https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/'+HERE.name+'/'+p.relative_to(HERE).as_posix()
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>'''+title+''' · P7</title><link rel="stylesheet" href="'''+root+'''paper.css">
<script>window.MathJax={tex:{inlineMath:[['$','$']],displayMath:[['$$','$$']]},options:{skipHtmlTags:['script','noscript','style','textarea','pre','code']}}</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<header><div><a href="'''+root+'''../">B1　/　Maxwell 逆散射</a><span>2026.12.12　 ·　 P7</span></div><nav>'''+links+'''</nav></header>
<main>'''+body+'''</main><footer><a href="'''+gh+'''">Markdown 原文</a>　·　<a href="'''+root+'''handoff.html">代码、数据和运行说明</a></footer></html>'''
    q.write_text(doc)
if __name__=='__main__':
    for p in [*HERE.glob('*.md'),*(HERE/'cavity').glob('*.md')]:
        if p.name in files:render(p)
