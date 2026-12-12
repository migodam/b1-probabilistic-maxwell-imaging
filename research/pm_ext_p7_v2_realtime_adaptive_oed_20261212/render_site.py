"""Render the manuscript and linked local substudies with a shared navigation bar."""
from pathlib import Path
import html,os,re
import markdown
HERE=Path(__file__).resolve().parent
PRIVATE={'ORIGINAL_REQUEST.md','TASK_RESUME.md'}
names={'REPORT_ZH':'index','FREEZE_ZH':'protocol','README_ZH':'wiring','OPEN_SPARSE_ZH':'geometry'}
NAV=[("index","结论"),("viewer","三维比较"),("phase","延迟与净信息"),("tables","数据表"),
     ("field","场与方差"),("theory","理论"),("protocol","冻结合同"),("cavity/index","高 Q 闭腔"),("handoff","复现")]
def output(p):
    return p.with_name(names.get(p.stem,p.stem.removesuffix('_ZH').lower())+'.html')
pages={p:output(p) for p in HERE.rglob('*.md') if p.name not in PRIVATE}

def render(p,q):
    root='../'*(len(p.relative_to(HERE).parts)-1)
    active=q.relative_to(HERE).as_posix()
    src=p.read_text()
    formulas={}
    def keep(m):
        if m[0].startswith(chr(96)):return m[0]
        name='LATEXBLOCK'+str(len(formulas))+'END'
        formulas[name]=html.escape(m[0],quote=False)
        return name
    raw=re.sub(r'[\x60]{3}[\s\S]*?[\x60]{3}|[\x60][^\x60\n]+[\x60]|\$\$[\s\S]+?\$\$|(?<!\$)\$[^$\n]+?\$(?!\$)',keep,src)
    body=markdown.markdown(raw,extensions=['fenced_code','tables','toc','sane_lists'])
    for k,v in formulas.items():body=body.replace(k,v)
    def page_link(m):
        name=m.group(1)
        if '://' in name:return m[0]
        t=(p.parent/name).resolve()
        return ('href="'+os.path.relpath(pages[t],p.parent)) if t in pages else m[0]
    body=re.sub(r'href="([^"#]+\.md)(?=["#])',page_link,body)
    body=body.replace('<table>','<div class="grid"><table>').replace('</table>','</table></div>')
    body=body.replace('<img ', '<img loading="lazy" decoding="async" ')
    title=html.escape(src.splitlines()[0].lstrip('# '))
    links=''.join(f'<a href="{root}{k}.html"'+(' aria-current="page"' if k+'.html'==active else '')+'>'+lbl+'</a>' for k,lbl in NAV)
    gh='https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/'+HERE.name+'/'+p.relative_to(HERE).as_posix()
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>'''+title+''' · P7-v2</title><link rel="stylesheet" href="'''+root+'''paper.css">
<script>window.MathJax={tex:{inlineMath:[['$','$']],displayMath:[['$$','$$']]},options:{skipHtmlTags:['script','noscript','style','textarea','pre','code']}}</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<header><div><a href="'''+root+'''../">B1　/　Maxwell 逆散射</a><span>2026.12.12　 ·　 P7-v2</span></div><nav>'''+links+'''</nav></header>
<main>'''+body+'''</main><footer><a href="'''+gh+'''">Markdown 原文</a>　·　<a href="'''+root+'''handoff.html">代码、数据和运行说明</a></footer></html>'''
    q.write_text(doc)
if __name__=='__main__':
    for p,q in pages.items():render(p,q)
    print(len(pages),'documents')
