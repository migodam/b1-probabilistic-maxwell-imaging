"""Render one navigable public edition of the Chinese research notes."""
from pathlib import Path
from html import escape
import os,posixpath,re,markdown
from urllib.parse import urlsplit
HERE=Path(__file__).resolve().parent
TAG='pm-ext-p8-v2-causal-20261212'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
BLOB=REPO+'/blob/'+TAG+'/research/'+HERE.name+'/'
SPECIAL={'REPORT_ZH.md':'index.html','HANDOFF_ZH.md':'handoff.html','THEORY_ZH.md':'theory.html',
         'A_METHOD_ZH.md':'a.html','ATLAS_ZH.md':'atlas.html','FREEZE_ZH.md':'protocol.html'}
NAV=[('index.html','结论'),('theory.html','推导'),('A_RESULTS_ZH.html','校准'),('B_RESULTS_ZH.html','成像'),('atlas.html','图册'),
     ('viewer.html','剖面'),('protocol.html','协议'),('handoff.html','复算')]
def relative(f,parent):
    return posixpath.relpath(f,parent)
def convert(path,lookup):
    raw=path.read_text()
    source=path.relative_to(HERE).as_posix()
    name=lookup[source]
    folder=posixpath.dirname(name) or '.'
    title=escape(next(l[2:].strip() for l in raw.splitlines() if l.startswith('# ')))
    def rel(target):return relative(target,folder)
    def ref(m):
        key,url=m.groups()
        if url.startswith(('#','//')) or urlsplit(url).scheme:return m[0]
        path,sep,frag=url.partition('#')
        full=posixpath.normpath(posixpath.join(folder,path))
        if full in lookup:url=rel(lookup[full])+sep+frag
        elif full.startswith('../') and not path.endswith('html'):
            url=REPO+'/blob/'+TAG+'/research/'+posixpath.normpath(HERE.name+'/'+full)+sep+frag
        elif full.endswith(('.py','.sh','.txt','.md','.template')):url=BLOB+full+sep+frag
        return f'{key}="{url}"'
    eq=[]
    def replace(m):
        block=bool(m[1]=='$$')
        txt=escape(m[2],quote=False)
        eq.append(('\\['+txt+'\\]') if block else ('\\('+txt+'\\)'))
        return 'PEIGHTEQUATION'+str(len(eq)-1)+'END'
    # Leave command substitutions, shell variables and literal dollar signs in code intact.
    parts=re.split(r'(`{3}[^\n]*\n.*?\n`{3}|`[^`\n]*`)',raw,flags=re.S)
    src=''.join(chunk if i%2 else re.sub(r'(\$\$|\$)(.+?)\1',replace,chunk,flags=re.S)
                for i,chunk in enumerate(parts))
    md=markdown.Markdown(extensions=['tables','fenced_code','toc','sane_lists','attr_list'],
                       extension_configs={'toc':{'toc_depth':'2-2','baselevel':1}})
    content=md.convert(src)
    content=re.sub('PEIGHTEQUATION([0-9]+)END',lambda m:eq[int(m[1])],content)
    content=re.sub(r'(href|src)="([^"]+)"',ref,content)
    content=content.replace('<table>','<div class="hscroll"><table>').replace('</table>','</table></div>')
    content=re.sub(r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>',
      r'<figure><a href="\2"><img loading="lazy" alt="\1" src="\2"></a><figcaption>\1</figcaption></figure>',content)
    menu=''.join('<a href="'+rel(x)+'"'+(' aria-current="page"' if x==name else '')+'>'+lab+'</a>' for x,lab in NAV)
    toc=md.toc if md.toc_tokens else ''
    math='<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>' if eq else ''
    s=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><link rel="icon" href="data:,">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Port–Maxwell</title><link rel="stylesheet" href="{rel('study.css')}">{math}</head>
<body><header><div class="head"><a class="series" href="{rel('index.html')}">PORT–MAXWELL <span> / 08.2</span></a>
<nav>{menu}</nav></div></header>
<main><aside><div><small>2026.12.12　/　逆散射</small>{toc}
<a href="{REPO}/releases/tag/{TAG}">数据和复现包 ↗</a><a href="{BLOB+source}">Markdown 原文 ↗</a></div></aside>
<article>{content}<footer>Inv_SLAM　·　Port–Maxwell　/　<a href="{rel('index.html')}">研究结论</a>　<a href="{rel('handoff.html')}">复现入口</a>　<a href="{rel('../experiment_handbook/index.html')}">实验手册</a></footer></article></main></body></html>
"""
    (HERE/name).write_text(s)
if __name__=='__main__':
    src=sorted(p for p in HERE.glob('*.md') if p.name not in ('REQUEST_ZH.md','TASK_RESUME.md'))
    mapping={p.relative_to(HERE).as_posix():SPECIAL.get(p.relative_to(HERE).as_posix(),
              p.relative_to(HERE).with_suffix('.html').as_posix()) for p in src}
    for p in src:convert(p,mapping)
    print('Chinese research pages',len(mapping))
