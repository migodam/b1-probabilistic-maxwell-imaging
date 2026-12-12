"""Render linked study documents with the existing B1 site convention."""
import re,html,os
from pathlib import Path
import markdown
ROOT=Path(__file__).resolve().parent
PAGES={
    'REPORT_ZH.md':('index.html','研究结论'),
    'THEORY_ZH.md':('theory.html','定理与反例'),
    'wave/REPORT_ZH.md':('wave/index.html','前向收敛'),
    'cavity/REPORT_ZH.md':('cavity/index.html','高 Q 闭腔'),
    'acquisition/README.md':('acquisition/index.html','独立真值'),
    'synthetic/REPORT_ZH.md':('synthetic/index.html','开放体'),
    'fresnel/REPORT_ZH.md':('fresnel/index.html','实测'),
    'HANDOFF_ZH.md':('handoff.html','复算与交接'),
    'resonance/REPORT_ZH.md':('resonance/index.html','114 模复验'),
    'synthetic2/REPORT_ZH.md':('synthetic2/index.html','开放体细网'),
    'fresnel2/REPORT_ZH.md':('fresnel2/index.html','实测续验')
}
for src in sorted(ROOT.rglob('*.md')):
    key=src.relative_to(ROOT).as_posix()
    if key in PAGES: continue
    filename=src.stem.lower().removesuffix('_zh')+'.html'
    title=src.read_text().splitlines()[0].strip('# ')
    PAGES[key]=((src.parent/filename).relative_to(ROOT).as_posix(),html.escape(title))
assert len({pair[0] for pair in PAGES.values()})==len(PAGES)
CSS="""
:root{color-scheme:light;--ink:#192e40;--teal:#006f69;--paper:#fff;--rule:#d6e1e8}
*{box-sizing:border-box}
body{margin:0;background:#f2f6f7;color:var(--ink);font:16px/1.82 system-ui,-apple-system,"PingFang SC",sans-serif}
header,main,footer{width:min(1160px,100%);margin:auto;padding:20px clamp(15px,4vw,50px)}
nav{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:15px}
nav a{text-decoration:none}nav [aria-current]{border-bottom:2px solid var(--teal);font-weight:700}
main{background:var(--paper);padding-bottom:42px}
.crumb{font-size:13px;margin-bottom:10px;color:#546573;letter-spacing:.04em}
a{color:var(--teal);text-underline-offset:3px}h1,h2,h3{line-height:1.42;letter-spacing:.008em}
h1{font-size:clamp(1.7rem,3.1vw,2.5rem);margin:14px 0 20px;max-width:32ch}
h2{font-size:1.35rem;margin-top:2em;border-top:1px solid var(--rule);padding-top:1.15em}
h3{font-size:1.1rem;margin:1.6em 0 .7em}
table{border-collapse:collapse;min-width:min(660px,100%);width:100%;font-variant-numeric:tabular-nums;font-size:.925rem;line-height:1.52}
th,td{padding:.55rem .65rem;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{background:#e9f1f5}tbody tr:nth-child(even){background:#f6f8fa}
pre,.scroll,mjx-container[display="true"]{overflow-x:auto;max-width:100%;padding:4px 0}
pre{background:#102c40;color:#eff8ff;padding:15px 20px;line-height:1.5}
code{font: .9em/1.5 "SFMono-Regular",Consolas,monospace;overflow-wrap:anywhere}
img{display:block;max-width:100%;height:auto;margin:24px auto 16px}
footer{color:#546573;font-size:14px}li{margin:.38em 0}p{overflow-wrap:anywhere}
blockquote{border-left:3px solid var(--teal);margin:1em 0;padding:.2em 1.2em;background:#f3f8f8}
@media print{header,footer{display:none}body{background:white}a{color:inherit}table,figure,img{break-inside:avoid}}
"""
def render(src,target,title):
    txt=src.read_text().replace('~~~', chr(96)*3)
    lookup={}
    def keep(match):
        k='FORMULA'+str(len(lookup))+'ZZ'
        d=match.group(0)
        if d.startswith('$$'):
            d=r'\['+html.escape(d[2:-2],quote=False)+r'\]'
        elif d.startswith('$'):
            d=r'\('+html.escape(d[1:-1],quote=False)+r'\)'
        lookup[k]=d
        return k
    blocks=re.split(r'(?ms)(^\x60\x60\x60.*?^\x60\x60\x60[^\n]*$|\x60[^\n\x60]*\x60)',txt)
    for j in range(0,len(blocks),2):
        blocks[j]=re.sub(r'\\\[(.*?)\\\]',lambda m:'$$'+m[1]+'$$',blocks[j],flags=re.S)
        blocks[j]=re.sub(r'\\\((.*?)\\\)',lambda m:'$'+m[1]+'$',blocks[j])
        blocks[j]=re.sub(r'\$\$[\s\S]*?\$\$|(?<!\$)\$[^$\n]+\$(?!\$)',keep,blocks[j])
    body=markdown.markdown(''.join(blocks),extensions=['fenced_code','tables','toc'])
    for k,d in lookup.items():body=body.replace(k,d)
    def remap(m):
        v=m.group(1)
        if '://' in v or v.startswith('#'):return m.group(0)
        path,sep,anchor=v.partition('#')
        p=os.path.normpath(os.path.join(src.parent,path))
        local=os.path.relpath(p,ROOT)
        if local in PAGES:
            q=os.path.relpath(ROOT/PAGES[local][0],target.parent)
            return f'href="{q}{sep}{anchor}"'
        if local.startswith('../') and path.endswith(('.md','.py','.csv')):
            q=os.path.normpath('research/'+ROOT.name+'/'+local)
            return f'href="https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/{q}{sep}{anchor}"'
        return m.group(0)
    body=re.sub('href="([^"]+)"',remap,body)
    body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    nav=[]
    for p,label in list(PAGES.values())[:11]:
        attr=' aria-current="page"' if target==ROOT/p else ''
        nav.append(f'<a href="{os.path.relpath(ROOT/p,target.parent)}"{attr}>{label}</a>')
    base=os.path.relpath(ROOT,target.parent)
    nav.append(f'<a href="{base}/explorer.html">交互相图</a>')
    nav.append(f'<a href="{base}/atlas.html">三维图册</a>')
    nav.append(f'<a href="{base}/resonance/viewer.html">114 模切片</a>')
    raw='https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/'+ROOT.name+'/'+str(src.relative_to(ROOT))
    tex='<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>' if lookup else ''
    target.write_text(f'''<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8"><link rel="icon" href="data:,">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · P2-v2 · 高对比反演与端口耗散</title><style>{CSS}</style>{tex}</head>
<body><header><div class="crumb"><a href="{base}/../">B1 Maxwell</a>　/　Port–Maxwell　/　P2-v2　/　2026-12-12</div><nav>{''.join(nav)}</nav></header>
<main>{body}</main><footer><a href="{raw}">Markdown 原文</a>　·　<a href="{base}/handoff.html">复算与交接</a>　·　<a href="{base}/../experiment_handbook/">实验手册</a></footer></body></html>''')
if __name__=='__main__':
    for name,(file,title) in PAGES.items():
        render(ROOT/name,ROOT/file,title)
