"""Render the research notes, retaining equations, table widths and local relative links."""
from pathlib import Path
from html import escape
import re,posixpath,markdown
HERE=Path(__file__).resolve().parent
TAG='paper-b-observability-20261216'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
LINKS={'REPORT_ZH.md':'index.html','THEORY_ZH.md':'theory.html','FREEZE_ZH.md':'freeze.html','HANDOFF_ZH.md':'handoff.html','FIELD_NOTE_ZH.md':'field-notes.html',
       'EM_ZH.md':'index.html','EM_PLAN_ZH.md':'design.html','REPLAY_ZH.md':'replay.html','TABLES_ZH.md':'tables.html'}
TABS={'index.html':'研究结论','theory.html':'推导','em/index.html':'独立场解','tables.html':'数值表','explore.html':'材料与复波','freeze.html':'冻结','handoff.html':'复现'}
CSS="""
:root{color-scheme:light;--ink:#163F6B;--link:#0D7A67;--paper:#f3f6f7;--line:#d7e2e3}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:30px}
body{margin:0;background:var(--paper);color:#223749;font:16px/1.83 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans CJK SC",system-ui,sans-serif}
nav,main,footer{width:min(1170px,100%);margin:auto;padding:clamp(16px,4vw,50px)}
nav,footer{display:flex;flex-wrap:wrap;column-gap:clamp(10px,1.7vw,24px);align-items:center;padding-block:17px;font-size:.9rem}
nav strong{margin-right:auto;color:var(--ink);letter-spacing:.13em}
nav [aria-current]{font-weight:750;color:var(--ink);text-decoration:underline;text-decoration-thickness:3px;text-underline-offset:7px}
nav a{text-decoration:none}main{background:white;border-top:4px solid #057f75}a{color:var(--link);text-underline-offset:4px}
a:hover{color:#C44536}a:focus-visible{outline:2px solid #C44536}
h1,h2,h3{line-height:1.36;color:var(--ink);text-wrap:balance;overflow-wrap:anywhere}
h1{font-size:clamp(1.96rem,4vw,2.84rem);max-width:32ch;letter-spacing:-.025em;margin:0 0 28px}
h2{margin:2.1em 0 .9em;padding-top:1.15em;border-top:1px solid var(--line);font-size:clamp(1.43rem,2.6vw,1.86rem)}
h3{margin:1.8em 0 .75em}p,li{overflow-wrap:anywhere}p{margin:1.15em 0}li{margin:.5em 0}strong{color:var(--ink)}
p img{display:block;width:100%;height:auto;margin:28px auto 14px}p:has(>img:only-child){margin:2rem 0}
table{width:100%;border-collapse:collapse;font-size:.885rem;font-variant-numeric:tabular-nums;line-height:1.54}
td,th{padding:.55rem .62rem;text-align:left;vertical-align:middle;border-bottom:1px solid var(--line);white-space:nowrap}
td:has(a),td:has(code){white-space:normal;min-width:118px}tr:nth-child(even){background:#f6f9fa}tbody tr:hover{background:#f1f4f5}
th{color:white;background:#163F6B}
pre,code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.9em}pre{padding:16px 18px;background:#132d40;color:#e2eff1;line-height:1.65}
.scroll,pre,mjx-container[display=true]{max-width:100%;overflow:auto}mjx-container[display=true]{padding:8px 0}
@media (max-width:650px){nav strong{width:100%}nav{line-height:2.35}body{font-size:15px}}
@media print{body{background:white}nav,footer{display:none}main{width:100%;padding:0}.scroll{overflow:visible}table{font-size:8pt}td,th{padding:3pt;white-space:normal}tr,img{break-inside:avoid}}
"""
CSS+="nav,main,footer{max-width:1100px}nav{gap:1.15em;line-height:1.5}nav strong{font-size:.83rem}main>p:first-of-type{font-size:1.06rem}thead th{font-weight:550}td{font-variant-numeric:tabular-nums}h1,h2{letter-spacing:-.02em}p img{max-height:75vh;object-fit:contain}h3{margin-top:2rem}a{text-decoration-thickness:1px}strong{font-weight:650}main>blockquote{margin:2rem 0;padding:.1rem 1.3rem;background:#edf6f3;border-left:4px solid #0D7A67}"
def render(source):
    relative=source.relative_to(HERE)
    directory=relative.parent.as_posix()
    up='../'*(len(relative.parts)-1)
    dst=source.with_name(LINKS[source.name])
    page=dst.relative_to(HERE).as_posix()
    s=source.read_text().replace('S2\\*','S2&#42;').replace('S2*','S2&#42;')
    pieces={}
    def preserve(m):
        val=m[0]
        if val.startswith(chr(92)):
            val=escape(val,quote=False)
        elif val.startswith('$'):
            disp=val.startswith('$$')
            l,r=(r'\[',r'\]') if disp else (r'\(',r'\)')
            n=2 if disp else 1
            val=l+escape(val[n:-n],quote=False)+r
        elif val.startswith(('\x60'*3,'~~~')):
            val='<pre><code>'+escape(val.partition('\n')[2][:-3].rstrip())+'</code></pre>'
        else:
            val='<code>'+escape(val[1:-1])+'</code>'
        key=f'P6TEXMARKER{len(pieces):06d}END'
        pieces[key]=val
        return key
    s=re.sub(r'(?ms)^\x60{3}[^\n]*\n.*?^\x60{3}|^~~~[^\n]*\n.*?^~~~|\x60[^\x60\n]+\x60|\$\$.*?\$\$|\$[^$\n]+\$',preserve,s)
    s=re.sub(r'(?s)\\\[.*?\\\]|\\\(.*?\\\)',preserve,s)
    body=markdown.markdown(s,extensions=['tables','toc','sane_lists'])
    for k,v in pieces.items():
        if v.startswith('<pre>'):body=body.replace('<p>'+k+'</p>',v)
        body=body.replace(k,v)
    def rewrite(m):
        href=m[1]
        if '://' in href or href.startswith('#'):return m[0]
        h,sep,frag=href.partition('#')
        filename=posixpath.basename(h)
        if h.endswith('/'):
            h=REPO+'/tree/'+TAG+'/research/'+HERE.name+'/'+posixpath.normpath(posixpath.join(directory,h))
        elif h.endswith('.md'):
            key=posixpath.normpath(posixpath.join(directory,h))
            if key.startswith('../'):
                h=REPO+'/blob/'+TAG+'/research/'+key[3:]
            elif filename in LINKS:
                h=posixpath.join(posixpath.dirname(h),LINKS[filename])
        elif h.endswith(('.py','.sh','.template')):
            h=REPO+'/blob/'+TAG+'/research/'+HERE.name+'/'+posixpath.normpath(posixpath.join(directory,h))
        elif h.startswith('../../'):
            h=REPO+'/blob/'+TAG+'/research/'+h[6:]
        return 'href="'+escape(h+sep+frag,quote=True)+'"'
    body=re.sub('href="([^"]+)"',rewrite,body)
    body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    heading=escape(s.splitlines()[0].lstrip('# '))
    nav=''.join('<a '+('aria-current="page" ' if page==target else '')+'href="'+up+target+'">'+label+'</a>' for target,label in TABS.items())
    script='<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>' if any(v.startswith('\\') for v in pieces.values()) else ''
    dst.write_text(f'''<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{heading} · Inv_SLAM</title><style>{CSS}</style>{script}</head>
<body><nav aria-label="研究目录"><strong>PAPER B　/　2026.12</strong>{nav}</nav><main>{body}</main>
<footer><a href="{up}../experiment_handbook/index.html">Maxwell 逆散射实验手册</a>
<a href="{REPO}/tree/{TAG}/research/{HERE.name}">研究源码</a><a href="{REPO}/releases/tag/{TAG}">复算包</a></footer></body></html>
''')
if __name__=='__main__':
    for p in sorted(HERE.rglob('*.md')):
        if p.name in LINKS:render(p)
