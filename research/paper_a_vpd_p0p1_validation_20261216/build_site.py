"""Create standalone report pages, volume browser and indexes from locked study results."""
import base64,json,csv,re,sys,html
from pathlib import Path
import numpy as np
from matplotlib.colors import to_hex
from artwork import cmap,HARD
from diagnostics import D,FOLD,rows
from register import LINK,SUB
import markdown

titles={'REPORT':'主报告','FREEZE':'预注册','HANDOFF':'复算交接','THEORY':'理论','YEE':'独立正演','WALL':'六壁阻抗','STRIP':'有限天线','SUPPLEMENT':'补充设计','ATTRIBUTION':'事后分析'}
pages={k:('index' if k=='REPORT' else k.lower())+'.html' for k in titles}
github='https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/'+SUB
links=[('index.html','报告'),('volume.html','三维切片'),('archive.html','图表与数组'),('theory.html','推导'),('freeze.html','预注册'),('handoff.html','复算')]
head=r'''<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>@TITLE · Paper A</title>
<style>
:root{--navy:#163F6B;--teal:#0D7A67;--red:#C44536;--gold:#C98A2C;--ink:#20374d;--muted:#52687D;--line:#d6e1eb}
*{box-sizing:border-box}body{margin:auto;color:var(--ink);font:17px/1.87 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Noto Sans SC",sans-serif;background:white}a{color:var(--teal);text-decoration:underline;text-underline-offset:4px;text-decoration-thickness:1px}a:hover{color:var(--red)}header{background:#fff;border-bottom:1px solid var(--line);padding:14px 5vw 12px;display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap}header strong{font-size:16px;letter-spacing:1px}nav{display:flex;gap:8px 20px;flex-wrap:wrap}nav a{font-size:15px;text-decoration:none}nav a[aria-current]{color:var(--navy);font-weight:750;border-bottom:2px solid var(--gold)}.page{width:min(100% - 52px,1060px);margin:36px auto 88px}main{overflow-wrap:break-word}h1,h2,h3,h4,strong{color:var(--navy)}h1,h2,h3{line-height:1.43;scroll-margin-top:28px}h1{font-size:clamp(28px,3.1vw,40px);margin:.4em 0 .7em;max-width:25em;letter-spacing:-.5px}h2{font-size:clamp(22px,2.3vw,27px);border-top:2px solid var(--navy);padding-top:20px;margin:54px 0 17px}h3{font-size:21px;margin:33px 0 12px}p{margin:.75em 0 1em}p img{display:block;max-width:100%;width:100%;height:auto;margin:20px 0}li{margin:.42em 0}ul,ol{padding-left:1.35em}blockquote{font-size:17.5px;margin:1.1em 0;padding:9px 20px;border-left:4px solid var(--gold);background:#f6f8fa}blockquote p{margin:.3em 0}
.note,footer{font-size:14px;color:var(--muted)}.note{font-weight:650;letter-spacing:.08em;color:var(--teal)}footer{border-top:1px solid var(--line);margin-top:4em;padding:25px 0}.wide{overflow-x:auto;margin:16px 0 20px}table{border-collapse:collapse;border-top:2px solid var(--navy);border-bottom:1px solid var(--navy);font-size:15px;line-height:1.48;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap}th,td{padding:9px 12px;text-align:left}th{color:var(--navy);border-bottom:1px solid var(--navy);white-space:nowrap;background:#f1f5f8}tr:nth-child(even){background:#f6f9fb}tr:hover{background:#e9f4ee}td:first-child,th:first-child{font-weight:550}code,pre{font: .89em/1.65 "SFMono-Regular",Consolas,monospace;color:var(--navy);background:#f2f6f9}code{padding:.13em .32em;overflow-wrap:anywhere}pre{padding:14px;overflow-x:auto}pre code{font-size:1em;padding:0}mjx-container[display=true]{overflow:auto hidden;max-width:100%;padding:6px 0}
details{margin:15px 0;padding:13px 0;border-bottom:1px solid var(--line)}summary{cursor:pointer;font-weight:600;color:var(--navy)}.list{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:8px;padding:15px 0;line-height:1.4}.list a{font-size:14px}input{width:100%;padding:12px;border:1px solid #b1c7da;font:inherit;border-radius:4px}
@media(max-width:680px){.page{width:calc(100% - 32px);margin-top:20px}body{font-size:16px}nav{gap:4px 13px}nav a{font-size:14px}th,td{padding:7px 9px}h2{margin-top:35px}table{font-size:14px}}
@media print{.page{margin:0;width:100%}header,footer,nav{display:none}body{font-size:10pt}h1{font-size:20pt}h2,h3{break-after:avoid}h2{font-size:15pt}p img,table{break-inside:avoid}th,td{font-size:8pt;padding:3px}a{text-decoration:none}}
</style>
<script>window.MathJax={tex:{inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']]},svg:{fontCache:'global'}};</script><script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
</head><body><header><strong>Paper A　/　高 Q 腔逆散射</strong><nav>@LINKS</nav></header><div class="page"><div class="note">INV_SLAM　 ·　 3D MAXWELL　 /　 2026-12-16</div><main>'''
def render(name,title,content,src):
    nav=''.join('<a href="%s"%s>%s</a>'%(url,' aria-current="page"' if url==name else '',s) for url,s in links)
    before=head.replace('@LINKS',nav).replace('@TITLE',title)
    content=content.replace('<table>','<div class="wide"><table>').replace('</table>','</table></div>')
    foot=f'</main><footer>数值仿真　·　<a href="{src}">本页源文件</a>　·　<a href="{github}">项目源码</a>　·　<a href="{LINK}">带数据复现包</a>　·　<a href="../experiment_handbook/">实验手册</a></footer></div></body></html>'
    (D/name).write_text(before+content+foot)
def document(k):
    path=D/(k+'_ZH.md')
    raw=path.read_text()
    math=[]
    def replace(m):
        v=m.group(0);block=v.startswith('$$');t=2 if block else 1
        math.append((r'\[' if block else r'\(')+html.escape(v[t:-t].strip(),quote=False)+(r'\]' if block else r'\)'))
        return f'QMATH{len(math)}END'
    # Never interpret shell variables in fenced source as mathematics.
    buf=[]
    for i,part in enumerate(re.split(r'(?ms)(^~~~[^\n]*\n.*?^~~~[ \t]*$|^\x60{3}[^\n]*\n.*?^\x60{3}[ \t]*$)',raw)):
        buf.append(part if i%2 else re.sub(r'\$\$[\s\S]*?\$\$|\$[^$\n]+\$',replace,part))
    txt=markdown.markdown(''.join(buf),extensions=['tables','fenced_code','toc'],extension_configs={'toc':{'slugify':lambda v,s:re.sub(r'[^\w]+','-',v).strip('-')}})
    for i,m in enumerate(math,1):txt=txt.replace(f'QMATH{i}END',m)
    for lab,url in pages.items():txt=txt.replace('href="'+lab+'_ZH.md','href="'+url)
    render(pages[k],titles[k],txt,path.name)
def volume():
    def packed(x):return base64.b64encode(np.asarray(x,dtype='<f4').tobytes()).decode()
    orig={};recon={}
    for g in ['Y','E','H']:
        for i in range(1,7):
            key=g+str(i).zfill(2)
            with np.load(FOLD/'offline'/(key+'.npz')) as data:
                meta=json.loads(str(data['meta']))
                orig[key]=dict(family=meta['family'],eps=meta['peak'],v=packed(data['x']))
    for g in ['Y','H','E','Y60','E0','YI']:
        with np.load(FOLD/(g+'_images.npz')) as f:x=f['x']
        for r,y in zip(rows(g+'_results'),x,strict=True):
            key='-'.join(r[z] for z in ('instrument','band','input','object'))
            recon.setdefault(key,[]).append(dict(m=r['method'],v=packed(y),ok=int(r['joint']),fail=r['failed'],peak=float(r['peak']),
                rel=float(r['fine_rel']),iou=float(r['fine_iou']),h1=float(r['H1']),h2=float(r['H2'])))
    assert len(recon)==300 and sum(map(len,recon.values()))==1536
    data=dict(orig=orig,recon=recon,rgb=[to_hex(cmap(i/255)) for i in range(256)])
    (D/'volume.html').write_text((D/'volume.in').read_text().replace('___DATA___',json.dumps(data,separators=(',',':'))))
def archive():
    figs=sorted((D/'figures').glob('*.pdf'))
    tabs=sorted((D/'tables').glob('*.csv'))
    text='<h1>复核数据与矢量图</h1><p>原文的表格只摘录关键对照。此处提供每件、每批和全部失败记录。点击 PDF 可查看矢量图，图册第 1–6 页为 II 带，第 7–12 页为 III 带。</p>'
    text+=f'<p><a href="{LINK}">完整数据与源码</a>　·　<a href="observations.csv">840 个观测视图</a>　·　<a href="tables/summary_all.csv">256 行方法汇总</a>　·　<a href="tables/cost_totals.csv">实测费用</a></p>'
    text+='<p><input id="filter" type="search" autocomplete="off" aria-label="筛选文件" placeholder="按文件名筛选，例如 H_results、phase、solver 或 strip"></p>'
    def section(title,items):
        return '<h3>'+title+'</h3><div class="list">'+''.join(f'<a href="{p.relative_to(D)}">{html.escape(p.name)}</a>' for p in items)+'</div>'
    text+='<h2>矢量图</h2>'
    for s,ii in [('方程与恒等式',[1]),('数值与配对对照',[3,4,5,6,7,8,9,12]),('离散边界与失败',[2,10,11,13])]:
        text+=section(s,[p for p in figs if p.stem[:2].isdigit() and int(p.stem[:2]) in ii])
    text+=section('逐件图册，含所有未达标的结果',[p for p in figs if p.name.startswith('atlas_')])
    groups=[[],[],[],[],[],[],[]]
    for f in tabs:
        k=f.stem.lower()
        j=0 if any(a in k for a in ['identity','equations','math_','checks','validation','stencil','subdivision','phase_identity','strip_replay','strip_cubes']) else 1 if any(a in k for a in ['cost','timing','work','_time','_elapsed','wall_forward']) else 2 if any(a in k for a in ['failures','_changes','_limits','_flips','intervals','paths']) else 3 if any(a in k for a in ['directions','start_and_end','initial','peak_selection']) else 4 if any(a in k for a in ['summary','results','_paired','_pairs']) else 5 if any(a in k for a in ['mesh','_convergence','solver_']) else 6
        groups[j].append(f)
    text+='<h2>数据表</h2>'
    for s,files in zip(['数学与方程核对','时间、内存与装配','失效与判定翻转','初值方向与选峰','逐件结果和方法比较','网格与求解器差异','观测、频率与装置'],groups):text+=section(s,files)
    text+='''<script>document.getElementById('filter').oninput=e=>{let s=e.target.value.toLowerCase();for(let a of document.querySelectorAll('.list a'))a.hidden=!a.textContent.toLowerCase().includes(s)}</script>'''
    render('archive.html','数据与矢量图',text,'build_site.py')
if __name__=='__main__':
    for task in sys.argv[1:] or [*titles,'archive','volume']:
        if task in titles:document(task)
        else:globals()[task]()
