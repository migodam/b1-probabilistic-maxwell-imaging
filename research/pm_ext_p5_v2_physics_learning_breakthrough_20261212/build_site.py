"""Reader-first HTML from the same Markdown reports. Resolve nested study paths."""
from pathlib import Path
import html,re,posixpath
import markdown
HERE=Path(__file__).resolve().parent
PAGES={
 'REPORT_ZH.md':('index.html','结论与实测'),
 'THEORY_ZH.md':('theory.html','公式与证明'),
 'native/CALIBRATION_ZH.md':('native/calibration.html','5+1 的必要条件'),
 'native/REPORT_ZH.md':('native/index.html','全域细网'),
 'native/THEORY_ZH.md':('native/theory.html','细网物理'),
 'native/INFORMATION_ZH.md':('native/information.html','信息上限'),
 'native/HANDOFF_ZH.md':('native/handoff.html','细网复算'),
 'native/TABLES_ZH.md':('native/tables.html','逐件结果'),
 'native/STUDY_ZH.md':('native/protocol.html','试验约定'),
 'native/radiation/REPORT_ZH.md':('native/radiation/index.html','可解性证明'),
 'native/fresnel_margin/REPORT_ZH.md':('native/fresnel_margin/index.html','实物误差边界'),
 'phase_prior/REPORT_ZH.md':('phase_prior/index.html','重叠先验'),
 'phase_prior/PROTOCOL_ZH.md':('phase_prior/protocol.html','先验约定'),
 'offset_panel/DESIGN_ZH.md':('offset_panel/index.html','跨块确认组'),
 'offset_panel/PROTOCOL_ZH.md':('offset_panel/protocol.html','造波约定'),
 'cavity_response/REPORT_ZH.md':('cavity_response/index.html','闭腔比较'),
 'cavity_response/THEORY_ZH.md':('cavity_response/theory.html','闭腔推导'),
 'cavity_response/TABLES_ZH.md':('cavity_response/tables.html','闭腔逐件'),
 'cavity_response/HANDOFF_ZH.md':('cavity_response/handoff.html','闭腔复算'),
 'cavity_response/FREEZE_ZH.md':('cavity_response/protocol.html','冻结记录'),
 'cavity_response/PLAN_ZH.md':('cavity_response/plan.html','先验假设'),
 'refinement/REPORT_ZH.md':('refinement/index.html','子格盲测'),
 'refinement/THEORY_ZH.md':('refinement/theory.html','细化推导'),
 'refinement/HANDOFF_ZH.md':('refinement/handoff.html','细化复算'),
 'refinement/STUDY_ZH.md':('refinement/protocol.html','试验前约定'),
 'refinement/TABLES_ZH.md':('refinement/tables.html','细化逐件分数'),
 'cell/REPORT_ZH.md':('cell/index.html','子格网络'),
 'cell/THEORY_ZH.md':('cell/theory.html','网络导数'),
 'confirmation/DESIGN_ZH.md':('confirmation/index.html','确认组造波'),
 'confirmation/PROTOCOL_ZH.md':('confirmation/protocol.html','独立几何'),
 'cavity_refine/REPORT_ZH.md':('cavity_refine/index.html','闭腔细化'),
 'cavity_refine/TABLES_ZH.md':('cavity_refine/tables.html','闭腔细化分数'),
 'cavity_refine/FREEZE_ZH.md':('cavity_refine/protocol.html','四臂合同'),
 'cavity_refine/METHODS_ZH.md':('cavity_refine/methods.html','闭腔复算'),
 'cavity_refine/DEV_CONTRACT_ZH.md':('cavity_refine/development.html','闭腔开发'),
 'cavity_refine/PLAN_ZH.md':('cavity_refine/claim.html','物理主张'),
 'cavity_refine/direct/REPORT_ZH.md':('cavity_refine/direct/index.html','闭腔强起点'),
 'cavity_refine/direct/FREEZE_ZH.md':('cavity_refine/direct/protocol.html','强起点合同'),
 'cavity_refine/direct/TABLES_ZH.md':('cavity_refine/direct/tables.html','强起点分数'),
 'fresnel_strict/REPORT_ZH.md':('fresnel_strict/index.html','实测复演'),
 'fresnel_strict/FREEZE_ZH.md':('fresnel_strict/protocol.html','三臂合同'),
 'fresnel_strict/HANDOFF_ZH.md':('fresnel_strict/handoff.html','实测复算'),
 'fresnel_strict/THEORY_ZH.md':('fresnel_strict/theory.html','实测公式'),
 'LOOPS_ZH.md':('development.html','开发轨迹'),
 'FREEZE_ZH.md':('protocol.html','冻结方案'),
 'data/DESIGN_ZH.md':('data/design.html','独立造波'),
 'TABLES_ZH.md':('tables.html','逐件结果'),
 'fresnel/REPORT_ZH.md':('fresnel/index.html','实测细节'),
 'fresnel/FREEZE_ZH.md':('fresnel/protocol.html','实测合同'),
 'fresnel/HANDOFF_ZH.md':('fresnel/reproduce.html','实测复算'),
 'fresnel/THEORY_ZH.md':('fresnel/theory.html','实测公式'),
 'cavity/REPORT_ZH.md':('cavity/index.html','闭腔'),
 'cavity/TABLES_ZH.md':('cavity/tables.html','闭腔分数'),
 'cavity/FREEZE_ZH.md':('cavity/protocol.html','闭腔合同'),
 'cavity/METHODS_ZH.md':('cavity/methods.html','闭腔复算'),
 'HANDOFF_ZH.md':('handoff.html','复现与数据')}
STYLE="""
:root{--ink:#172e43;--m:#4d6577;--link:#05675f;--rule:#dbe3e8;--wash:#f2f6f7}
*{box-sizing:border-box}body{margin:0;background:var(--wash);color:var(--ink);font:16px/1.8 system-ui,-apple-system,'PingFang SC',sans-serif}
header,article,footer{margin:auto;width:min(1140px,100%);padding:18px clamp(18px,4vw,54px)}header{padding-bottom:10px}
nav{display:flex;gap:4px 21px;flex-wrap:wrap;line-height:1.8;margin:10px 0 0}a{color:var(--link);text-underline-offset:.23em}
nav a{font-size:14px;text-decoration:none;padding:4px 0;border-bottom:2px solid transparent}nav a:hover,nav a[aria-current]{border-color:#00877c}
header b{letter-spacing:.13em;font-size:.8rem}article{background:white;padding-top:32px;padding-bottom:48px}
h1,h2,h3{line-height:1.33;text-wrap:balance}h1{font-size:clamp(1.75rem,4vw,2.6rem);margin:0 0 1.3rem;max-width:30ch;letter-spacing:-.035em}
h2{font-size:1.4rem;margin:2rem 0 1rem;border-top:1px solid var(--rule);padding-top:1.2rem}h3{font-size:1.15rem;margin-top:1.65rem}
p,ul,ol{max-width:91ch;overflow-wrap:anywhere}p strong{color:#0c544f}li{margin-bottom:.35em}
pre,code{font:.9em/1.65 ui-monospace,Menlo,monospace;background:var(--wash)}pre{padding:1em}pre code{font-size:inherit}img{height:auto;max-width:100%;display:block;margin:1.3rem auto}
.scroll,pre,mjx-container[display]{overflow-x:auto;max-width:100%}.scroll{margin:1rem 0}table{border-collapse:collapse;font-size:.93em;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:.54em .69em;text-align:right;border-bottom:1px solid var(--rule);min-width:5em}th{background:#eef5f5;color:#305563}td:first-child,th:first-child{text-align:left;white-space:nowrap}tr:hover td{background:#f6f9fb}
footer{font-size:.84em;color:var(--m)}blockquote{margin:1.2em 0;border-left:3px solid #07847d;background:#f0f7f6;padding:2px 15px}
@media(max-width:650px){body{font-size:15px}nav{gap:2px 15px}td,th{min-width:4.7em}li{overflow-wrap:anywhere}}
"""
def render():
    available={k:v for k,v in PAGES.items() if (HERE/k).is_file()}
    for name,(page,title) in available.items():
        doc=(HERE/name).read_text()
        maths={}
        def protect(m):
            key='P5MATH%05dEND'%len(maths)
            maths[key]=html.escape(m[0],quote=False)
            return key
        doc=re.sub(r'\\\[[\s\S]*?\\\]|\\\([^\n]*?\\\)',protect,doc)
        body=markdown.markdown(doc,extensions=['tables','fenced_code','toc','sane_lists'])
        for k,v in maths.items():body=body.replace(k,v)
        parent=posixpath.dirname(page) or '.'
        def rel(p):return posixpath.relpath(p,parent)
        def link(m):
            raw=m[1]
            if ':' in raw or raw.startswith('#'):return m[0]
            key=posixpath.normpath(posixpath.join(parent,raw))
            if key in available:return f'href="{rel(PAGES[key][0])}"'
            if key.startswith('../') and not key.endswith('.html'):
                return 'href="https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/'+posixpath.normpath(posixpath.join('research',HERE.name,key))+'"'
            return m[0]
        body=re.sub(r'href="([^"]+)"',link,body)
        body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
        if parent in ('native','native/radiation','native/fresnel_margin','phase_prior','offset_panel','cavity_response'):
            menus=['native/REPORT_ZH.md','native/TABLES_ZH.md','native/THEORY_ZH.md','native/CALIBRATION_ZH.md','native/INFORMATION_ZH.md','native/radiation/REPORT_ZH.md','phase_prior/REPORT_ZH.md','offset_panel/DESIGN_ZH.md','cavity_response/REPORT_ZH.md','native/fresnel_margin/REPORT_ZH.md','native/HANDOFF_ZH.md']
            menus+=[k for k in available if posixpath.dirname(k)==parent and k not in menus]
            links=[available[k] for k in menus if k in available]
            links.insert(1,('native/gallery.html','逐码复波'))
            links.insert(2,('native/frontier.html','三轴比较'))
            links+=[('refinement/index.html','守恒细化'),('index.html','研究总览')]
        elif parent in ('refinement','cell','confirmation','cavity_refine','cavity_refine/direct','fresnel_strict'):
            menus=['refinement/REPORT_ZH.md','refinement/TABLES_ZH.md','refinement/THEORY_ZH.md',
                   'cell/REPORT_ZH.md','confirmation/DESIGN_ZH.md','cavity_refine/REPORT_ZH.md','cavity_refine/direct/REPORT_ZH.md',
                   'fresnel_strict/REPORT_ZH.md','refinement/HANDOFF_ZH.md']
            menus+=[k for k in available if posixpath.dirname(k)==parent and k not in menus]
            links=[available[k] for k in menus if k in available]
            links.insert(1,('refinement/atlas.html','细化切面与盲波'))
            links.insert(2,('refinement/frontier.html','细化三轴比较'))
            links.append(('index.html','回到原实验'))
        else:
            links=[v for k,v in available.items() if '/' not in k or k in ('refinement/REPORT_ZH.md','cavity/REPORT_ZH.md','fresnel/REPORT_ZH.md') or posixpath.dirname(k)==parent]
            links.insert(1,('atlas.html','三维切面'))
            links.insert(2,('frontier.html','三轴比较'))
        if not any(p=='native/index.html' for p,t in links) and 'native/REPORT_ZH.md' in available:
            links.insert(1,available['native/REPORT_ZH.md'])
        nav=''.join('<a href="'+rel(p)+'"'+(' aria-current="page"' if page==p else '')+'>'+t+'</a>' for p,t in links)
        eq='<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>' if maths else ''
        txt=f"""<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 24 24%27%3E%3Crect x=%271%27 y=%271%27 width=%2722%27 height=%2722%27 rx=%275%27 fill=%27%2305675f%27/%3E%3Cpath d=%27M3 12 Q7 1 12 12 T21 12%27 stroke=%27white%27 stroke-width=%272%27 fill=%27none%27/%3E%3C/svg%3E"><title>{title} · 三维 Port–Maxwell P5-v2</title>
<style>{STYLE}</style>{eq}</head><body>
<header><b>INV_SLAM　/　PORT–MAXWELL　/　P5-v2</b><nav aria-label="研究导航">{nav}</nav></header>
<article>{body}</article><footer><a href="{rel('../experiment_handbook/index.html')}">Maxwell 实验手册</a>　·　2026-12-12　·　<a href="{rel(name)}">Markdown 原文</a></footer></body></html>"""
        (HERE/page).write_text(txt)
if __name__=='__main__':render()
