"""Build the navigation for the linked Paper B reports using the parent site's style."""
from pathlib import Path
import sys, re, posixpath
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'tap_tcm_hardware_codesign_flagship_20261213'))
import render as site
site.HERE=p
site.TAG='paper-b-pltcm-robust-20261213'
site.LINKS.update({'REVIEW_ZH.md':'review.html','OBSERVATION_ZH.md':'observation.html',
    'JOINT_ZH.md':'joint.html','TRANSFER_ZH.md':'transfer.html','PROJECTION_ZH.md':'index.html','PAIRS_ZH.md':'index.html','MATCH_ZH.md':'match.html','CHECKPOINT_ZH.md':'checkpoint.html'})
site.TABS={'index.html':'研究结果','review.html':'点评整理','theory.html':'推导','bounds/index.html':'跨腔证书','pairs/index.html':'材料对','projection/index.html':'公差校正','explore.html':'逐件看图','handoff.html':'复算'}
site.CSS+="""
main{max-width:1100px}
h1{max-width:28ch}
nav strong{font-size:.84rem} nav{column-gap:1.1rem}
.scroll{margin:1.4rem 0}
th,td{max-width:37ch;white-space:normal;min-width:5.5em}
td:nth-child(1),th:nth-child(1){min-width:7.5em}
table tr td p{margin:.2em 0}
td:has(code){min-width:10em}
blockquote{margin:1.7em 0 2em;padding:.4em 1.15em;border-left:4px solid #00786a;background:#edf6f4}
"""
for m in sorted(p.rglob('*.md')):
    if m.name not in site.LINKS:continue
    site.render(m)
    page=m.with_name(site.LINKS[m.name]);s=page.read_text().replace('PILLAR 2','PAPER B')
    up='../'*(len(m.relative_to(p).parts)-1)
    s=s.replace(site.REPO+'/tree/'+site.TAG+'/research/'+p.name+'/../tap_tcm_hardware_codesign_flagship_20261213',up+'../tap_tcm_hardware_codesign_flagship_20261213/')
    def rewrite(match):
        target=match.group(1)
        if '://' in target or target.startswith('#'):return match[0]
        if target.endswith(('.py','.sh','.cpp')):
            real=posixpath.normpath(posixpath.join('research',p.name,m.relative_to(p).parent.as_posix(),target))
            return 'href="'+site.REPO+'/blob/'+site.TAG+'/'+real+'"'
        return match[0]
    s=re.sub('href="([^"]+)"',rewrite,s)
    page.write_text(s)
    print(page.relative_to(p))
