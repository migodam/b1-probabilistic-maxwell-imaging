"""Render the study in the existing Inv_SLAM research site."""
from html import escape
from pathlib import Path
import re
import sys

import markdown
from latex2mathml.converter import convert

PAGES={
    "GATE0_GATE1_REPORT_ZH.md":("index.html","主报告"),
    "THEORY_CAYLEY_FIXEDPOINT_ZH.md":("theory.html","理论"),
    "ASTRA_VERDICT_ZH.md":("verdict.html","裁决"),
    "GATE1_CASE_TABLE_ZH.md":("cases.html","逐案"),
    "GALLERY_ZH.md":("gallery.html","图册"),
    "EXPERIMENT_CONTRACT_ZH.md":("protocol.html","合同"),
    "NEON_AUDIT_ZH.md":("neon.html","Neon"),
    "REPRODUCE_ZH.md":("reproduce.html","复现"),
    "CHAT_HANDOFF_ZH.md":("handoff.html","交接"),
}
q=chr(96)
MATH=re.compile(rf"(?P<code>{q*3}[\s\S]+?{q*3}|~~~[\s\S]+?~~~|{q}[^{q}\n]+{q})|"
               r"(?P<block>\$\$[\s\S]+?\$\$)|(?P<inline>(?<!\\)\$[^\n$]+\$)")
STYLE="""
:root{color-scheme:light;--ink:#1e3349;--line:#dce4ed;--accent:#145b87;--paper:#f3f7fb}
*{box-sizing:border-box}body{margin:0;background:white;color:var(--ink);font:17px/1.75 system-ui,"PingFang SC",sans-serif}
header{background:var(--paper);border-bottom:1px solid var(--line)}nav,main,footer{width:min(1080px,calc(100% - 2.5rem));margin-inline:auto}
main{padding:2.4rem 0}nav{display:flex;gap:.35rem 1.35rem;flex-wrap:wrap;padding:.85rem 0}a{color:var(--accent);text-underline-offset:.2em}
nav [aria-current]{font-weight:700}h1,h2,h3{line-height:1.28}h1{font-size:clamp(1.9rem,4.6vw,2.9rem);margin:0 0 .75em}h2{margin:1.7em 0 .62em}
p,li{max-width:92ch}li{margin:.3rem 0}img{display:block;width:100%;height:auto;border:1px solid var(--line)}.wide{overflow-x:auto;margin:1.2rem 0}
table{width:100%;border-collapse:collapse;font-size:.88rem;font-variant-numeric:tabular-nums}td,th{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:.5rem}
th,pre{background:var(--paper)}pre{padding:1rem;overflow:auto}code{font-size:.88em}math[display=block]{margin:.9rem 0;overflow:auto}
footer{padding:1rem 0 2.5rem;border-top:1px solid var(--line)}@media(max-width:640px){body{font-size:16px}main{padding:1.5rem 0}nav{gap:.22rem .8rem}}
"""


def to_html(source):
    formulas=[]
    def replace(m):
        if m["code"]:
            return m[0]
        block=bool(m["block"])
        border=2 if block else 1
        formula=m[0][border:-border].strip()
        token=f"FIXEDPOINTMATH{len(formulas)}END"
        try:
            rendered=convert(formula,display="block" if block else "inline")
        except Exception:
            rendered=f'<code>{escape(formula)}</code>'
        formulas.append((f"<p>{token}</p>" if block else token,rendered))
        return f"\n\n{token}\n\n" if block else token
    html=markdown.markdown(MATH.sub(replace,source),extensions=["tables","fenced_code"])
    for token,formula in formulas:
        html=html.replace(token,formula)
    for md,(page,_) in PAGES.items():
        html=html.replace(f'href="{md}',f'href="{page}')
    return html.replace("<table>",'<div class="wide"><table>').replace("</table>","</table></div>")


def main(folder):
    for file,(page,label) in PAGES.items():
        links=[]
        for href,link_label in PAGES.values():
            state=' aria-current="page"' if href==page else ""
            links.append(f'<a href="{href}"{state}>{escape(link_label)}</a>')
        nav=" ".join(links)
        html=to_html((folder/file).read_text(encoding="utf-8"))
        (folder/page).write_text(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(label)} · Maxwell 逆散射的 Cayley 波</title><style>{STYLE}</style></head>
<body><header><nav aria-label="研究章节">{nav}</nav></header><main>{html}</main>
<footer><a href="../experiment_handbook/">Maxwell 逆散射实验手册</a> · <a href="https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/operator-fixedpoint-isp-20261202">复现资料包</a></footer></body></html>
""",encoding="utf-8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
