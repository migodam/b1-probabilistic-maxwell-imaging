"""Render the Chinese notes into the existing research website."""

from html import escape
from pathlib import Path
import re

from latex2mathml.converter import convert
import markdown


HERE = Path(__file__).resolve().parent
PAGES = {
    "GATE0_GATE1_REPORT_ZH.md": ("index.html", "报告"),
    "ASTRA_VERDICT_ZH.md": ("verdict.html", "裁决"),
    "THEORY_VE_NULLING_ZH.md": ("theory.html", "理论"),
    "FROZEN_GATE_ZH.md": ("protocol.html", "门控"),
    "GATE1_CONTRACT_ZH.md": ("inverse.html", "反演合同"),
    "INPUT_AUDIT_ZH.md": ("inputs.html", "观测"),
    "GATE1_MULTIBAND_ZH.md": ("multiband.html", "五频"),
    "GATE1_FRESNEL_ZH.md": ("fresnel.html", "Fresnel"),
    "NEON_REVIEW_ZH.md": ("neon.html", "Neon 复核"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "CHAT_HANDOFF_ZH.md": ("handoff.html", "交接"),
}
FENCE = "`"
MATH = re.compile(
    rf"(?P<code>{FENCE * 3}[\s\S]+?{FENCE * 3}|{FENCE}[^{FENCE}\n]+{FENCE})|"
    r"(?P<block>\$\$[\s\S]+?\$\$)|(?P<inline>(?<!\\)\$[^\n$]+\$)"
)

STYLE = """
:root{color-scheme:light;--ink:#25354a;--line:#dbe2eb;--accent:#135e8c;--paper:#f4f7fb}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:17px/1.74 system-ui,"PingFang SC","Noto Sans CJK SC",sans-serif}
header{background:var(--paper);border-bottom:1px solid var(--line)}
nav,main,footer{width:min(1100px,calc(100% - 2.5rem));margin-inline:auto}main{padding:2.6rem 0}
nav{display:flex;gap:.3rem 1.45rem;flex-wrap:wrap;padding:.9rem 0}a{color:var(--accent);text-underline-offset:.19em}
nav [aria-current]{font-weight:720;text-decoration-thickness:2px}h1,h2,h3{line-height:1.27}h1{font-size:clamp(2rem,4.9vw,3.05rem);margin:0 0 .82em}h2{margin:2em 0 .65em}
p,li{max-width:84ch}li{margin:.36rem 0}img{display:block;width:100%;height:auto;border:1px solid var(--line);background:#fff}
.wide{overflow-x:auto;margin:1.25rem 0}figure{margin:1.6rem 0}figcaption{font-size:.9rem;margin:.6rem 0;color:#405269}
table{width:100%;border-collapse:collapse;font-size:.88rem;font-variant-numeric:tabular-nums}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:.55rem .64rem}th{background:var(--paper)}
tr:nth-child(even) td{background:#fafbfd}pre{background:var(--paper);padding:1rem;overflow:auto}
code{font-size:.89em;font-family:ui-monospace,monospace}math[display=block]{margin-block:1rem;overflow:auto}
footer{padding:1rem 0 2.8rem;border-top:1px solid var(--line)}
@media(max-width:640px){body{font-size:16px}main{padding:1.7rem 0}td,th{padding:.46rem}nav{gap:.25rem 1.05rem}}
"""


def markdown_html(source):
    formulas = []

    def replace(match):
        if match["code"]:
            return match[0]
        block = bool(match["block"])
        token = f"HOSTMATHTOKEN{len(formulas):03d}END"
        span = 2 if block else 1
        formula = convert(match[0][span:-span].strip(), display="block" if block else "inline")
        formulas.append((f"<p>{token}</p>" if block else token, formula))
        return f"\n\n{token}\n\n" if block else token

    html = markdown.markdown(MATH.sub(replace, source), extensions=["tables", "fenced_code"])
    for token, formula in formulas:
        html = html.replace(token, formula)
    for md, (page, _) in PAGES.items():
        html = html.replace(f'href="{md}', f'href="{page}')
    base = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/"
    html = html.replace('href="../../../research/', f'href="{base}')
    html = html.replace('href="../../operator_fixedpoint_isp_20261202/',
                        f'href="{base}operator_fixedpoint_isp_20261202/')
    return html.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")


def render():
    for name, (page, section) in PAGES.items():
        links = []
        for href, title in PAGES.values():
            active = ' aria-current="page"' if href == page else ""
            links.append(f'<a href="{href}"{active}>{escape(title)}</a>')
        nav = " ".join(links)
        content = markdown_html((HERE / name).read_text(encoding="utf-8"))
        doc = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(section)} · VE-Host-Nulling</title><style>{STYLE}</style>
<body><header><nav aria-label="研究章节">{nav}</nav></header>
<main>{content}</main>
<footer><a href="../experiment_handbook/">Maxwell 逆散射实验手册</a></footer></body></html>
"""
        (HERE / page).write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    render()
