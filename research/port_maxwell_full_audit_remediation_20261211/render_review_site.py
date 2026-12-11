"""Build the standalone HTML report and link each published figure to its PDF."""

from html import escape
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
DEPS = HERE.parents[1] / ".artifacts" / HERE.name / "site_deps"
sys.path.insert(0, str(DEPS))

import markdown


PAGES = {
    "REPORT_ZH.md": ("index.html", "报告"),
    "AUDIT_FINDINGS_ZH.md": ("audit.html", "逐项审计"),
    "HANDOFF_ZH.md": ("handoff.html", "交接与复现"),
    "REVIEW_ZH.md": ("review.html", "独立审读"),
    "A_PCB_ZH.md": ("pcb.html", "PCB 旁路"),
    "B_REGIME3_ZH.md": ("regime3.html", "宽带校准"),
    "D_FRESNEL_ZH.md": ("fresnel.html", "Fresnel 实测"),
    "d_fresnel_tables_en.md": ("fresnel_tables.html", "Fresnel Tables"),
}
NAV = (
    ("index.html", "报告"), ("audit.html", "逐项审计"), ("pcb.html", "PCB 旁路"),
    ("regime3.html", "Regime III"), ("fresnel.html", "Fresnel 实测"),
    ("figures.html", "配图"), ("review.html", "独立审读"), ("handoff.html", "交接与复现"),
)
TITLES = {
    "a_empty_drift": "Empty-cavity drift and material confounding",
    "a_legacy_replay": "Two-port benchmark replay",
    "c_array_scaling": "Array scaling with finite switches",
    "c_c2_error_decomposition": "Four-port broadband error decomposition",
    "d_fresnel_masks": "Fresnel acquisition masks",
    "d_fresnel_heldout_comparison": "Fresnel held-out field prediction",
    "e_closed75_anchor_averaging": "Closed-cavity background averaging",
    "f_rank_and_echo_corrected": "Detectable rank and cavity echo",
}
STYLE = """
:root{color-scheme:light;--ink:#162637;--muted:#4e6476;--rule:#dce6ee;--accent:#075b92;--panel:#f4f8fb}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:16px/1.73 -apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif}
header{background:#f6f9fc;border-bottom:1px solid var(--rule)}nav{max-width:1120px;padding:.7rem 1.15rem;margin:auto;display:flex;flex-wrap:wrap;gap:.24rem .65rem}
nav a{display:inline-block;padding:.24rem .48rem;text-decoration:none;border-radius:.25rem;color:#29475f;font-size:.91rem}nav a[aria-current]{background:#daeaf5;color:#06446a;font-weight:650}
main{max-width:1070px;margin:auto;padding:2.3rem 1.3rem 4.5rem}h1,h2,h3{line-height:1.29;letter-spacing:.01em}h1{font-size:clamp(1.7rem,4.5vw,2.5rem);margin:.3rem 0 .9rem}h2{font-size:1.42rem;margin:2.1rem 0 .75rem;border-top:1px solid var(--rule);padding:1.1rem 0 0}h3{font-size:1.14rem;margin:1.45rem 0 .5rem}p{margin:.7rem 0 1rem}a{color:var(--accent);text-underline-offset:.15em}a:focus-visible{outline:2px solid #b45309;outline-offset:3px}strong{color:#142b41}li{margin:.35rem 0}
.scroll-table{max-width:100%;overflow-x:auto;margin:1rem 0 1.6rem;border:1px solid var(--rule);border-radius:.3rem}table{width:100%;border-collapse:collapse;font-size:.92rem;line-height:1.5}td,th{text-align:left;padding:.62rem .68rem;border-bottom:1px solid var(--rule);vertical-align:top}th{background:#eaf2f8;font-weight:650}tr:last-of-type td{border-bottom:0}tbody tr:nth-child(even){background:#f6f9fc}
code{font: .86em/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;background:#eef4f8;padding:.1em .24em;border-radius:.2rem;overflow-wrap:anywhere}pre{overflow:auto;padding:1rem;border-radius:.3rem;background:#f2f6fa}pre code{padding:0;overflow-wrap:normal}
.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.2rem}figure{margin:0;border:1px solid var(--rule);background:#fff;border-radius:.42rem;overflow:hidden}figure a{display:block;padding:.8rem;text-decoration:none}figure img{display:block;width:100%;max-height:490px;object-fit:contain}figcaption{border-top:1px solid var(--rule);padding:.55rem .85rem;font-weight:600;line-height:1.4}.assets{display:flex;flex-wrap:wrap;gap:1rem;padding:0 .85rem .65rem;font-size:.87rem}.assets a{padding:0;text-decoration:underline}
@media(max-width:690px){main{padding-top:1.4rem}.gallery{grid-template-columns:1fr}table{min-width:35rem;font-size:.88rem}nav{gap:.15rem .2rem}}
@media print{header{display:none}main{max-width:none;padding:.4cm}table{font-size:8pt}tr,figure{break-inside:avoid}a{color:inherit}.scroll-table{overflow:visible}}
"""


def html_page(filename, label, body):
    links = []
    for path, title in NAV:
        active = ' aria-current="page"' if path == filename else ""
        links.append(f'<a href="{path}"{active}>{title}</a>')
    head = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<script>window.MathJax={tex:{inlineMath:[['$','$'],['\\\\(','\\\\)']]}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
"""
    title = escape(label + " · Port–Maxwell 实验复核")
    document = (head + f"<title>{title}</title><style>{STYLE}</style></head><body><header><nav>" + "".join(links)
                + "</nav></header><main>" + body + "</main></body></html>\n")
    (HERE / filename).write_text(document, encoding="utf-8")


def render_text():
    for source, (filename, label) in PAGES.items():
        raw = (HERE / source).read_text(encoding="utf-8")
        raw = re.sub(r"\\\(([^\n]+?)\\\)", r"$\1$", raw)
        html = markdown.markdown(raw, extensions=["tables", "fenced_code", "toc"])
        for entry, (path, _) in PAGES.items():
            html = html.replace(f'href="{entry}"', f'href="{path}"')
        html = html.replace("<table>", '<div class="scroll-table"><table>').replace("</table>", "</table></div>")
        html_page(filename, label, html)


def render_gallery():
    cards = []
    for pdf in sorted((HERE / "figures").glob("*.pdf")):
        png = pdf.with_suffix(".png")
        if not png.is_file():
            raise FileNotFoundError(f"Missing 600 dpi image for {pdf.name}")
        title = escape(TITLES.get(pdf.stem, pdf.stem[2:].replace("_", " ").capitalize()), quote=True)
        image_path, pdf_path = "figures/" + png.name, "figures/" + pdf.name
        cards.append(f'<figure><a href="{pdf_path}"><img loading="lazy" src="{image_path}" alt="{title}"></a>'
                     f'<figcaption>{title}</figcaption><div class="assets"><a href="{pdf_path}">PDF</a>'
                     f'<a href="{image_path}">600 dpi PNG</a></div></figure>')
    html_page("figures.html", "配图", "<h1>实验图与实物切片</h1><div class=\"gallery\">" + "".join(cards) + "</div>")


if __name__ == "__main__":
    render_text()
    render_gallery()
