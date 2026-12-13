"""Render the Chinese report as a standalone, linked HTML page."""

from pathlib import Path

import markdown


HERE = Path(__file__).resolve().parent
CSS = """
:root{color-scheme:light;--ink:#172439;--blue:#215f93;--muted:#526277;--rule:#dce4eb;--pale:#f2f7fa}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:16px/1.73 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
main{max-width:1150px;margin:auto;padding:2.4rem 1.3rem 4rem}h1,h2,h3{line-height:1.32}
h1{font-size:clamp(1.7rem,5vw,2.65rem)}h2{margin-top:2.2rem;border-top:1px solid var(--rule);padding-top:1rem}
a{color:var(--blue);text-underline-offset:.15em}p{margin:.65rem 0 1rem}li{margin:.32rem 0}
.table-wrap{overflow:auto;margin:.8rem 0 1.3rem;border:1px solid var(--rule);border-radius:5px}
table{border-collapse:collapse;width:100%;min-width:670px;font-size:.875rem;line-height:1.45}
th,td{text-align:left;padding:.54rem .6rem;border-bottom:1px solid var(--rule);vertical-align:top}
th{background:#e8f1f7}tbody tr:nth-child(even){background:#f7f9fb}tr:last-child td{border-bottom:0}
code{font: .86em/1.55 ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--pale);padding:.08em .25em}
pre{overflow:auto;background:var(--pale);padding:.9rem}pre code{padding:0}
img{max-width:100%;height:auto;display:block;margin:1rem auto}
@media(max-width:700px){main{padding-top:1.35rem}table{font-size:.82rem}}
@media print{main{max-width:none;padding:0}table{min-width:0;font-size:8pt}.table-wrap{overflow:visible}img,tr{break-inside:avoid}}
"""


def render(source, output, title):
    text = (HERE / source).read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["fenced_code", "tables"])
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    body = body.replace('href="REPRODUCE.md"', 'href="reproduce.html"')
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}</style>
</head><body><main>{body}</main></body></html>
"""
    (HERE / output).write_text(document, encoding="utf-8")


if __name__ == "__main__":
    render("REPORT_ZH.md", "index.html", "Fresnel 3D 公平基线复跑")
    render("REPRODUCE.md", "reproduce.html", "Fresnel 3D 复现")
