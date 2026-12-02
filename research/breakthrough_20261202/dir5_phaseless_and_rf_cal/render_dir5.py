"""Render the Dir5 report in the existing GitHub Pages research directory."""
from pathlib import Path
import html
import re

import markdown


HERE = Path(__file__).resolve().parent
PAGES = {
    "REPORT_DIR5_ZH.md": ("index.html", "研究报告"),
    "THEORY_PHASELESS_RF_ZH.md": ("theory.html", "理论"),
    "PROTOCOL_ZH.md": ("protocol.html", "观测协议"),
    "SOLVER_PROTOCOL_ZH.md": ("solver.html", "反演合同"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "SCIENTIFIC_DECISION_ZH.md": ("decision.html", "独立裁决"),
    "CHAT_HANDOFF.md": ("handoff.html", "交接"),
    "measured/FRESNEL_REPORT_ZH.md": ("measured/index.html", "Fresnel 成绩单"),
}
MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$([^\n$]+?)\$(?!\$)", re.S)
CODE = re.compile(r"(^[~\x60]{3}.*?^[~\x60]{3}[ \t]*$)", re.M | re.S)
STYLES = """
:root{font-family:system-ui,"PingFang SC",sans-serif;color:#192a3a;background:#f7f8fa;line-height:1.73}
*{box-sizing:border-box}body{margin:0}main,header,footer{width:min(100% - 36px,1150px);margin:auto}
header{padding:20px 0 15px;border-bottom:1px solid #d7e0e8;font-size:14px}
nav{display:flex;flex-wrap:wrap;gap:8px 18px;margin-top:8px}a{color:#205780;text-underline-offset:.2em}
a[aria-current]{color:#172933;font-weight:700}main{padding:25px 0 37px}p,li{max-width:95ch}
h1,h2,h3{line-height:1.24;margin:1.1em 0 .53em}h1{font-size:clamp(29px,4.4vw,44px);margin:.23em 0 .5em}
h2{border-top:1px solid #d7e0e8;padding-top:20px;margin-top:37px}.table{overflow:auto;margin:18px 0}
table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}
th,td{padding:8px 9px;border:1px solid #d7e0e8;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}th{background:#e6eef4}
img{max-width:100%;height:auto;border:1px solid #d7e0e8;background:#fff}code,pre{font-family:ui-monospace,monospace}
code{font-size:.9em}pre{padding:12px 14px;background:#e9f0f5;overflow:auto}blockquote{border-left:4px solid #75a2b5;padding-left:14px}
footer{font-size:13px;padding:15px 0 30px;border-top:1px solid #d7e0e8}mjx-container[display="true"]{overflow:auto}
"""


def render_body(source):
    protected = []

    def replace_math(match):
        tex = next(text for text in match.groups() if text is not None)
        display = match.group(1) is not None or match.group(2) is not None
        token = f"DIRFIVEMATH{len(protected)}TOKEN"
        expression = (r"\[", r"\]") if display else (r"\(", r"\)")
        protected.append((token, expression[0] + html.escape(tex) + expression[1]))
        return token

    parts = CODE.split(source)
    parts[::2] = [MATH.sub(replace_math, part) for part in parts[::2]]
    document = markdown.markdown("".join(parts), extensions=("tables", "fenced_code", "sane_lists"))
    for token, contents in protected:
        document = document.replace(token, contents)
    for name, (path, _) in PAGES.items():
        document = document.replace(f'href="{name}"', f'href="{path}"')
    return document.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")


def main():
    for name, (page, label) in PAGES.items():
        source = (HERE / name).read_text(encoding="utf-8")
        title = html.escape(source.splitlines()[0].removeprefix("# "))
        prefix = "../" if "/" in page else ""
        nav = []
        for path, caption in PAGES.values():
            current = ' aria-current="page"' if path == page else ""
            nav.append(f'<a href="{prefix}{path}"{current}>{caption}</a>')
        html_page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Dir5</title><style>{STYLES}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body><header><a href="{prefix}../../experiment_handbook/">Maxwell 逆散射实验手册</a>
<nav aria-label="Dir5 报告导航">{''.join(nav)}</nav></header>
<main>{render_body(source)}</main><footer><a href="{Path(name).name}">Markdown 原文</a> · {label}</footer></body></html>
"""
        (HERE / page).write_text(html_page, encoding="utf-8")


if __name__ == "__main__":
    main()
