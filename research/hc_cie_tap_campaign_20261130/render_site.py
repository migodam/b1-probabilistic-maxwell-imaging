"""Render the main report, math, reproduction, and handoff for the existing Pages site."""
from pathlib import Path
from urllib.parse import urlsplit
import html
import re

import markdown

HERE = Path(__file__).resolve().parent
PAGES = {
    "TAP_BENCHMARK_REPORT_ZH.md": ("index.html", "总报告"),
    "FROZEN_ZH.md": ("protocol.html", "冻结合同"),
    "INPUTS_ZH.md": ("inputs.html", "观测来源"),
    "ASTRA_DESIGN_ZH.md": ("design.html", "设计反证"),
    "ASTRA_REPAIR_THEORY_ZH.md": ("repair.html", "物理修复"),
    "ASTRA_SCALE_THEORY_ZH.md": ("scale.html", "大网格方程"),
    "ASTRA_GATE1_REVIEW_ZH.md": ("audit.html", "阶段一独立复核"),
    "ASTRA_STAGE2_REVIEW_ZH.md": ("net_review.html", "网络复核"),
    "STAGE2_FROZEN_ZH.md": ("net_protocol.html", "残差网络合同"),
    "GPU_KERNEL_ZH.md": ("numerics.html", "算子与数值"),
    "MATHEMATICS_ZH.md": ("mathematics.html", "公式"),
    "DECISION_ZH.md": ("decision.html", "投稿裁决"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "CHAT_HANDOFF.md": ("handoff.html", "交接"),
}
PUBLIC_REFERENCES = {
    "../../research/delegated/max_struct_r1/r13_worktree/research/research_max_struct_r13/METHODS_AND_ABLATIONS.md":
        "../research_max_struct_r13/METHODS_AND_ABLATIONS.md",
    "../../research/delegated/max_struct_r1/r12_worktree/research/research_max_struct_r12/src/field_current.py":
        "../research_max_struct_r12/src/field_current.py",
    "TASK_RESUME.md": "handoff.html",
}
MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$([^\n$]+?)\$(?!\$)", re.S)
CODE = re.compile(r"(^[~\x60]{3}.*?^[~\x60]{3}[ \t]*$)", re.M | re.S)
STYLESHEET = """
:root{font-family:system-ui,"PingFang SC",sans-serif;color:#172033;background:#f7f9fc;line-height:1.75}
*{box-sizing:border-box}body{margin:0}main,header,footer{width:min(100% - 38px,1140px);margin:auto}
header{padding:20px 0 16px;border-bottom:1px solid #dae1ec;font-size:14px}
nav{display:flex;flex-wrap:wrap;gap:10px 21px;margin-top:8px}
a{color:#145697;text-underline-offset:.23em}a[aria-current]{color:#172033;font-weight:675}
main{padding:26px 0 42px}main p,main li{max-width:88ch}
h1,h2,h3{line-height:1.28;margin:1.25em 0 .56em}h1{font-size:clamp(28px,4vw,44px);margin:.15em 0 .22em}
h2{border-top:1px solid #dae1ec;padding-top:21px;margin-top:38px}
.scroller{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:14px;background:#fff}
th,td{padding:7px 10px;border:1px solid #dae1ec;font-variant-numeric:tabular-nums;text-align:left}
th{background:#eef4fc}img{max-width:100%;height:auto;border:1px solid #dae1ec;background:#fff}
code,pre{font-family:ui-monospace,monospace}code{font-size:.9em}pre{padding:12px;background:#ecf2fa;overflow:auto}
footer{font-size:13px;padding:15px 0 32px;border-top:1px solid #dae1ec}
"""


def render(text):
    expressions = []

    def save_math(m):
        token = f"AVLCIEMATH{len(expressions)}END"
        value = next(v for v in m.groups() if v is not None)
        expression = html.escape(value)
        if m.group(1) is not None or m.group(2) is not None:
            expressions.append((token, r"\[" + expression + r"\]"))
        else:
            expressions.append((token, r"\(" + expression + r"\)"))
        return token

    parts = CODE.split(text)
    for i in range(0,len(parts),2):
        parts[i] = MATH.sub(save_math, parts[i])
    doc = markdown.markdown("".join(parts), extensions=["fenced_code","tables","sane_lists"])
    for token, expression in expressions:
        doc = doc.replace(token,expression)

    def local_link(m):
        href = urlsplit(html.unescape(m.group(1)))
        if not href.netloc and not href.scheme and (href.path in PAGES or href.path in PUBLIC_REFERENCES):
            target = PAGES[href.path][0] if href.path in PAGES else PUBLIC_REFERENCES[href.path]
            if href.fragment:
                target += "#" + href.fragment
            return f'href="{target}"'
        return m.group(0)

    doc = re.sub(r'href="([^"]+)"', local_link, doc)
    return doc.replace("<table>", '<div class="scroller"><table>').replace("</table>", "</table></div>")


def main():
    for name,(path,label) in PAGES.items():
        source = (HERE/name).read_text()
        title = html.escape(source.splitlines()[0].removeprefix("# "))
        links = " ".join(f'<a href="{target}"' + (' aria-current="page"' if target == path else '') + f'>{word}</a>'
                         for target,word in PAGES.values())
        markup = f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · AVL-CIE 物理验收</title><style>{STYLESHEET}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body>
<header><a href="../experiment_handbook/">Maxwell 逆散射实验手册</a><nav aria-label="报告页面">{links}</nav></header>
<main>{render(source)}</main><footer><a href="{name}">Markdown 原文</a> · 2026-11-30</footer>
</body></html>
"""
        (HERE/path).write_text(markup)


if __name__ == "__main__":
    main()
