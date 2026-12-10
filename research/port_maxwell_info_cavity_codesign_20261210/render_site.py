"""Render the report and reproduction pages for the existing project website."""

from html import escape
from pathlib import Path
import re

import markdown

HERE = Path(__file__).resolve().parent
PAGES = {
    "REPORT_ZH.md": ("index.html", "V7 腔体–负载信息协同设计"),
    "HANDOFF_ZH.md": ("handoff.html", "V7 数据与复算"),
    "PROTOCOL_ZH.md": ("protocol.html", "V7 冻结实验合同"),
    "REVIEW_ZH.md": ("review.html", "V7 独立评审"),
}
STYLE = """
:root{color-scheme:light;font-family:system-ui,-apple-system,'PingFang SC',sans-serif;color:#1c293c;
background:#f6f8fb;line-height:1.68}
body{margin:0;padding:1rem}
main{max-width:1050px;margin:1.5rem auto 4rem;background:white;
padding:clamp(1rem,4vw,3rem);border:1px solid #dce6ed;border-radius:.5rem}
a{color:#174b86;text-underline-offset:.14em}
nav{display:flex;flex-wrap:wrap;gap:.55rem 1.3rem;font-size:.95rem;padding-bottom:.9rem;border-bottom:1px solid #dce6ed}
h1,h2,h3{letter-spacing:-.018em;line-height:1.3}
h1{font-size:clamp(1.65rem,3vw,2.2rem)}
h2{padding-bottom:.24rem;border-bottom:1px solid #e3e9ee;margin-top:2rem}
p,ul,ol{margin:.8rem 0}
img{display:block;max-width:100%;height:auto;margin:1.2rem auto;border:1px solid #e5ebf0}
table{display:block;overflow-x:auto;border-collapse:collapse;font-size:.9rem;margin:1.1rem 0}
th,td{padding:.45rem .6rem;text-align:left;border-bottom:1px solid #e0e7ed}
th{background:#eff4f9}
tr:nth-child(even) td{background:#fafbfd}
pre{background:#eef3f8;padding:.8rem;overflow-x:auto}
code{overflow-wrap:anywhere}
blockquote{margin:1.1rem 0;padding:.3rem 1rem;border-left:3px solid #70a7c7;background:#eff5fa}
"""


def markdown_with_math(source):
    """Keep TeX escapes intact through Markdown processing."""
    expressions = []

    def stash(match):
        expressions.append(escape(match.group()))
        return f"V7MATHEXPR{len(expressions) - 1}END"

    sections = re.split(r"(^```[^\n]*\n.*?^```[ \t]*$)", source, flags=re.M | re.S)
    pattern = r"\$\$[\s\S]+?\$\$|(?<!\\)\$(?![\s$])[^$\r\n]+?(?<!\\)\$"
    body = "".join(part if index % 2 else re.sub(pattern, stash, part)
                   for index, part in enumerate(sections))
    html = markdown.markdown(body, extensions=["extra", "toc"])
    return re.sub(r"V7MATHEXPR(\d+)END", lambda match: expressions[int(match[1])], html)


def main():
    links = "".join(f'<a href="{output}">{escape(title)}</a>' for output, title in PAGES.values())
    links += '<a href="../experiment_handbook/">实验手册</a>'
    for name, (output, title) in PAGES.items():
        body = (HERE / name).read_text()
        for source, (target, _) in PAGES.items():
            body = body.replace(f"]({source}", f"]({target}")
        html = markdown_with_math(body)
        content = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{STYLE}</style>
<script>
window.MathJax={{tex:{{inlineMath:[['$','$']],displayMath:[['$$','$$']]}},
options:{{skipHtmlTags:['script','noscript','style','textarea','pre','code']}}}};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body><main><nav aria-label="研究导航">{links}</nav>{html}</main></body></html>
"""
        (HERE / output).write_text(content)


if __name__ == "__main__":
    main()
