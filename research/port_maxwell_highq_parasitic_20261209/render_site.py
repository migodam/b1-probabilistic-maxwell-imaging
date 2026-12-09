"""Render the research handoff and report as standalone HTML."""

import argparse
import html
from pathlib import Path
import re

import markdown

PAGES = {
    "REPORT_ZH.md": ("index.html", "三态寄生端口的耦合与成像门槛"),
    "THEORY_ZH.md": ("theory.html", "可辨识定理与链路预算"),
    "PROTOCOL_ZH.md": ("protocol.html", "冻结实验合同"),
    "GEOMETRY_ZH.md": ("geometry.html", "腔体、探针与无源性"),
    "BRIDGE_ZH.md": ("bridge.html", "5+1 在位校准"),
    "AUDIT_ZH.md": ("audit.html", "独立复核"),
    "HANDOFF_ZH.md": ("handoff.html", "复现与数据"),
}
CSS = """
:root{color-scheme:light;--ink:#1a2934;--line:#d4dde1;--link:#026966;--wash:#f3f7f6}
*{box-sizing:border-box}
body{margin:0;background:var(--wash);color:var(--ink);font:16px/1.74 system-ui,-apple-system,"PingFang SC",sans-serif}
nav,main,footer{width:min(1180px,100%);margin:auto;padding:clamp(16px,4vw,42px)}
nav{display:flex;flex-wrap:wrap;gap:8px 19px;padding-top:16px;padding-bottom:16px}
nav [aria-current]{font-weight:700}main{background:#fff}a{color:var(--link);text-underline-offset:3px}
h1,h2,h3{line-height:1.32}h1{font-size:clamp(1.9rem,4.4vw,3.1rem);max-width:26ch;margin:0 0 24px}
h2{margin-top:36px;padding-top:18px;border-top:1px solid var(--line)}
img{display:block;max-width:100%;height:auto;margin:16px auto}
table{width:100%;min-width:590px;border-collapse:collapse;font-size:.92rem;font-variant-numeric:tabular-nums}
td,th{padding:.48rem .63rem;text-align:left;vertical-align:top;border:1px solid var(--line)}
table th,pre{background:var(--wash)}pre{padding:12px 15px}.scroll,pre{max-width:100%;overflow:auto}
footer{font-size:.88rem}a:focus-visible{outline:2px solid #a14d32;outline-offset:3px}
"""


def render(directory):
    for source, (page, title) in PAGES.items():
        data = (directory / source).read_text()
        maths = {}
        # Protect TeX backslashes and stars before Markdown can treat them as escapes.
        for pattern, display in (
            (r"\\\[([\s\S]*?)\\\]", True), (r"\$\$([\s\S]*?)\$\$", True),
            (r"\\\(([^\n]*?)\\\)", False), (r"(?<!\$)\$([^$\n]+)\$(?!\$)", False),
        ):
            def protect(match):
                key = f"MAXWELLTEXPLACEHOLDER{len(maths):05d}FIN"
                left, right = (r"\[", r"\]") if display else (r"\(", r"\)")
                maths[key] = left + html.escape(match[1], quote=False) + right
                return key
            data = re.sub(pattern, protect, data)
        body = markdown.markdown(data, extensions=["tables", "fenced_code", "toc"])
        for key, value in maths.items():
            body = body.replace(key, value)
        for filename, (relative, _) in PAGES.items():
            body = body.replace(f'href="{filename}', f'href="{relative}')
        body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
        nav = "\n".join(
            f'<a href="{link}"{" aria-current=\"page\"" if link == page else ""}>{label}</a>'
            for link, label in PAGES.values()
        )
        equation = ('<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>'
                    if maths else "")
        result = f"""<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · Inv_SLAM</title>
<style>{CSS}</style>
{equation}
</head>
<body>
<nav aria-label="报告目录">{nav}</nav>
<main>{body}</main>
<footer><a href="../experiment_handbook/index.html">Maxwell 逆散射实验手册</a></footer>
</body>
</html>
"""
        (directory / page).write_text(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)


if __name__ == "__main__":
    main()
