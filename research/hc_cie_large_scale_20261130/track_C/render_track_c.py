"""Render Track C at the project’s existing GitHub Pages report layout."""
from pathlib import Path
import html
import re

import markdown


HERE = Path(__file__).resolve().parent
PAGES = {
    "REPORT_C_ZH.md": ("index.html", "总报告"),
    "GATES_ZH.md": ("gates.html", "验收约定"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "CHAT_HANDOFF.md": ("handoff.html", "交接"),
}

MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$([^\n$]+?)\$(?!\$)", re.S)
CODE = re.compile(r"(^[~\x60]{3}.*?^[~\x60]{3}[ \t]*$)", re.M | re.S)
STYLE = r"""
:root{font-family:system-ui,"PingFang SC",sans-serif;color:#172033;background:#f7f9fc;line-height:1.74}
*{box-sizing:border-box}body{margin:0}main,header,footer{width:min(100% - 34px,1110px);margin:auto}
header{padding:19px 0 14px;border-bottom:1px solid #d9e1ea;font-size:14px}
nav{display:flex;flex-wrap:wrap;gap:9px 20px;margin-top:7px}
a{color:#1c5490;text-underline-offset:.2em}a[aria-current]{color:#172033;font-weight:700}
main{padding:25px 0 35px}main p,main li{max-width:88ch}
h1,h2,h3{line-height:1.28;margin:1.1em 0 .52em}h1{font-size:clamp(29px,4.4vw,45px);margin:.16em 0 .34em}
h2{border-top:1px solid #d9e1ea;padding-top:20px;margin-top:38px}
.table{overflow:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:14px;background:#fff}
th,td{padding:8px 10px;border:1px solid #d9e1ea;font-variant-numeric:tabular-nums;text-align:left}
th{background:#e8f0fa}img{max-width:100%;height:auto;border:1px solid #d9e1ea;background:#fff}
code,pre{font-family:ui-monospace,monospace}code{font-size:.9em}pre{padding:12px;background:#edf3fa;overflow:auto}
footer{font-size:13px;padding:15px 0 30px;border-top:1px solid #d9e1ea}
"""


def body(text):
    equations = []

    def protect(match):
        token = f"TRACKCMATH{len(equations)}END"
        data = html.escape(next(x for x in match.groups() if x is not None))
        block = match.group(1) is not None or match.group(2) is not None
        value = r"\[" + data + r"\]" if block else r"\(" + data + r"\)"
        equations.append((token, value))
        return token

    code = CODE.split(text)
    code[::2] = (MATH.sub(protect, part) for part in code[::2])
    rendered = markdown.markdown("".join(code), extensions=("fenced_code", "tables", "sane_lists"))
    for token, value in equations:
        rendered = rendered.replace(token, value)
    for name, (path, _) in PAGES.items():
        rendered = rendered.replace(f'href="{name}"', f'href="{path}"')
    return rendered.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")


def main():
    for name, (target, label) in PAGES.items():
        source = (HERE / name).read_text(encoding="utf-8")
        title = html.escape(source.splitlines()[0].removeprefix("# "))
        menu = []
        for dest, word in PAGES.values():
            active = ' aria-current="page"' if target == dest else ""
            menu.append(f'<a href="{dest}"{active}>{word}</a>')
        result = f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · HC-CIE</title><style>{STYLE}</style>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body>
<header><a href="../../experiment_handbook/">Maxwell 逆散射实验手册</a><nav aria-label="报告导航">{' '.join(menu)}</nav></header>
<main>{body(source)}</main>
<footer><a href="{name}">Markdown 原文</a> · HC-CIE Track C</footer>
</body></html>
"""
        (HERE / target).write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
