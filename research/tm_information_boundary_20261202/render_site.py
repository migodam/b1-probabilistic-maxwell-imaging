"""Build study pages in the existing B1 research site."""
from __future__ import annotations

from html import escape
from pathlib import Path
import re

import markdown


HERE = Path(__file__).resolve().parent
SITE = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/"
REPO = "https://github.com/migodam/b1-probabilistic-maxwell-imaging"
TOPIC = "tm_information_boundary_20261202"
TAG = "tm-information-boundary-20261202"
PAGES = {
    "REPORT_ZH.md": ("index.html","研究报告"),
    "METHODS_ZH.md": ("methods.html","实验方法"),
    "PHYSICS_ZH.md": ("physics.html","全波算子"),
    "BASELINES_ZH.md": ("baselines.html","基线合同"),
    "REPRODUCE.md": ("reproduce.html","复现"),
    "HANDOFF_ZH.md": ("handoff.html","交接"),
    "ASTRA_REVIEW_ZH.md": ("review.html","独立复核"),
}


def rendered(path):
    text=path.read_text(encoding="utf-8")
    math_blocks=[]
    def stash(match):
        math_blocks.append(escape(match.group(0)))
        return f"TMSTUDYMATHBLOCK{len(math_blocks)-1}END"
    text=re.sub(r"\\\[(?:.|\n)*?\\\]|\\\((?:.|\n)*?\\\)",stash,text)
    body=markdown.markdown(text,extensions=["extra","toc","sane_lists"])
    for i,value in enumerate(math_blocks):
        body=body.replace(f"TMSTUDYMATHBLOCK{i}END",value)
    body=body.replace("<table>",'<div class="table-wrap"><table>').replace("</table>","</table></div>")
    body=re.sub(r"<img ",'<img loading="lazy" ',body)
    urls={name:file for name,(file,_) in PAGES.items()}
    def candidate(match):
        target=match.group(1)
        path,sign,fragment=target.partition("#")
        target=urls.get(path,path)+sign+fragment
        return f'href="{target}"'
    body=re.sub(r'href="([^"]+)"',candidate,body)
    return body


def page(file,label,content,source):
    nav="".join(f'<a href="{destination}"'+(' aria-current="page"' if destination==file else '')+f'>{name}</a>'
                for destination,name in PAGES.values())
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="四件二维 TM 材料在电尺寸、收发视角及噪声改变时的全波信息与算法相界。">
<title>{escape(label)} · 全波 TM 的信息与收敛边界</title>
<link rel="stylesheet" href="study.css">
<script>window.MathJax={{tex:{{inlineMath:[['\\\\(','\\\\)']]}},options:{{skipHtmlTags:['script','noscript','style','textarea','pre','code']}}}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head><body>
<header><div><a href="../" class="project">B1 Maxwell 研究</a><nav aria-label="研究章节">{nav}</nav></div></header>
<main>{content}</main>
<footer><div><a href="{REPO}/blob/main/research/{TOPIC}/{source}">本页源码</a>
<a href="{REPO}/releases/tag/{TAG}">下载实验发布包</a>
<a href="../experiment_handbook/">实验手册</a></div></footer>
</body></html>
"""


def main():
    for source,(f,title) in PAGES.items():
        (HERE/f).write_text(page(f,title,rendered(HERE/source),source),encoding="utf-8")


if __name__=="__main__":
    main()
