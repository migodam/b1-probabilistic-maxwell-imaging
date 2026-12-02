"""Prepare the existing project Pages directory and reproducibility archive."""

import argparse
import csv
from html import escape
import os
from pathlib import Path
import posixpath
import re
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[1] / "operator_fixedpoint_isp_20261202"
PUBLIC = "research/isp_xudong_20261203/dir3_em_irwri_tv"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/em-irwri-tv-gate01-20261203"
PAGES = {
    "GATE0_GATE1_REPORT_ZH.md": ("index.html", "研究报告"),
    "THEORY_EM_IRWRI_ZH.md": ("theory.html", "理论"),
    "ASTRA_VERDICT_ZH.md": ("verdict.html", "裁决"),
    "GATE1_CASE_TABLE_ZH.md": ("cases.html", "逐案与三折"),
    "GALLERY_ZH.md": ("gallery.html", "同色标图"),
    "REPRODUCE_ZH.md": ("reproduce.html", "复现"),
    "CHAT_HANDOFF_ZH.md": ("handoff.html", "交接"),
    "EXPERIMENT_CONTRACT_ZH.md": ("protocol.html", "冻结合同"),
    "NEON_AUDIT_ZH.md": ("neon.html", "Neon 审阅"),
    "gate0_forward/REPORT_ZH.md": ("gate0_forward/index.html", "开放域正演"),
    "basin/REPORT_ZH.md": ("basin/index.html", "解析吸引盆"),
    "basin/FREEZE_ZH.md": ("basin/protocol.html", "解析合同"),
    "basin/REPRODUCE.md": ("basin/reproduce.html", "解析复现"),
}
NAVIGATION = tuple(PAGES)[:7]
MATH = re.compile(
    r"(?P<code>```[\s\S]+?```|~~~[\s\S]+?~~~|`[^`\n]+`)"
    r"|(?P<block>\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])"
    r"|(?P<inline>\\\([^\n]+?\\\)|(?<!\\)\$[^\n$]+\$)"
)
STYLE = """
:root{color-scheme:light;--ink:#24364a;--muted:#536478;--line:#d6e1e9;--accent:#125b81;--paper:#f1f6fa}
*{box-sizing:border-box}body{margin:0;background:white;color:var(--ink);font:17px/1.75 system-ui,"PingFang SC",sans-serif}
header{background:var(--paper);border-bottom:1px solid var(--line)}
nav,main,footer{width:min(1130px,calc(100% - 2.5rem));margin-inline:auto}
nav{display:flex;flex-wrap:wrap;gap:.35rem 1.35rem;padding:.9rem 0}
nav [aria-current]{font-weight:750}a{color:var(--accent);text-underline-offset:.2em}
main{padding:2.3rem 0 2.6rem}h1,h2,h3{line-height:1.25}
h1{font-size:clamp(1.85rem,4.3vw,2.8rem);margin:0 0 .8em}h2{margin:1.75em 0 .65em}
li,p{max-width:96ch}img{display:block;width:100%;height:auto;border:1px solid var(--line)}
pre,th{background:var(--paper)}pre{padding:1rem;overflow:auto}
.wide{overflow-x:auto;margin:1.15rem 0}table{width:100%;border-collapse:collapse;font-size:.91rem}
th,td{padding:.48rem .54rem;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
footer{color:var(--muted);border-top:1px solid var(--line);padding:1.2rem 0 2.3rem}
math[display=block]{margin:1rem 0;overflow:auto}
@media(max-width:640px){body{font-size:16px}main{padding:1.5rem 0}nav{gap:.3rem .75rem}}
"""


def render(text):
    import markdown
    from latex2mathml.converter import convert

    formulas = []

    def replace(match):
        if match["code"]:
            return match[0]
        display = bool(match["block"])
        wrapper = 1 if match[0].startswith("$") and not display else 2
        raw = match[0][wrapper:-wrapper].strip()
        token = f"EMIRWRIMATH{len(formulas)}ZX"
        try:
            expression = convert(raw, display="block" if display else "inline")
        except (KeyError, ValueError, IndexError):
            expression = f"<code>{escape(raw)}</code>"
        formulas.append((f"<p>{token}</p>" if display else token, expression))
        return f"\n\n{token}\n\n" if display else token

    text = markdown.markdown(MATH.sub(replace, text), extensions=("tables", "fenced_code"))
    for token, expression in formulas:
        text = text.replace(token, expression)
    return text.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")


def rewrite_link(source, target, match):
    url = match[2]
    if url.startswith(("#", "http:", "https:", "mailto:")):
        return match[0]
    path, separator, anchor = url.partition("#")
    if "/operator_fixedpoint_isp_20261202/" in path:
        remainder = path.split("/operator_fixedpoint_isp_20261202/", maxsplit=1)[1]
        result = "https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/" + remainder
    else:
        normalized = posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
        file = PAGES[normalized][0] if normalized in PAGES else normalized
        result = posixpath.relpath(file, posixpath.dirname(target) or ".")
    return f'{match[1]}="{result}{separator}{anchor}"'


def stage_site(destination):
    root = destination / PUBLIC
    root.mkdir(parents=True, exist_ok=True)
    for name, (target, label) in PAGES.items():
        path = root / target
        path.parent.mkdir(parents=True, exist_ok=True)
        content = render((HERE / name).read_text())
        content = re.sub(r'(href|src)="([^"]+)"',
                         lambda match: rewrite_link(name, target, match), content)
        links = []
        for key in NAVIGATION:
            href, chapter = PAGES[key]
            relative = posixpath.relpath(href, posixpath.dirname(target) or ".")
            current = ' aria-current="page"' if target == href else ""
            links.append(f'<a href="{relative}"{current}>{chapter}</a>')
        page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{label} · 电磁 IR-WRI + TV</title><style>{STYLE}</style></head>
<body><header><nav aria-label="研究章节">{" ".join(links)}</nav></header><main>{content}</main>
<footer><a href="/b1-probabilistic-maxwell-imaging/research/experiment_handbook/">Maxwell 逆散射实验手册</a>
 · <a href="{RELEASE}">复现资料包</a></footer></body></html>"""
        path.write_text(page, encoding="utf-8")
    paths = set(HERE.glob("*.py")) | {HERE / name for name in PAGES}
    paths.add(HERE / "COST_LEDGER.json")
    for pattern in ("basin/*/*.png", "basin/*/*.json", "basin/*/metrics.csv",
                    "gate*/scoring/*.csv", "gate1/runs/*/irwri_tv.json",
                    "gate*/scoring/figures/*.png", "gate0_truth*/*.json", "audit/*",
                    "gate0_forward/forward_audit.*", "gate0_forward/summary.*",
                    "gate0_forward/*.py", "gate1_diagnostic/air_cone.json"):
        paths.update(HERE.glob(pattern))
    for source in sorted(p for p in paths if p.is_file()):
        output = root / source.relative_to(HERE)
        output.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".csv":
            output.write_text(source.read_text())
        else:
            copy2(source, output)


def release_inputs():
    paths = set(HERE.glob("*.py")) | set(HERE.glob("*.md")) | {HERE / name for name in PAGES}
    paths.add(HERE / "COST_LEDGER.json")
    for pattern in (
        "basin/*/*", "gate0_forward/*.py", "gate0_forward/*.md", "gate0_forward/*.json",
        "gate0_forward/summary.csv", "gate0_forward/forward_audit.*", "gate0_truth*/*",
        "gate1*/scoring/*", "gate1*/scoring/figures/*.png", "gate1*/runs/*/*",
        "gate1_diagnostic/air_cone.json", "gate1_probes/data/manifest.json", "audit/*",
    ):
        paths.update(HERE.glob(pattern))
    with (HERE / "gate0_forward/summary.csv").open() as handle:
        for row in csv.DictReader(handle):
            raw = HERE / "gate0_forward/raw" / row["raw_receipt"]
            paths.add(raw)
            for suffix in (".npz", "_ports.npz"):
                candidate = raw.with_name(raw.stem + suffix)
                if candidate.is_file():
                    paths.add(candidate)
    return sorted(p for p in paths if p.is_file())


def bundle(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".pending.zip")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for source in release_inputs():
            archive.write(source, source.relative_to(HERE))
        ref = PARENT / "basin"
        required = [ref / name for name in ("analytic.py", "methods.py", "experiment.py")]
        required += [ref / specimen / name for specimen in ("slab", "cylinder")
                     for name in ("observation.npz", "qualification.json", "metrics.csv")]
        for source in required:
            archive.write(source, Path("basin_reference") / source.relative_to(ref))
    os.replace(temporary, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    if not args.site and not args.zip:
        parser.error("Specify a site or archive output")
    if args.site:
        stage_site(args.site)
    if args.zip:
        bundle(args.zip)
