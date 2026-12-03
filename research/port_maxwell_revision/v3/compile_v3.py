"""Check reader-facing terminology and compile the technical report."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANUSCRIPT = ROOT / "port_maxwell_report_v3.tex"
PROSE = (
    "REPORT_ZH.md",
    "REPRODUCE_ZH.md",
    "CHANGELOG_ZH.md",
    "HARDWARE_PROTOCOL_ZH.md",
    "FIGURE_TABLE_CROSSWALK_ZH.md",
    "index.html",
)
ENGLISH = re.compile(
    r"\b(?:fixtures?|certificat(?:e|es|ion|ions)|certif(?:y|ies|ied|ying)|"
    r"gat(?:e|es|ed|ing)|witness(?:es|ed|ing)?|arms?|cohorts?|contracts?|"
    r"graft(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)
CHINESE = re.compile(r"夹具|过门|实验臂|验证臂|见证算例|见证样本|审计腔|审计日志|嫁接")
SAMPLE_ID = re.compile(r"\b(?:pm2|pmw3|nl0[1-9])[_\\]", re.IGNORECASE)
METHOD_VERSION = re.compile(r"\b(?:V[123]\s+Symplectic|Old algebraic)\b", re.IGNORECASE)
INPUT = re.compile(r"\\input\{([^{}]+)\}")
FIGURE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}")


def scan(name, text, patterns):
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        for pattern in patterns:
            hits.extend(f"{name}:{number}: {hit[0]}" for hit in pattern.finditer(line))
    return hits


def pdf_text(path):
    return subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)


def inputs():
    files, figures, pending = {}, set(), [MANUSCRIPT]
    while pending:
        path = pending.pop()
        if path in files:
            continue
        text = path.read_text()
        text = "\n".join(re.split(r"(?<!\\)%", line, 1)[0] for line in text.splitlines())
        files[path] = text
        pending.extend(ROOT / (stem + ".tex") for stem in INPUT.findall(text))
        figures.update(ROOT / name for name in FIGURE.findall(text))
    return files, figures


def main():
    files, figures = inputs()
    hits = []
    for path, content in files.items():
        hits.extend(scan(path.relative_to(ROOT), content, (ENGLISH, CHINESE, SAMPLE_ID, METHOD_VERSION)))
    for path in sorted(figures):
        hits.extend(scan(path.relative_to(ROOT), pdf_text(path), (ENGLISH, CHINESE, SAMPLE_ID, METHOD_VERSION)))
    for name in PROSE:
        path = ROOT / name
        if path.exists():
            hits.extend(scan(name, path.read_text(), (ENGLISH, CHINESE)))
    if hits:
        raise SystemExit("\n".join(hits))
    print(f"Before compilation: zero listed terms in {len(files)} TeX files and {len(figures)} PDFs.")
    subprocess.run(["tectonic", "--keep-logs", "--keep-intermediates", MANUSCRIPT.name], cwd=ROOT, check=True)
    pdf = MANUSCRIPT.with_suffix(".pdf")
    hits = scan(pdf.name, pdf_text(pdf), (ENGLISH, CHINESE, SAMPLE_ID, METHOD_VERSION))
    if hits:
        raise SystemExit("\n".join(hits))
    log = MANUSCRIPT.with_suffix(".log").read_text()
    if re.search(r"Overfull \\[hv]box|undefined (?:references|citations)|^!", log, re.MULTILINE):
        raise SystemExit("The TeX log has unresolved references or a typesetting problem.")
    print("After compilation: zero listed terms in the rendered PDF.")


if __name__ == "__main__":
    main()
