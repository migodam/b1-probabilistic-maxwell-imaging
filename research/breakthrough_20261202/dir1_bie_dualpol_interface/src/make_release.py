"""Build the static report and the recreatable source-and-evidence attachment."""

import argparse
from html import escape
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import markdown

from prepare_observations import TASK, WORKSPACE


REPOSITORY='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
TAG='dir1-bie-dualpol-interface-20261202'
STUDY='research/breakthrough_20261202/dir1_bie_dualpol_interface'
FILES={
    'REPORT_DIR1_ZH.md':('index.html','双极化界面的全波盲反演'),
    'THEORY_BIE_DUALPOL_ZH.md':('theory.html','双极化边界积分与形状导数'),
    'REPRODUCE_ZH.md':('reproduce.html','复现与数据'),
    'DESIGN_ZH.md':('design.html','预登记比较合同'),
    'INVERSE_BIE_ZH.md':('inverse.html','盲初始化与多连通界面'),
    'PIXEL_BASELINES_ZH.md':('baselines.html','共用材料的像素对照'),
    'INDEPENDENT_VERIFICATION_ZH.md':('verification.html','双精度独立核验回执'),
    'HANDOFF_ZH.md':('handoff.html','交接与适用边界'),
    'REVIEW_ASTRA_ZH.md':('verdict.html','Astra Max 科研裁决'),
}


def html_page(source, title):
    math=[]
    def preserve(match):
        math.append(escape(match[0]))
        return f'DIR1MATHPLACEHOLDER{len(math)-1}END'
    prose=re.sub(r'\\\(.*?\\\)|\\\[.*?\\\]', preserve, source.read_text(), flags=re.DOTALL)
    body=markdown.markdown(prose,extensions=['extra','toc','sane_lists'])
    body=re.sub(r'DIR1MATHPLACEHOLDER(\d+)END',lambda m:math[int(m[1])],body)
    for filename,(route,_) in FILES.items():
        body=body.replace(f'href="{filename}',f'href="{route}')
    controls=[
        ('index.html','研究报告'),('theory.html','理论'),('design.html','实验合同'),
        ('verification.html','独立核验'),('verdict.html','裁决'),('reproduce.html','复现'),
        ('handoff.html','交接')]
    nav=''.join(f'<a href="{link}">{label}</a>' for link,label in controls)
    head=f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><link rel="stylesheet" href="report.css">
<script>
window.MathJax={{tex:{{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]}}}};
</script><script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head>"""
    return f'{head}<body><header><nav>{nav}</nav></header><main>{body}</main></body></html>\n'


def render(output):
    output.mkdir(parents=True,exist_ok=True)
    for filename,(route,title) in FILES.items():
        path=TASK/filename
        if not path.is_file():
            raise FileNotFoundError(path)
        (output/route).write_text(html_page(path,title))
        shutil.copy2(path,output/filename)
    shutil.copy2(TASK/'report.css',output/'report.css')
    shutil.copytree(TASK/'figures',output/'figures',dirs_exist_ok=True)
    code=(output/'src')
    code.mkdir(exist_ok=True)
    for source in (TASK/'src').glob('*.py'):
        shutil.copy2(source,code/source.name)
    evidence=(output/'evidence')
    evidence.mkdir(exist_ok=True)
    for name in ('matrix.csv','comparisons.json'):
        shutil.copy2(TASK/'run'/'scored'/name,evidence/name)
    for source in (TASK/'evidence').iterdir():
        if source.suffix in ('.csv','.json','.md'):
            shutil.copy2(source,evidence/source.name)


def task_files():
    for pattern in ('*.md','requirements.txt','report.css','src/*.py','figures/*.png','evidence/*',
                    'run/online_input/*.npz','run/FRESH_READY.json','run/SEALED_PREDICTIONS_*.json',
                    'run/matrix_ledger.jsonl',
                    'run/sealed/*.json','run/sealed/*.npz','run/sealed/*.py',
                    'run/held_predictions/**/*.npz',
                    'run/open_cavity_audit/*',
                    'run/graded_audit/*',
                    'run/defect_v1/**/*',
                    'run/independent_study/*',
                    'run/spectra/*/*','run/scored/**/*','run/online_predictions/**/*',
                    'run/independent_endpoint_replay/**/*','run/fem_implementation/sealed/*',
                    'run/pixel_engineering/**/*.json','run/inverse_engineering/**/*.json'):
        for path in TASK.glob(pattern):
            if not path.is_file():
                continue
            if path.name.startswith('F0') and path.parent.name in ('online_input','sealed'):
                continue
            if path.name.startswith('.') or path.suffix in ('.partial','.pyc'):
                continue
            yield path


def parent_files():
    repo=WORKSPACE/'research'
    base=repo/'base_polarization_20261202'
    subcell=repo/'subcell_interface_inversion_20261202'
    yield from (base/name for name in ('materials.py','coarse.py','te_operator.py','te_fvm.py',
                                      'fine.py','acquire.py','analytic_audit.py','REPORT_ZH.md'))
    yield subcell/'pulse_fft.py'
    yield subcell/'REPORT_ZH.md'
    records=WORKSPACE/'.artifacts'/'base_polarization_20261202'/'run'
    for name in ('obs','offline','fields'):
        yield from (records/name).glob('bp2*.npz')


def package(output):
    output.parent.mkdir(parents=True,exist_ok=True)
    files=sorted(set(task_files()) | set(parent_files()))
    with ZipFile(output,'w',compression=ZIP_DEFLATED,compresslevel=4) as z:
        for path in files:
            z.write(path,path.relative_to(WORKSPACE))
    print(f'{len(files)} evidence and source files, {output.stat().st_size} bytes')


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--html',type=Path)
    cli.add_argument('--zip',type=Path)
    args=cli.parse_args()
    if args.html:
        render(args.html)
    if args.zip:
        package(args.zip)
    if not args.html and not args.zip:
        cli.error('Specify --html or --zip, or both.')


if __name__=='__main__':
    main()
