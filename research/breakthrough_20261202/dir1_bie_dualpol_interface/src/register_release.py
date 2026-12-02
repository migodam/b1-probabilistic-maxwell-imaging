"""Append the study to the existing project and experiment handbook."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

from make_release import REPOSITORY, STUDY, TAG
from prepare_observations import TASK, WORKSPACE


WEB='https://migodam.github.io/b1-probabilistic-maxwell-imaging'
REPORT=f'{WEB}/{STUDY}/'
CASE=str(TASK.relative_to(WORKSPACE))
SECTION='DIR1_BIE_DUALPOL_INTERFACE_20261202'


def append_csv(path, key, rows):
    with path.open() as stream:
        registered={row[:len(key)] for row in map(tuple,csv.reader(stream))}
    with path.open('a') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        for row in rows:
            if tuple(row[:len(key)]) not in registered:
                writer.writerow(row)


def append_text(path, text):
    current=path.read_text()
    if SECTION not in current:
        path.write_text(current.rstrip()+'\n\n'+text.rstrip()+'\n')


def handbook(repo):
    root=repo/'research'/'experiment_handbook'
    release=f'{REPOSITORY}/releases/tag/{TAG}'
    rows=[
        ('dir1_bie_hist5','原 TM/TE 基函数和亚像元两轮','109 点独立 FVM 的历史仿真',
         '五件材料，五个 TM/TE 配对观测；历史已曝光',
         '18 发/36 收，12×24 带噪训练，6×12 共同未见；噪声范数 5%',
         release,'成对 TM/TE TRAIN、几何、权重','历史机制和高斯表示失配',
         CASE,STUDY,'REPORT_DIR1_ZH.md','src/score_study.py',REPORT),
        ('dir1_bie_fresh16','Inv_SLAM 本轮离线造数','二维界面贴合 P3 有限元独立参考',
         '16 件独立新材料；每件 4 个配对条件',
         '2–5λ、非空气 εr 3–8；同数全环/180° × 5%/10%；TM+TE；统一 12×24 双留出',
         release,'匿名带噪复场、布局、全组 ROI、材料盒、噪声尺度',
         '独立盲测；按物体聚合',CASE,STUDY,'REPRODUCE_ZH.md','src/score_study.py',REPORT),
        ('dir1_bie_fresnel5','Institut Fresnel 2001 / 2005 原测量','二维暗室电场',
         '五个实验装配；2001 两件 TM，2005 三件双极化；各 4 GHz',
         '实际缺测；共址无向端口去互易；双未见、未见源及未见收',
         '档案来源恢复，不重转原测量','点源校准、实际掩码、合法 TRAIN',
         '实测二级检验',CASE,STUDY,'REPRODUCE_ZH.md','src/score_study.py',REPORT),
    ]
    append_csv(root/'COHORTS.csv',('dataset',),rows)
    parents=TASK/'run'/'sealed'
    entries=[]
    for file, name in [('historical','hist5'),('cohort','fresh16'),('fresnel','fresnel5')]:
        dataset='dir1_bie_'+name
        for r in json.loads((parents/f'{file}.json').read_text()):
            if name=='hist5':
                view=[(r['id'],' + '.join(r['raw_ids']))]
            elif name=='fresh16':
                view=[(a['id'],f"{a['aperture']} aperture; {100*a['relative_noise']:.0f}% noise; paired TM/TE")
                      for a in r['observations']]
            else:
                view=[(r['id'],f"4 GHz; "+' + '.join(r['raw_paths']))]
            entries.extend((dataset,r['id'],f'dir1_20261202_{alias}','20261202_v1',
                            f'{CASE}/run/online_input/{alias}.npz',origin) for alias,origin in view)
    append_csv(root/'OBSERVATIONS.csv',('dataset','object_id','observation_id'),entries)
    append_csv(root/'OPERATORS.csv',('operator',),[
        ('dir1_bie_muller_tmte','bie.value / value_jac / value_vjp','Mac CPU',
         '二维多区域 piecewise TM/TE；显式闭合边界；共享场及法向加权通量',
         '精确离散导数含几何与介电率；每次几何更改重装配，计费到完成整套审计',
         f'{CASE}/src/bie.py',f'{STUDY}/src/bie.py'),
        ('dir1_fitted_p3','fitted_reference.solve_fitted','Mac CPU',
         '贴合三角网 P3、复坐标吸收，独立体积分端口；输出复场和线性残差',
         '运行与盲反演分开，参考至少两档精化',
         f'{CASE}/src/fitted_reference.py',f'{STUDY}/src/fitted_reference.py'),
    ])
    append_text(root/'README.md',
                f'<!-- {SECTION} -->\n\n## 双极化界面散射\n\n'
                f'使用匿名带噪训练和独立双留出评估边界积分、Soft-CIE、NIE 和 DBIM。'
                f'目录含五件历史标本、16 件新材料及五个 Fresnel 装配。'
                f'[报告]({REPORT}) · [复现]({REPORT}reproduce.html) · [交接]({REPORT}handoff.html)')
    append_text(root/'DATASETS_ZH.md',
                f'<!-- {SECTION} -->\n\n## 双极化的 16 件独立界面材料\n\n'
                '用 dir1_bie_fresh16 查观察 ID。每件材料做全环与半环、5% 与 10% 的四个配对条件，'
                '共用双留出。历史和实测另登记为 dir1_bie_hist5 和 dir1_bie_fresnel5。'
                f'[观察合同和代码]({REPORT}reproduce.html)')
    append_text(root/'OPERATORS_ZH.md',
                f'<!-- {SECTION} -->\n\n## 二维多区域 Müller 与独立贴合有限元\n\n'
                'dir1_bie_muller_tmte 按每个介质区域耦合界面场迹与加权法向导数。'
                'dir1_fitted_p3 使用 P3、复坐标外层和独立体积分端口。两个入口均给出双精度核验。'
                f'[理论]({REPORT}theory.html) · [核验]({REPORT}verification.html)')


def project_index(repo):
    path=repo/'index.html'
    content=path.read_text()
    if SECTION in content:
        return
    marker='<!-- SUBCELL_INTERFACE_INVERSION_20261202 -->'
    if marker not in content:
        raise ValueError('Historical subcell section absent from registered project index')
    old=content.index(marker)
    insertion=content.index('</section>',old)+len('</section>')
    content=(content[:insertion]+'\n\n'+f'<!-- {SECTION} -->\n'
             '<section class="card"><h2>双极化边界积分能否恢复闭壳与细缝？</h2>'
             '<p>独立细网验证界面传播，'
             '用 16 件新材料和五件 Fresnel 暗室配置检验盲反演及双留出预测。</p>'
             f'<p><a href="{STUDY}/">中文报告</a> · '
             f'<a href="{STUDY}/theory.html">理论</a> · '
             f'<a href="{STUDY}/handoff.html">交接</a></p></section>'+content[insertion:])
    path.write_text(content)


def main():
    cli=ArgumentParser()
    cli.add_argument('repo',type=Path)
    args=cli.parse_args()
    handbook(args.repo)
    project_index(args.repo)


if __name__=='__main__':
    main()
