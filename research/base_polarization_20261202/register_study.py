"""Append this study's data and operator records to an existing handbook."""

import argparse
import csv
from pathlib import Path

from acquire import obs_id
from materials import SHAPES


STUDY = 'research/base_polarization_20261202'
PAGES = f'https://migodam.github.io/b1-probabilistic-maxwell-imaging/{STUDY}/'
RELEASE = 'https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/base-polarization-20261202'
COHORT = 'base_polarization_tmte5_20261202'


def append_rows(path, key, values):
    with path.open(newline='', encoding='utf-8') as stream:
        existing = csv.DictReader(stream)
        current = {r[key] for r in existing}
        names = existing.fieldnames
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator='\n')
        writer.writerows(dict(zip(names, v, strict=True)) for v in values if v[names.index(key)] not in current)


def append_entry(path, marker, text):
    doc = path.read_text(encoding='utf-8')
    if marker not in doc:
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f'\n<!-- {marker} -->\n\n{text}\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('handbook', type=Path)
    p.add_argument('--site-home', type=Path)
    args = p.parse_args()
    book = args.handbook
    append_rows(book / 'COHORTS.csv', 'dataset', [[
        COHORT, 'Inv_SLAM 2026-12-02 自建五件解析材料及独立有限体积正演',
        '二维无耗 TM／TE 配对合成', '五件独立材料，10份极化配对观测',
        '2λ 方域，109/73 ppw，18 发 ×36 收，拟合 12×24，5% 定范数复高斯，留出 6×12',
        RELEASE, 'y、theta、rx_xy、rx_pol、k、side、eps_box、relative_noise、完整ID',
        '离散表示和经典反演机制诊断；标签仅生成与事后评分',
        '.artifacts/base_polarization_20261202/run', STUDY, 'FREEZE.md', 'experiment.py --phase offline', PAGES,
    ]])
    append_rows(book / 'OBSERVATIONS.csv', 'observation_id', [
        [COHORT, f'bp2_20261202_{shape}', obs_id(shape, pol), f'{pol}_109ppw_5pct_12x24',
         f'.artifacts/base_polarization_20261202/run/obs/{obs_id(shape, pol)}.npz',
         '同索引材料、展布、噪声方向和留出源收配对；Release 内 run/obs']
        for shape in SHAPES for pol in ('TM', 'TE')])
    definitions = [
        ('bp2_independent_fvm', 'Fine.solve_case, Fine.ports', 'TM Ez 与 TE Hz 的细网拉伸坐标全波',
         '逐形状记录装配、LU、RHS 与释放外网误差', 'fine.py'),
        ('bp2_independent_tangent', 'forward_tangent', '独立细网 Cartesian overlap 和离散端口切线',
         '同一材料共同点，白化实际复端口的实 Jacobian', 'fine_tangent.py'),
        ('bp2_coarse_em', 'Coarse.forward, Coarse.sample', 'TM 方格脉冲，TE E-VIE 或共享面 D RT0',
         '真实全波原状态、复端口、解析材料 Jacobian 和共同面迹', 'coarse.py'),
        ('bp2_classics', 'run, polish', '同数据下 SOM、CIE-I／FFT-TSOM、DBIM 与离线材料精修',
         '含线上合法初值、原物理候选审计、同 CPU 切片与停机原因', 'inverse.py'),
    ]
    append_rows(book / 'OPERATORS.csv', 'operator', [
        [name, entry, 'CPU', work, fee, f'{STUDY}/{file}', f'{STUDY}/{file}']
        for name, entry, work, fee, file in definitions])
    mark = 'BASE_POLARIZATION_TMTE5_20261202'
    append_entry(book / 'README.md', mark, f'''## TM／TE 形状与表示基的前向体检

五件连续几何使用独立细网 TM／TE 采集，按共享噪声方向和材料配对。查询 `python3 research/experiment_handbook/lookup.py {COHORT} --list-views`。[报告]({PAGES}) · [交接]({PAGES}handoff.html)''')
    append_entry(book / 'DATASETS_ZH.md', mark, f'''## 形状和极化配对

`{COHORT}` 把五件材料做成十份分极化观测。24²／32²、材料基、离散状态和反演方法共用同一组冻结读数。先有纯前向投影与奇异谱，再用同一数据跑反演。[观测、复场和生成器]({RELEASE})''')
    append_entry(book / 'OPERATORS_ZH.md', mark, f'''## 二维形状与极化配对

`bp2_independent_fvm` 用标量 Ez／守恒 Hz 取得参考复场。 `bp2_independent_tangent` 在同物理材料上给出独立细网谱。 `bp2_coarse_em` 执行方格胞心 VIE 或共享法向 D 的 RT0。 `bp2_classics` 以同一观测运行机制基线。[算子与对照]({PAGES})''')
    if args.site_home:
        home = args.site_home.read_text(encoding='utf-8')
        if mark not in home:
            marker = '<section class="card"><h2>Maxwell 实验手册</h2>'
            card = (f'<!-- {mark} -->\n<section class="card"><h2>二维 TM／TE 的形状、基函数与反演误差</h2>'
                    '<p>五件材料的独立细网体检直接区分像素容量、共享法向通量与优化器的作用。'
                    '阶跃椭圆给出两个不同的数值局部极小，闭壳给出共享法向迹的反例。</p>'
                    f'<p><a href="{STUDY}/">中文报告</a> · <a href="{STUDY}/handoff.html">研究交接</a> · '
                    f'<a href="{RELEASE}">复现包</a></p></section>\n\n')
            if marker not in home:
                raise RuntimeError('The project home card template was changed')
            args.site_home.write_text(home.replace(marker, card + marker, 1), encoding='utf-8')


if __name__ == '__main__':
    main()
