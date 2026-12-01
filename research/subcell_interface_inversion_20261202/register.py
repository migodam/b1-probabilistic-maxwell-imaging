"""Register new operators and link the reused observation family on the site."""

import argparse
import csv
from pathlib import Path


STUDY = 'research/subcell_interface_inversion_20261202'
PAGES = f'https://migodam.github.io/b1-probabilistic-maxwell-imaging/{STUDY}/'
RELEASE = 'https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/subcell-interface-inversion-20261202'
MARK = '<!-- SUBCELL_INTERFACE_INVERSION_20261202 -->'


def add_entries(path, text):
    if MARK not in path.read_text(encoding='utf-8'):
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f'\n{MARK}\n\n{text}\n')


def add_operators(book):
    path = book / 'OPERATORS.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        source = csv.DictReader(stream)
        fields = source.fieldnames
        existing = {r['operator'] for r in source}
    operators = [
        ('sci3_tensor_cut', 'Interface.coefficients / WaveSolver.solve/jacobian/vjp',
         'TM 与 TE 的亚像元占比、4×4 幅值、逆介电张量和开放弱式全波',
         '计入 PML 场状态和端口装配。冻结配置另报材料自由度与传播自由度', 'forward.py'),
        ('sci3_pulse64_fft', 'PulseFFT.solve/tangent',
         '开放方格胞心与原 VIE 等价的零填充 FFT，困难情形保留收敛记录',
         '逐右端迭代，紧支撑直接解或 GMRES 回退及实际资格', 'pulse_fft.py'),
        ('sci3_blind_and_replay', 'blind_inverse.py / score_blind.py',
         '同预算匿名 DBIM 与 CIE-I，109 点独立材料与端口评分',
         '原离散物理审计与单 Born 45 秒，独立细网和双起点成本另计', 'blind_inverse.py'),
    ]
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        for name, entry, work, fee, file in operators:
            if name not in existing:
                row = [name, entry, 'CPU', work, fee, f'{STUDY}/{file}', f'{STUDY}/{file}']
                writer.writerow(dict(zip(fields, row, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    book = args.root / 'research/experiment_handbook'
    add_operators(book)
    add_entries(book / 'README.md', f'''## 32² 亚像元界面全波检验

复用 base_polarization_tmte5_20261202 的五件独立材料，化名轨迹仍对应原十份 TM／TE 观测。闭壳的张量前向和盲恢复分别按两关验收。[报告]({PAGES}) · [交接]({PAGES}handoff.html)''')
    add_entries(book / 'DATASETS_ZH.md', f'''## 亚像元正演和盲反演的派生视图

本研究的训练复场和留出沿用 base_polarization_tmte5_20261202。发布包的化名观测与索引可核对原 ID。化名、方法、极化和两起点不增加独立材料数。[复现资料]({RELEASE})''')
    add_entries(book / 'OPERATORS_ZH.md', f'''## 可微亚像元张量、开放脉冲和独立复测

sci3_tensor_cut 对已知或未知幅值编码做 TM／TE 全波预测。sci3_pulse64_fft 用原方格卷积与实际代数残差测加密像素。sci3_blind_and_replay 保留严格墙钟候选并通过独立细网复场核验。[方法和封存配置]({PAGES}operator.html)''')
    index = args.root / 'index.html'
    page = index.read_text(encoding='utf-8')
    if MARK not in page:
        placed = '<section class="card"><h2>Maxwell 实验手册</h2>'
        if placed not in page:
            raise ValueError('The project site index card template changed')
        card = (f'{MARK}\n<section class="card"><h2>32² 可微亚像元界面的 TM／TE 全波检验</h2>'
                '<p>用配对观测和 109 点独立细网检验亚像元张量与盲反演，量化闭壳误差、材料恢复和传播成本。</p>'
                f'<p><a href="{STUDY}/">中文报告</a> · <a href="{STUDY}/handoff.html">研究交接</a> · '
                f'<a href="{RELEASE}">复现包</a></p></section>\n\n')
        index.write_text(page.replace(placed, card + placed, 1), encoding='utf-8')


if __name__ == '__main__':
    main()
