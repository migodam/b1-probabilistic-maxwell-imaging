"""Bind report tables to the frozen metrics and decision receipts."""

import json
from pathlib import Path

from judge import BLIND_OBJECTS, PROPOSED, REQUIRED_TE_CONTROLS, load_rows
from study_data import RUN, THIS


ZH = dict(zip(('gaussian', 'ellipse', 'shell', 'corner_gap', 'sparse'),
              ('高斯', '阶跃椭圆', '厚闭壳', '尖角细缝', '分离小体'), strict=True))
NAMES = dict(zip((*REQUIRED_TE_CONTROLS, PROPOSED), ('32² 胞心 CIE-I', '32² 胞心 DBIM',
             '32² RT0 CIE-I', '32² RT0 DBIM', '64² 胞心 DBIM', '32² 标量切口 DBIM',
             '32² 张量切口 DBIM'), strict=True))
COST_NAMES = dict(pulse32='32² 胞心', rt032='32² RT0', pulse64='64² 胞心', tensor32='32² 张量切口')


def table(header, rows):
    data = [header, ['---'] * len(header), *rows]
    return '\n'.join('| ' + ' | '.join(str(cell) for cell in line) + ' |' for line in data)


def percent(number, digits=2):
    return f'{float(number):.{digits}%}'


def ports(row, name):
    return ' / '.join(percent(row[name+'_'+key]) for key in ('train', 'both'))


def forward_table():
    records = {(r['shape'], r['pol'], r['model']): r for r in load_rows(RUN / 'stage1a_matrix.csv')}
    rows = []
    for shape, title in ZH.items():
        for pol in ('TM', 'TE'):
            pulse32, pulse64, adaptive = (records[shape, pol, model] for model in
                                           ('pulse', 'pulse_fft', 'adaptive_tensor'))
            rt0 = records.get((shape, pol, 'rt0'))
            rows.append([title, pol, ports(pulse32, 'fine'), ports(pulse64, 'fine'), ports(pulse32, 'native'),
                         ports(rt0, 'native') if rt0 else '—', ports(pulse64, 'native'),
                         ports(adaptive, 'native'), ports(adaptive, 'fine')])
    return table(('标本', '极化', '32² 像素投影', '64² 像素投影', '32² 胞心', '32² RT0',
                  '64² 胞心', '32² 张量切口', '切口独立重放'), rows)


def cost_table():
    items = load_rows(RUN / 'paired_forward_cost.csv')
    rows = [[ZH[x['shape']], COST_NAMES[x['method']], f"{float(x['cold_wall_s']):.3f}",
             f"{float(x['cold_cpu_s']):.3f}", f"{float(x['peak_rss_bytes']) / 2**20:.0f}",
             f"{percent(x['train'])} / {percent(x['both'])}", '达标' if x['below_8pct'] == 'True' else '超限']
            for x in items]
    return ('同一主机隔离新进程逐次运行，轮换顺序。表中为冷装配、系数、状态和 18 发 × 36 收端口的墙钟中位数，'
            '所有列真实代数残差均达 \\(10^{-8}\\)。8% 要求同时覆盖训练和双未见。'
            '64² 像素对壳和分离体均超限，因此这两件在共同 8% 精度下只有张量法的已测费用。'
            '阶跃椭圆两法均达到 8%，可直接读两条实测墙钟。'
            '[逐次费用](evidence/paired_forward_cost.json)\n\n' +
            table(('TE 标本', '正演', '墙钟 s', 'CPU s', '峰值 MiB', '训练 / 双未见', '8% 线'), rows))


def read_blind():
    source = json.loads((RUN / 'stage1b_independent.json').read_text())
    index = {(r['shape'], r['method']): r for r in source['prefixes']
             if r['pol'] == 'TE' and r['metric'] == 'wall' and r['budget_s'] == 45 and r['allocation'] == 'born'}
    return index, source['unique_fine_scored']


def inverse_table(index, fine):
    rows = []
    for shape in BLIND_OBJECTS:
        for method in (*REQUIRED_TE_CONTROLS, PROPOSED):
            row = index.get((shape, method))
            entry = ['—'] * 4 if not row else [percent(row['train_noisy_coarse']), percent(row['material_L2']),
                                              percent(row['fine_both']), f"{row['candidate_wall_s']:.2f}"]
            rows.append([ZH[shape], NAMES[method], *entry])
    return (f'45 秒 Born 主结果如下。细网端口取**干净双未见**，拟合列取**带噪原模型训练**。'
            f'独立有限体积对去重后的 {fine} 个候选重算全复场。两个主指标各自与合格基线包络比较。'
            '[全十份观测与所付前缀](evidence/stage1b_independent.csv) · [完整在线费用](evidence/stage1b_online_ledger.csv)\n\n' +
            table(('TE 标本', '方法', '训练端口', '连续材料 L²', '双未见端口', '选点完成 s'), rows))


def morphology_table(index):
    rows = []
    for method in (*REQUIRED_TE_CONTROLS, PROPOSED):
        shell, corner, sparse = (index.get((shape, method)) for shape in BLIND_OBJECTS)
        if shell:
            shell_numbers = ['闭合' if shell['cavity_centroid_low_enclosed'] else '贯通或未识别',
                             percent(shell['cavity_air_fraction']), f"{shell['cavity_rms']:.3f}"]
        else:
            shell_numbers = ['—'] * 3
        corner_value = percent(corner['gap_and_strips_fraction']) if corner else '—'
        sparse_values = [sparse['sparse_centers_distinct'], sparse['sparse_false_bodies']] if sparse else ['—'] * 2
        rows.append([NAMES[method], *shell_numbers, corner_value, *sparse_values])
    return ('在统一 512² 物理网格上以四连通判断闭腔与分体。空腔闭合列查真腔中心所在低值分量和外边是否相通。'
            '细缝在 171 个固定截面上同时查两条高介电芯和中间低值缝。分离体查四个真中心的互异分量和额外假体。'
            '[形态阈值](STAGE_GATES_ZH.md)\n\n' +
            table(('TE 方法', '半高闭腔', '真腔空气面积', '真腔 χ RMS', '同时恢复双条与缝', '分体数', '假体数'), rows))


def main():
    path = THIS / 'REPORT_ZH.md'
    text = path.read_text(encoding='utf-8')
    index, fine = read_blind()
    for marker, value in [('FORWARD_TABLE', forward_table()), ('COST_TABLE', cost_table()),
                          ('INVERSE_TABLE', inverse_table(index, fine)),
                          ('MORPHOLOGY_TABLE', morphology_table(index))]:
        token = f'<!-- {marker} -->'
        if token not in text:
            raise ValueError(f'Report marker {marker} already filled or missing')
        text = text.replace(token, value)
    path.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
