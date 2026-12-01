"""Build the Chinese report and handoff from the frozen study tables."""

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
import re
import shutil

import markdown

from materials import SHAPES
from register_study import PAGES, RELEASE, STUDY


HERE = Path(__file__).resolve().parent
ZH = dict(zip(SHAPES, ('高斯', '阶跃椭圆', '厚闭壳', '尖角细缝', '分离小体'), strict=True))
SOURCE = f'https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/{STUDY}'
LINKS = {
    '矩阵': ('匹配矩阵', '#matching'), '合同': ('冻结合同', f'{SOURCE}/FREEZE.md'),
    '数据': ('完整数据与代码', RELEASE), '采集': ('采集回执', 'evidence/acquisition.json'),
    '校准': ('内部场独立校准', 'evidence/audit_disk_fine_state.json'),
    '体检表': ('前向体检 CSV', 'evidence/preflight_matrix.csv'), '独立谱': ('独立细网奇异谱 CSV', 'evidence/fine_tangent_spectra.csv'),
    '界面表': ('界面量化 CSV', 'evidence/interface_metrics.csv'),
    '近顶复核': ('双网及近顶复核', 'evidence/true_interface_grid_check.json'),
    '共享面控制': ('控制复算', 'evidence/shared_face_control.json'),
    '方法': ('方法与文献', 'methods.html'), '反演数据': ('反演数据 CSV', 'evidence/inverse_metrics.csv'),
    '归因数据': ('误差归因 CSV', 'evidence/attribution.csv'), '重启': ('重启数据 CSV', 'evidence/restart_metrics.csv'),
    '同费用': ('同费用 CSV', 'evidence/cpu_matched_metrics.csv'), '复现': ('复现入口', 'reproduce.html'),
    '交接': ('研究交接', 'handoff.html'),
}


def md_table(columns, rows):
    return '\n'.join(['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |',
                      *['| ' + ' | '.join(row) + ' |' for row in rows]])


def read(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def pct(value, digits=1):
    return f'{float(value):.{digits}%}'


def percentage_text(value):
    return f'{float(value)*100:.1f}'


def matching(rows):
    index = {(r['shape'], r['pol'], int(r['n']), r['basis'], r['state']): r for r in rows}
    table = []
    for shape in SHAPES:
        for pol in ('TM', 'TE'):
            row = [ZH[shape], pol]
            for b, state in (('pulse', 'pulse'), ('fourier', 'pulse'), ('haar', 'pulse'),
                             ('haar_oracle', 'pulse'), ('pulse', 'rt0')):
                cell = []
                for n in (24, 32):
                    r = index.get((shape, pol, n, b, state))
                    value = '—' if r is None else '/'.join(percentage_text(r[k]) for k in ('repr_train', 'combined_at109_train'))
                    cell.append(value)
                row.append(' · '.join(cell))
            table.append(row)
    return md_table(['形状', '极化', 'Pulse 24² · 32²', 'Fourier 24² · 32²', '固定 Haar 24² · 32²',
                     '真值选 Haar 24² · 32²', 'TE RT0 24² · 32²'], table)


def spectral(rows):
    result = []
    for col, label in [('pulse', '脉冲'), ('fourier', '傅里叶'), ('haar', '固定 Haar'), ('haar_oracle', '真值选 Haar')]:
        subset = [r for r in rows if r['basis'] == col]
        ranks = [int(r['effective_rank']) for r in subset]
        conditions = [float(r['cond_effective']) for r in subset]
        result.append([label, f'{min(ranks)}–{max(ranks)}' if min(ranks) != max(ranks) else f'{min(ranks)}',
                       f'{min(conditions):,.1f}–{max(conditions):,.1f}'])
    return md_table(['材料基', '独立细网有效秩', '独立细网有效条件数'], result)


def interface(rows):
    return md_table(['标本', '极化及状态', '格面 Dₙ 跳变', '真实两侧 E 相对误差',
                     '真实两侧 D 相对误差', '真实 Dₙ 差误差', '真实 Eₙ 差误差'],
                    [[ZH[r['shape']], f"{r['pol']} {'共享面 RT0' if r['state']=='rt0' else '胞心'}",
                      f"{float(r['grid_dn_rms_incident']):.3f}", pct(r['all_trace_E_relative']),
                      pct(r['all_trace_D_relative']), f"{float(r['all_dn_error_rms_incident']):.3f}",
                      f"{float(r['all_en_error_rms_incident']):.3f}"] for r in rows])


def arm_rows(rows):
    table = []
    for shape in SHAPES:
        for pol, state, label in [('TM', 'pulse', 'TM'), ('TE', 'pulse', 'TE E-VIE'), ('TE', 'rt0', 'TE RT0')]:
            row = [ZH[shape], label]
            for method in ('som', 'cie_i', 'dbim'):
                options = [r for r in rows if (r['shape'], r['pol'], r['n'], r['basis'], r['state'], r['method']) ==
                           (shape, pol, '24', 'pulse', state, method)]
                best = min(options, key=lambda r: float(r['train_noisy']))
                row.append(f"{pct(best['material_rel'])} ({pct(best['clean_both'])})")
            table.append(row)
    return md_table(['形状', '极化及状态', 'SOM', 'CIE-I', 'DBIM'], table)


def matched_observation(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['n'] == '24':
            groups[(row['layout'], row['style'])].append(row)
    results = {}
    for metric in ('training_noisy', 'material_rel', 'clean_both'):
        wins = Counter()
        for trials in groups.values():
            if len(trials) != 3 or any(not t[metric] for t in trials):
                continue
            ordered = sorted(trials, key=lambda t: float(t[metric]))
            if float(ordered[1][metric]) - float(ordered[0][metric]) <= 1e-9:
                wins['tie'] += 1
            else:
                wins[ordered[0]['method']] += 1
        results[metric] = wins
    return md_table(['相同 CPU 前缀中的指标', 'SOM 最低', 'CIE-I 最低', 'DBIM 最低', '并列', '完整配对'],
                    [[name, *(str(results[metric][k]) for k in ['som', 'cie_i', 'dbim', 'tie']),
                      str(sum(results[metric].values()))]
                     for metric, name in [('training_noisy', '带噪训练'), ('material_rel', '连续材料'),
                                          ('clean_both', '干净双未见')]])


def describe_attribution(data):
    main = [r for r in data if r['n'] == '24' and r['basis'] == 'pulse']
    tab = []
    for r in main:
        row = [ZH[r['shape']], r['pol'] + (' RT0' if r['state'] == 'rt0' else ''), pct(r['floor_fraction_lower']),
               pct(r['clean_train_repr']), pct(r['budget_gain_fraction']), pct(r['distinct_start_additional_gain_fraction']),
               pct(r['noisy_train_online']), pct(r['noisy_train_best_reached']), pct(r['independent_online_both'])]
        tab.append(row)
    return md_table(['标本', '极化及状态', '材料下限份额', '投影端口差', '继续精修降幅', '换真值起点的额外降幅',
                     '线上带噪拟合', '离线最佳拟合', '线上材料细网双未见'], tab)


def study_outcome(a, inv):
    sel = [r for r in a if r['n'] == '24' and r['basis'] == 'pulse']
    ellipse = next(r for r in sel if (r['shape'], r['pol'], r['state']) == ('ellipse', 'TM', 'pulse'))
    counts = Counter(r['stop'] for r in inv)
    stops = '、'.join(f'{n} 条{why}' for why, n in
                    [('达到步数上限', counts['iteration_limit']), ('达到 CPU 上限', counts['cpu_limit']),
                     ('在测试方向未找到下降', counts['no_descent_in_tested_directions']),
                     ('线搜索耗尽', counts['original_line_search_exhausted'])] if n)
    para = (f"**阶跃椭圆也出现了清楚的初值依赖。** 24² TM 像素在同一份数据和同一原物理目标下，"
            f"线上带噪训练残差为 {pct(ellipse['noisy_train_online'])}，继续精修为 {pct(ellipse['noisy_train_continue'])}，"
            f"从真值投影重启可达 {pct(ellipse['noisy_train_projection'])}。"
            f"这件标本的像素表示下限只占线上连续材料平方误差的 {pct(ellipse['floor_fraction_lower'])}。"
            "材料误差和端口残差的归因分母不同。[@归因数据]")
    follow = (f"同数据共运行 {len(inv)} 条线上轨迹、{len(a)} 个基础配置。实测线上停止为 {stops}。"
              f"线上逐轨迹 CPU 累计 {sum(float(r['cpu_s']) for r in inv):.1f} 秒，"
              "不含共享算子组装、离线评分和参考仿真。这几项分别保存在数据的阶段回执。"
              "[@反演数据]")
    return para, follow


def optimizer_note(data):
    put = lambda r: float(r['distinct_start_additional_gain_fraction'])
    phys = [r for r in data if r['n'] == '24' and r['basis'] == 'pulse']
    most = max(data, key=put)
    positive = sum(float(r['noisy_continue_pg_low']) > 1e-6 for r in data)
    cannot_close = sum(float(r['noisy_continue_pg_high']) > 1e-6 or
                       float(r['noisy_projection_pg_high']) > 1e-6 for r in phys)
    crossings = max(float(r['sampled_segment_peak_over_endpoints']) for r in phys)
    return (f"在全部配置中，额外换真值投影初值的最大收益出现在 {ZH[most['shape']]} {most['pol']} "
            f"{most['n']}² {most['basis']}／{most['state']}，降低了相对原线上残差能量的 {pct(put(most))}。"
            f"从线上端点继续后仍有 {positive}/{len(data)} 个配置的投影梯度下界大于 10⁻⁶。"
            f"24² 像素的两种精修终点有 {cannot_close}/{len(phys)} 对至少一侧未通过 10⁻⁶ 一阶检查。"
            f"两终点的九点可行线段上，最大的端点以上训练残差抬升为 {100*crossings:.2f} 个百分点。"
            "线段结果不能排除其他可行路径。一阶与端口复现支持有限预算和初值依赖的解释，"
            "现有实验不能把超过材料下限的剩余误差全部归给局部极小。[@归因数据] [@重启]")


def ellipse_check(out):
    audit = out/'review'/'ellipse_basin_audit.json'
    segments = []
    if audit.exists():
        receipt = json.loads(audit.read_text())
        run = receipt['records']
        worse = run['noisy_continue']['polished']
        better = run['noisy_projection']['polished']
        segments.append(f"**TM 椭圆的二阶复核。** 用同一 24² 实材料盒和同一带噪复场追加精修，"
                        f"两端点仍分别为 {pct(worse['relative_residual'], 2)} 与 {pct(better['relative_residual'], 2)}。"
                        f"两点有 {worse['n_free']}／{better['n_free']} 个自由像素，"
                        f"投影梯度范数为 {worse['projected_gradient_l2']:.2e}／{better['projected_gradient_l2']:.2e}，"
                        f"自由面 Hessian 最小特征值为 {worse['min_free_eigenvalue']:.2e}／{better['min_free_eigenvalue']:.2e}，"
                        f"最小活动约束乘子为 {worse['min_active_multiplier']:.2e}／{better['min_active_multiplier']:.2e}。"
                        "结合严格互补与方向差分复核，这是两个局部极小及其中一个较差的二阶数值证据。"
                        "这个结论限于该例的离散带噪原目标，未做区间证明。[二阶复核](evidence/ellipse_basin_audit.json)")
        if 'compact' in receipt:
            segments.append("同一个真值投影起点的 40 步端点和追加精修端点都在粗模型的注入噪声球内，"
                            "但连续材料 L² 从 37.0% 升到 84.5%，两份材料相距 0.762 RMS。"
                            "追加精修只把训练误差从 4.68% 降到了 4.65%。"
                            "粗模型的双未见误差也仅从 1.72% 变为 1.79%。"
                            "这个对照给出了观测与材料准则分离的直接例子。[二阶复核](evidence/ellipse_basin_audit.json)")
    replay = out/'review'/'restarter_independent.csv'
    if replay.exists():
        rows = read(replay)
        ellipse = {r['start']: r for r in rows if r['shape']=='ellipse'}
        shell = {r['start']: r for r in rows if r['shape']=='shell'}
        continued = ellipse['noisy_continue']
        projected = ellipse['noisy_projection']
        segments.append(f"在独立 109 点全波模型重放原两次 40 步精修时，TM 椭圆的双未见误差从 "
                        f"{pct(continued['fine_both'])} 变至 {pct(projected['fine_both'])}。"
                        f"TM 闭壳对应从 {pct(shell['noisy_continue']['fine_both'])} 变至 "
                        f"{pct(shell['noisy_projection']['fine_both'])}。"
                        f"闭壳第二个端点在粗模型的带噪拟合只有 {pct(shell['noisy_projection']['train_noisy_coarse'])}，"
                        "独立端口仍保留了显著失配。两组均只读取已存介电图做前向评分。[独立重启重放](evidence/restarter_independent.csv)")
        precise = out/'review'/'ellipse_precise_fine.csv'
        if precise.exists():
            last = next(x for x in read(precise) if x['start']=='noisy_projection')
            segments.append(f"再把同一椭圆追加精修后的材料交给 109 点模型，双未见误差为 "
                            f"{pct(last['fine_both'])}，可与前一份材料的 {pct(projected['fine_both'])} 比较。"
                            f"同一独立模型的带噪训练误差是 {pct(projected['train_noisy_fine'],2)} 与 "
                            f"{pct(last['train_noisy_fine'],2)}，两次都超过 5%。"
                            "[二阶精修的独立端口](evidence/ellipse_precise_fine.csv)")
    return '\n\n'.join(segments)


def geometry_note(data):
    primary = [r for r in data if r['n'] == '24' and r['source'] == 'online']
    shell = [r for r in primary if r['shape'] == 'shell']
    cavities = [float(r['cavity_air_fraction']) for r in shell]
    enclosed = sum(r['cavity_centroid_low_enclosed']=='True' for r in shell)
    gaps = [float(r['gap_and_strips_fraction']) for r in primary if r['shape'] == 'corner_gap']
    tiny = [int(r['sparse_centers_distinct']) for r in primary if r['shape'] == 'sparse']
    gap_range = pct(min(gaps)) if min(gaps) == max(gaps) else f'{pct(min(gaps))}–{pct(max(gaps))}'
    return (f"24² 像素的最低训练误差材料中，闭壳真腔内 εr≤1.6 的面积占 {pct(min(cavities))}–{pct(max(cavities))}。"
            f"在半峰值阈值下，{len(shell)} 个配置中有 {enclosed} 个保留封闭的真腔中心。"
            f"沿薄条轴向，三个极化／状态配置中同时满足两条高介电、缝中低介电的采样比例为 "
            f"{gap_range}。分离小体以 εr≥2.75 定义高介电区，共找到 {min(tiny)}–{max(tiny)}/4 个不同连通体。"
            "[形态计分 CSV](evidence/shape_metrics.csv)")


def subcells(rows, trial):
    if not trial:
        return ''
    base = {(r['shape'], r['pol']): r for r in rows if r['n'] == '32' and r['basis'] == 'pulse' and r['state'] == 'pulse'}
    table = []
    lower = {(x['shape'], x['pol']): x for x in trial if x['pitch']=='73'}
    for r in trial:
        if r['pitch'] != '109':
            continue
        b = base[r['shape'], r['pol']]
        low = lower[r['shape'], r['pol']]
        table.append([ZH[r['shape']], r['pol'], pct(b['material_rel']), pct(r['material_rel']),
                      pct(b['repr_train']), pct(low['train']), pct(r['train']), pct(r['both'])])
    desc = ("### 32² 上的分片线性界面补充试验\n\n"
            "以每格各材料的已知占比和对比水平为离线输入。每个部分占据的格用局部占比梯度估法向，"
            "在格内以面积守恒的直线重建边界。真值几何坐标没有用来定方向。"
            "一条线可能拆不开格内两条薄条边界，条缝保真仍需检查。"
            "像素和分片线性界面先在同一 73 点独立细网比较。分片结果另用 109 点细网复核。"
            "该试验使用真实占比，衡量能表示什么，未把这些先验加给在线反演。"
            "[分片界面 CSV](evidence/subcell_matrix.csv)\n\n")
    conclusion = ("闭壳和分离小体在两极化均进入 5% 以内。尖角细缝的纯投影端口误差在 TE 由 37.3% 降至 6.9%，"
                  "TM 却由 11.2% 升至 22.8%。格内只有一段边，无法同时表达两条同材料界面。"
                  "分离小体仍有 19.9% 的材料 L²，干净端口已低于 0.8%，说明端口合格可以容纳不同几何。"
                  "[分片界面 CSV](evidence/subcell_matrix.csv)\n\n"
                  "![同一粗格面积投影和分片线性界面](figures/subcell-maps.png)")
    return desc + md_table(['标本', '极化', '像素材料 L²', '分片线性材料 L²', '像素训练端口 73',
                            '分片线性训练端口 73', '分片线性训练端口 109', '分片线性双未见 109'], table) + '\n\n' + conclusion


def page(path, body, title):
    content = markdown.markdown(body, extensions=['tables', 'fenced_code', 'toc', 'attr_list'])
    content = content.replace('<table>', '<div class="wide"><table>').replace('</table>', '</table></div>')
    content = content.replace('<img ', '<img loading="lazy" decoding="async" ')
    document = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Inv_SLAM</title><link rel="stylesheet" href="report.css"></head>
<body><header><nav aria-label="研究导航"><a href="index.html">研究报告</a>
<a href="index.html#matching">匹配矩阵</a><a href="index.html#interface">界面</a>
<a href="index.html#inverse">反演</a><a href="handoff.html">交接</a><a href="reproduce.html">复现</a></nav></header>
<main>{content}</main><footer><a href="../experiment_handbook/">Maxwell 实验手册</a>
<a href="{SOURCE}">源码</a><a href="{RELEASE}">冻结数据与复现包</a></footer></body></html>
"""
    path.write_text(document, encoding='utf-8')


def copy_evidence(out, target):
    dst = target / 'evidence'
    dst.mkdir(exist_ok=True)
    names = ('acquisition.json', 'preflight_matrix.csv', 'interface_metrics.csv', 'inverse_metrics.csv',
             'cpu_matched_metrics.csv', 'attribution.csv', 'restart_metrics.csv', 'subcell_matrix.csv',
             'shape_metrics.csv')
    reviews = ('fine_tangent_spectra.csv', 'true_interface_grid_check.json', 'shared_face_control.json',
               'saved_preflight_checks.json', 'saved_inverse_checks.json', 'ellipse_basin_audit.json',
               'restarter_independent.csv', 'ellipse_precise_fine.csv')
    sources = [out / name for name in names]
    sources.extend(out / 'review' / name for name in reviews if (out / 'review' / name).exists())
    sources.append(HERE / 'audit_disk_fine_state.json')
    for source in sources:
        published = dst / source.name
        if source.suffix == '.csv':
            published.write_bytes(source.read_bytes().replace(b'\r\n', b'\n'))
        else:
            shutil.copy2(source, published)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, default=HERE)
    args = p.parse_args()
    out, target = args.input, args.output
    pre = read(out / 'preflight_matrix.csv')
    inverse = read(out / 'inverse_metrics.csv')
    attrib = read(out / 'attribution.csv')
    detail, scope = study_outcome(attrib, inverse)
    parts = dict(OUTCOME=detail, MATCH=matching(pre), OPTIMIZER=optimizer_note(attrib) + '\n\n' + ellipse_check(out)
                 + '\n\n' + scope,
                 SUBCELL=subcells(pre, read(out / 'subcell_matrix.csv')),
                 SPECTRAL=spectral(read(out / 'review/fine_tangent_spectra.csv')),
                 INTERFACE=interface(read(out / 'interface_metrics.csv')), METHOD_TABLE=arm_rows(inverse),
                 ATTR=describe_attribution(attrib), GEOMETRY=geometry_note(read(out / 'shape_metrics.csv')),
                 MATCHED_CPU=matched_observation(read(out / 'cpu_matched_metrics.csv')))
    body = (HERE / 'REPORT_TEMPLATE.md').read_text(encoding='utf-8')
    for key, value in parts.items():
        body = body.replace('{{'+key+'}}', value)
    body = re.sub(r'\[@([^\]]+)\]', lambda hit: '[{}]({})'.format(*LINKS[hit.group(1)]), body)
    (target / 'REPORT_ZH.md').write_text(body, encoding='utf-8')
    page(target / 'index.html', body, '二维 TM／TE 的形状、基函数与反演误差')
    page(target / 'reproduce.html', (HERE / 'REPRODUCE_ZH.md').read_text(), '复现')
    lit = (HERE / 'LITERATURE_ZH.md').read_text().replace('literature/scholarqa_collect.json', f'{SOURCE}/literature/scholarqa_collect.json')
    methods = (HERE / 'INVERSE_METHODS_ZH.md').read_text()
    page(target / 'methods.html', lit + '\n\n' + methods, '方法与文献')
    hand = f"""# 研究交接

引用名为《二维 TM／TE 的形状、基函数与反演误差》，Inv_SLAM，2026-12-02。[可引用正文]({PAGES}) · [冻结复现包]({RELEASE})

- 本组五件材料的十份观测来自真正独立的二维 TM 和 TE 有限体积全波。重新比较算法时复用 `run/obs` 的完整 ID。正文的形状基选择属于这五件单频无耗标本。 [矩阵](index.html#matching)
- 主结论是高斯可用低频材料基，台阶椭圆需要同时查看粗前向，闭壳、尖角细缝和分离小体先受测试基的几何误差下限约束。TE 共享面的零跳没有保证真实轮廓或复端口改善。 [内部场和界面](index.html#interface)
- {len(inverse)} 条合法反演轨迹用相同训练物理端口封存。TM 椭圆 24² 的原带噪目标给出两个严格局部极小的二阶数值证据，未做区间证明。其他配置的重启结果度量初值和预算影响。 [误差归因](evidence/attribution.csv) · [椭圆二阶复核](evidence/ellipse_basin_audit.json)
- 选择一个标本复核时，先打开 `preflight_matrix.csv` 的完整 ID，再比 `preflight/ID.npz` 的复误差向量与 `scored` 的独立细网端口。看真实界面时对应 `interface_metrics.csv` 以及近顶的双网报告。 [复现说明](reproduce.html)

源码中保留扩展形状、阵列和界面采样的入口。若需要独立泛化证据，应给新的边界与噪声划分并另生成没有暴露过的物体。
"""
    (target / 'HANDOFF_ZH.md').write_text(hand, encoding='utf-8')
    page(target / 'handoff.html', hand, '研究交接')
    copy_evidence(out, target)


if __name__ == '__main__':
    main()
