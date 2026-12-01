"""Render the physical and CIE objective slices from their saved CSVs."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


CASES = {'weak_dual': 'Weak dual', 'austria': 'Austria', 'strong_weak': 'Strong + weak',
         'closed_shell': 'Closed shell', 'open_cavity': 'Open cavity', 'graded_core': 'Graded core'}
APERTURES = {'full': 'Full aperture · 16 Tx × 32 Rx', 'half': 'Half aperture · 8 Tx × 16 Rx'}
OBJECTIVES = {'physical': ('Full-wave data objective', '#222936'),
              'cie_hard': ('Hard-Locked CIE', '#b74131'), 'cie_soft': ('Soft-Visible CIE', '#246c99')}
METHODS = {'tsom': 'TSOM', 'csi': 'CSI', 'cie_hard': 'Hard-Locked CIE',
           'cie_soft': 'Soft-Visible CIE', 'dbim': 'DBIM'}


def read_groups(path):
    grouped = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            key = tuple(row[column] for column in ('path', 'case', 'aperture', 'objective'))
            grouped[key].append(row)
    return grouped


def add_curve(ax, objective, samples, extrema):
    label, color = OBJECTIVES[objective]
    points = sorted((float(row['alpha']), float(row['value'])) for row in samples)
    alpha, values = np.array(points).T
    style = (0, (2.5, 2.0)) if objective == 'cie_hard' else '-'
    ax.plot(alpha, values, color=color, lw=1.7, ls=style, label=label, zorder=3)
    for kind, marker in (('min', 'o'), ('max', '^')):
        for verified, face in (('True', color), ('False', '#ffffff')):
            points = [(float(row['alpha']), float(row['value'])) for row in extrema
                      if row['kind'] == kind and row['sign_reversal_verified'] == verified]
            if points:
                x, y = np.array(points).T
                size = 24 if objective == 'cie_hard' else 35
                ax.scatter(x, y, marker=marker, s=size, edgecolor=color, facecolor=face, linewidth=0.9,
                           clip_on=False, zorder=4)


def plotted_curves(samples, path, cases, apertures):
    for case in cases:
        for aperture in apertures:
            for objective in OBJECTIVES:
                yield objective, samples[path, case, aperture, objective]


def objective_bounds(samples, path, cases, apertures):
    ranges = defaultdict(list)
    for objective, rows in plotted_curves(samples, path, cases, apertures):
        kind = 'physical' if objective == 'physical' else 'cie'
        ranges[kind].extend(float(row['value']) for row in rows if float(row['value']) > 0)
    return {kind: (min(values) / 1.4, max(values) * 1.4) for kind, values in ranges.items()}


def plot_path(samples, extrema, path, cases, apertures, output):
    has_cie = any(objective != 'physical' and rows for objective, rows in
                  plotted_curves(samples, path, cases, apertures))
    pairs = 2 if has_cie else 1
    columns = pairs * len(apertures)
    titles = ['Physical Φ', 'Profiled CIE ℒ'] if has_cie else ['Physical Φ']
    bounds = objective_bounds(samples, path, cases, apertures)
    height = 2.03 * len(cases) + 2.63
    fig, axes = plt.subplots(len(cases), columns, figsize=(3.22 * columns + 0.80, height),
                             squeeze=False)
    fig.patch.set_facecolor('#ffffff')
    fig.subplots_adjust(left=0.108, right=0.986, bottom=1.04 / height, top=1 - 1.47 / height,
                         wspace=0.44, hspace=0.67)
    if path == 'radial':
        title = 'Scaling the true material'
        subtitle = r'$\chi(\alpha)=\alpha\,\chi_{true}$   ·   Original frequency, $32\times32$ forward model'
        xlabel = 'Contrast multiplier α'
        upper, truth = 1.5, 1.0
    else:
        title = 'From the true material to a failed reconstruction'
        subtitle = r'$\chi(\alpha)=(1-\alpha)\,\chi_{true}+\alpha\,\chi_{false}$   ·   Original frequency, $32\times32$ forward model'
        xlabel = 'Chord parameter α'
        upper, truth = 1.0, 0.0
    fig.text(0.108, 1 - 0.25 / height, title, color='#1a202b', fontsize=19, fontweight='bold', va='top')
    fig.text(0.108, 1 - 0.61 / height, subtitle, color='#464e5b', fontsize=10.0, va='top')
    for j, aperture in enumerate(apertures):
        start = axes[0, j * pairs].get_position().x0
        end = axes[0, (j + 1) * pairs - 1].get_position().x1
        fig.text((start + end) / 2, 1 - 1.03 / height, APERTURES[aperture], fontsize=10.5, fontweight='bold',
                 color='#222936', ha='center')
    for i, case in enumerate(cases):
        axes[i, 0].annotate(CASES[case], xy=(-0.39, 0.5), xycoords='axes fraction', ha='right',
                            va='center', rotation=90, fontsize=9.2, fontweight='bold', color='#222936')
        for j, aperture in enumerate(apertures):
            physical_key = path, case, aperture, 'physical'
            physical_rows = samples[physical_key]
            for column, objective_group in enumerate((('physical',), ('cie_soft', 'cie_hard'))[:pairs]):
                ax = axes[i, j * pairs + column]
                if i == 0:
                    ax.set_title(titles[column], color='#222936', fontsize=9.8, pad=7)
                if not physical_rows:
                    ax.set_axis_off()
                    if column == 0:
                        ax.text(0, 0.5, 'No step-200 candidate\nmet the failure rule', transform=ax.transAxes,
                                va='center', fontsize=8.5, color='#586574')
                    continue
                for objective in objective_group:
                    key = path, case, aperture, objective
                    if samples[key]:
                        add_curve(ax, objective, samples[key], extrema[key])
                if path == 'radial':
                    endpoint = max(physical_rows, key=lambda row: float(row['alpha']))
                    max_material = float(endpoint['max_material'])
                    if max_material > 6:
                        ax.axvspan(6 * upper / max_material, upper, color='#f4e8de', zorder=0)
                ax.axvline(truth, color='#8d98a8', lw=0.8, ls=(0, (3, 2)), zorder=1, clip_on=False)
                ax.set_xlim(-0.015 * upper, 1.015 * upper)
                ax.set_xticks(np.linspace(0, upper, 4 if path == 'radial' else 5))
                ax.set_yscale('log')
                kind = 'physical' if column == 0 else 'cie'
                ax.set_ylim(*bounds[kind])
                ax.grid(axis='y', color='#e3e7ed', lw=0.7)
                ax.tick_params(axis='both', labelsize=7.7, length=2.7, color='#8d98a8', labelcolor='#404957')
                ax.tick_params(axis='y', which='minor', labelsize=7.7, labelcolor='#404957')
                ax.spines[['top', 'right']].set_visible(False)
                ax.spines[['bottom', 'left']].set_color('#bcc5d0')
                if path == 'chord' and column == 0:
                    method = physical_rows[0]['endpoint_method']
                    ax.text(0.98, 0.93, f'Endpoint · {METHODS[method]}', transform=ax.transAxes, ha='right',
                            va='top', fontsize=7.1, color='#586574',
                            bbox={'facecolor': 'white', 'alpha': 0.88, 'edgecolor': 'none', 'pad': 1.1})
    fig.text(0.54, 0.74 / height, xlabel, color='#293343', fontsize=10, ha='center')
    displayed = tuple(OBJECTIVES) if has_cie else ('physical',)
    legend = [Line2D([0], [0], lw=1.7, color=OBJECTIVES[key][1], label=OBJECTIVES[key][0],
                     ls='--' if key == 'cie_hard' else '-') for key in displayed]
    legend += [Line2D([0], [0], marker='o', ms=5, ls='', color='#46515f', label='Minimum (− to + slope)'),
               Line2D([0], [0], marker='^', ms=5, ls='', color='#46515f', label='Maximum (+ to − slope)'),
               Line2D([0], [0], lw=0.9, ls='--', color='#8d98a8', label='True material')]
    fig.legend(handles=legend, fontsize=8.3, frameon=False, loc='lower center', bbox_to_anchor=(0.54, 0.40 / height),
               ncols=6 if columns == 4 else 3, handlelength=1.7)
    note = ('Markers show interior sign reversals. Shading marks the radial domain beyond the online contrast bound.'
            if path == 'radial' else 'Markers show interior sign reversals. Endpoint labels identify the failed reconstruction.')
    scales = 'Physical Φ uses one Frobenius normalization. CIE sums source-normalized data and state costs.' if has_cie else ''
    fig.text(0.54, 0.16 / height, f'{scales}\n{note}', color='#586574', fontsize=7.8, ha='center')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--input', type=Path, help='Directory containing samples.csv and extrema.csv')
    parser.add_argument('--output', type=Path, help='Destination directory for panel figures')
    args = parser.parse_args()
    input_dir = args.input or args.root / 'results' / 'slices'
    output_dir = args.output or args.root / 'figures'
    samples = read_groups(input_dir / 'samples.csv')
    extrema = read_groups(input_dir / 'extrema.csv')
    cases = [case for case in CASES if any(key[1] == case for key in samples)]
    apertures = [aperture for aperture in APERTURES if any(key[2] == aperture for key in samples)]
    paths = [path for path in ('radial', 'chord') if any(key[0] == path for key in samples)]
    for path in paths:
        plot_path(samples, extrema, path, cases, apertures, output_dir / f'slices_{path}.png')


if __name__ == '__main__':
    main()
