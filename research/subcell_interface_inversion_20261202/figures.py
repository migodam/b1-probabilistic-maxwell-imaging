"""Plot the fixed forward accuracy scales and the common physical material maps."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from anatomy import raster
from judge import BLIND_OBJECTS, load_rows, PROPOSED, REQUIRED_TE_CONTROLS
from study_data import RUN, read_arrays

from materials import SHAPES, cell_geometry, contrast


NAMES = dict(zip(SHAPES, ('Gaussian', 'Ellipse', 'Closed shell', 'Sharp corner / gap', 'Separated bodies'), strict=True))
ARMS = ('pulse32_cie_i', 'pulse32_dbim', 'rt032_cie_i', 'rt032_dbim', 'pulse64_dbim',
        'subcell32_iso_dbim', PROPOSED)
LABEL = dict(zip(ARMS, ('Pulse 32²\nCIE-I', 'Pulse 32²\nDBIM', 'RT0 32²\nCIE-I',
                          'RT0 32²\nDBIM', 'Pulse 64²\nDBIM', 'Scalar cut 32²\nDBIM',
                          'Tensor cut 32²\nDBIM'), strict=True))
COLORS = ('#8b5570', '#6a568a', '#bd7d3b', '#4a8daf', '#087060', '#d2a834')


def style():
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
                         'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 160,
                         'savefig.facecolor': 'white'})


def compact_archive(run, shape, pol):
    return run / 'fine_projected_subcell' / f'{shape}_{pol}_r3_q2_m1_four_by_four.npz'


def forward_index(run):
    baseline = {(q['shape'], q['pol'], q['formulation'], int(q['n'])): q
                for q in load_rows(run / 'stage1a_native_qualified.csv')}
    projection = {(q['shape'], q['pol'], int(q['n'])): q
                  for q in load_rows(run / 'stage1a_fine_pulse.csv')}
    sub = {(q['shape'], q['pol']): q for q in load_rows(run / 'fine_projected_r3_q2_m1.csv')}
    return baseline, projection, sub


def forward_figure(run, out):
    baseline, projection, sub = forward_index(run)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), sharey=True, layout='constrained')
    for i, pol in enumerate(('TE', 'TM')):
        for j, (part, subfield_label) in enumerate((('train', 'Clean fitted ports'), ('both', 'Double holdout'))):
            ax = axes[i, j]
            for idx, shape in enumerate(SHAPES):
                series = [float(projection[shape, pol, 32][part]), float(baseline[shape, pol, 'pulse', 32][part])]
                rt0 = baseline.get((shape, pol, 'rt0', 32))
                series.append(float(rt0[part]) if rt0 else np.nan)
                series.extend((float(baseline[shape, pol, 'pulse_fft', 64][part]),
                               float(sub[shape, pol]['total_' + part]), float(sub[shape, pol]['material_' + part])))
                ax.scatter(idx+np.linspace(-.30, .30, len(series)), np.asarray(series)*100,
                           c=COLORS, s=33, edgecolors='white', linewidths=.55, zorder=4)
            ax.grid(axis='y', color='0.88', lw=.6, zorder=0)
            ax.axhspan(5, 8, color='#d9f0e9', alpha=.6, zorder=0)
            ax.axhline(5, color='#44786b', lw=.8, linestyle=':')
            ax.axhline(8, color='#44786b', lw=.8, linestyle='--')
            labels = [NAMES[s].replace(' / ', '\n/ ').replace('Separated bodies', 'Separated\nbodies')
                      for s in SHAPES]
            ax.set(yscale='log', ylim=(.04, 140), xticks=np.arange(len(SHAPES)),
                   xticklabels=labels, xlim=(-.48, 4.48))
            ax.set_title(f'{pol} · {subfield_label}', loc='left')
            if j == 0:
                ax.set_ylabel('Complex scattering error (%)')
    elements = [plt.Line2D([], [], marker='o', linestyle='none', color=c, label=label) for c, label in zip(
        COLORS, ('Pulse 32² material, FVM', 'Pulse 32² VIE', 'Pulse 32² RT0', 'Pulse 64² VIE',
                 'Tensor cut 32², compact state', 'Tensor cut material, FVM'), strict=True)]
    fig.legend(handles=elements, loc='outside upper center', ncol=3, frameon=False, fontsize=9)
    fig.savefig(out / 'forward-ports.png')
    plt.close(fig)


def draw_material(ax, epsilon, axis):
    return ax.imshow(epsilon, origin='lower', cmap='viridis', norm=Normalize(1, 7.5),
                     interpolation='nearest', extent=(-1, 1, -1, 1))


def projection_figure(run, out):
    fig, axes = plt.subplots(len(SHAPES), 3, figsize=(8, 11.8), layout='constrained')
    common = raster(512)
    for i, shape in enumerate(SHAPES):
        material = read_arrays(compact_archive(run, shape, 'TE'))
        obs = f'bp2_20261202_{shape}_TE_pw18x36_train12x24_noise05'
        pulse_path = run / 'stage1a_fine_pulse' / f'{obs}_n32.npz'
        pulse = cell_geometry(read_arrays(pulse_path, ('material',))['material'])
        truth = 1 + contrast(shape, common[None, :], common[:, None])
        pixels = pulse(common[None, :], common[:, None])[0]
        for j, values in enumerate((truth, pixels, material['eps'])):
            plotted = draw_material(axes[i, j], values, common)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(NAMES[shape])
    for ax, title in zip(axes[0], ('Reference', 'Best 32² pixel projection', 'Reconstructed cut, 32²'), strict=True):
        ax.set_title(title)
    fig.colorbar(plotted, ax=axes.ravel().tolist(), label=r'Relative permittivity $\epsilon_r$', shrink=.72)
    fig.savefig(out / 'projection-materials.png')
    plt.close(fig)


def field_figure(run, out):
    atlas = []
    for shape in BLIND_OBJECTS:
        path = run / 'forward_oracle_compact_all' / f'{shape}_TE_r3_q2_m1_four_by_four.npz'
        arrays = read_arrays(path, ('sample_xy', 'sample_source_ids', 'native_e', 'native_d',
                                    'reference_e', 'reference_d'))
        n = round(arrays['sample_xy'].shape[0] ** .5)
        source = int(arrays['sample_source_ids'][0])
        maps = [np.linalg.norm(arrays[key][..., 0], axis=1).reshape(n, n)
                for key in ('reference_e', 'native_e', 'reference_d', 'native_d')]
        atlas.append((shape, maps))
    scales = [max(np.max(dataset[i]) for _, dataset in atlas for i in (first, first + 1)) for first in (0, 2)]
    fig, axes = plt.subplots(len(atlas), 4, figsize=(11, 8.8), layout='constrained')
    samples = []
    for i, (shape, panels) in enumerate(atlas):
        for j, panel in enumerate(panels):
            subs = axes[i, j]
            rendered = subs.imshow(panel, origin='lower', cmap='magma', vmin=0, vmax=scales[j//2],
                                   interpolation='nearest', extent=(-1, 1, -1, 1))
            subs.set_xticks([])
            subs.set_yticks([])
            if i == 0 and j in (0, 2):
                samples.append(rendered)
        axes[i, 0].set_ylabel(NAMES[shape])
    for panel, title in zip(axes[0], ('109 ppw |E|', 'Compact |E|', '109 ppw |D|', 'Compact |D|'), strict=True):
        panel.set_title(title)
    for i, plotted in enumerate(samples):
        fig.colorbar(plotted, ax=axes[:, 2*i:2*i+2].ravel().tolist(), location='bottom', shrink=.85)
    fig.suptitle(f'TE total-field magnitude, source {source}', x=.03, ha='left')
    fig.savefig(out / 'forward-te-fields.png')
    plt.close(fig)


def blind_index(run):
    source = json.loads((run / 'stage1b_primary.json').read_text())['prefixes']
    return {(r['shape'], r['method']): r for r in source
            if r['pol'] == 'TE' and r['metric'] == 'wall' and r['budget_s'] == 45.
            and r['allocation'] == 'born'}


def blind_maps(run, out):
    scores = blind_index(run)
    fig, axes = plt.subplots(len(BLIND_OBJECTS), len(ARMS) + 1, figsize=(16.7, 7.4), layout='constrained')
    common = raster(512)
    for i, shape in enumerate(BLIND_OBJECTS):
        truth = 1 + contrast(shape, common[None, :], common[:, None])
        plotted = draw_material(axes[i, 0], truth, common)
        axes[i, 0].set_ylabel(NAMES[shape])
        for j, method in enumerate(ARMS, 1):
            ax = axes[i, j]
            r = scores.get((shape, method))
            if r is None:
                ax.text(.5, .5, 'No audited\ncandidate', transform=ax.transAxes, ha='center', va='center')
                continue
            estimate = read_arrays((run / r['raw_data']).with_suffix('.npz'), ('eps',))['eps']
            plotted = draw_material(ax, estimate, common)
            ax.contour(common, common, truth, levels=[2.75], colors='white', linewidths=.36,
                       linestyles='dashed', alpha=.85)
            ax.set_xlabel(f"L² {r['material_L2']:.0%}  /  holdout {r['fine_both']:.0%}", fontsize=8)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], ('Reference', *(LABEL[m] for m in ARMS)), strict=True):
        ax.set_title(title, fontsize=10)
    fig.colorbar(plotted, ax=axes.ravel().tolist(), label=r'$\epsilon_r$', shrink=.72)
    fig.savefig(out / 'blind-te-materials.png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    style()
    forward_figure(args.run, args.out)
    projection_figure(args.run, args.out)
    field_figure(args.run, args.out)
    if args.blind:
        blind_maps(args.run, args.out)


if __name__ == '__main__':
    main()
