"""Compare the paired 3D short-code control with its equal-time full array."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from acquire import HERE


CASE = 'p4_k10_r2_l0_s95'
REFERENCE = 'full_s95'


def render(evidence, path):
    with (evidence/'pattern_sensitivity.csv').open() as f:
        short = {int(r['object_index']): r for r in csv.DictReader(f) if r['condition'] == CASE}
    with (evidence/'scored_objects.csv').open() as f:
        full = {int(r['object_index']): r for r in csv.DictReader(f)
                if r['kind'] == '3d' and r['condition'] == REFERENCE}
    with np.load(evidence/'predictions_3d.npz') as data, np.load(evidence/'pattern_sensitivity.npz') as replay:
        truth = data['truth']
        axes = data['axes']
        true_coord = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
        fields = [truth, data['x'][data['condition'] == REFERENCE],
                  np.stack([replay[f'{CASE}__{i:02d}_x'].reshape(truth.shape[1:]) for i in range(6)])]
    fig = plt.figure(figsize=(13.3, 12.2))
    grids = fig.add_gridspec(6, 13, left=.035, right=.94, top=.87, bottom=.07,
                            width_ratios=(2.55, 1, 1, 1, .20, 1, 1, 1, .20, 1, 1, 1, .10),
                            hspace=.37, wspace=.10)
    for index, name in enumerate(('Material truth', 'Ideal 12-port VNA', '4 ports + 10 patterns')):
        fig.text((.34, .584, .821)[index], .910, name, ha='center', fontsize=15, weight='bold')
    fig.text(.035, .974, 'Single PEC plane · 95 dB reference SNR',
             fontsize=23, weight='bold', va='top')
    fig.text(.035, .936, '12 s acquisition · 2 Ω on resistance · 0 dB extra reflection loss · 45 material evaluations',
             fontsize=11.5, color='#415966')
    for i, specimen in enumerate(truth):
        middle = np.sum(true_coord*specimen[..., None], axis=(0, 1, 2))/np.sum(specimen)
        a, b, c = [int(np.argmin(np.abs(ax-x))) for ax, x in zip(axes, middle)]
        row = short[i]
        ax = fig.add_subplot(grids[i, 0])
        ax.axis('off')
        name = ' '.join(row['specimen'].split('_')).replace('offset unequal spheres', 'unequal spheres')
        ax.text(0., .76, f'{i+1:02d}  {name}', va='center', fontsize=11.2, weight='bold')
        for j, (label, r) in enumerate((('12-port', full[i]), ('4-port', row))):
            ax.text(0., .48-j*.23, f"{label}  {float(r['rel_l2']):.3f} / {float(r['iou']):.3f}",
                    va='center', fontsize=10.2, color='#263e4c')
        color = '#12644e' if row['near_full'] == 'True' else '#873a2d'
        ax.text(0., .01, 'Joint gate met' if row['near_full'] == 'True' else 'Joint gate missed',
                color=color, fontsize=9.5, va='bottom')
        for x, panels in enumerate(fields):
            volume = panels[i]
            for t, (sl, label) in enumerate(zip((volume[:, :, c].T, volume[:, b, :].T, volume[a, :, :].T),
                                                ('xy', 'xz', 'yz'))):
                plot = fig.add_subplot(grids[i, x*4+1+t])
                view = plot.imshow(sl, origin='lower', vmin=0, vmax=4, cmap='cividis', interpolation='nearest')
                plot.axis('off')
                if i == 0:
                    plot.set_title(label, fontsize=10, color='#415966', pad=2)
    bar = fig.add_subplot(grids[:, -1])
    fig.colorbar(view, cax=bar, ticks=(0, 1, 2, 3, 4), label='Dielectric contrast χ')
    fig.text(.035, .04, 'Three orthogonal planes at each truth centroid. Numeric labels show whole-volume relative L2 / IoU.',
             fontsize=10, color='#415966')
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'evidence')
    parser.add_argument('--output', type=Path, default=HERE/'figures'/'short_code_3d.png')
    args = parser.parse_args()
    render(args.evidence, args.output)
