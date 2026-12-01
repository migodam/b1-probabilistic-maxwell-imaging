"""Draw common-scale scientific figures from frozen arrays, without fitting."""

import argparse
import csv
from pathlib import Path
import plistlib
import subprocess
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')

# macOS Font Profiler may omit _items in restricted command sessions.
# The figures use only the bundled DejaVu family.
if sys.platform == 'darwin':
    _system_output = subprocess.check_output

    def _use_bundled_fonts(argv, *args, **kwargs):
        if isinstance(argv, list) and argv[:1] == ['system_profiler'] and 'SPFontsDataType' in argv:
            return plistlib.dumps([{'_items': []}])
        return _system_output(argv, *args, **kwargs)

    with patch.object(subprocess, 'check_output', _use_bundled_fonts):
        import matplotlib.font_manager

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from acquire import obs_id
from coarse import Coarse
from experiment import key, load
from materials import FIELD_SOURCES, K, NOISE, SHAPES, SIDE, TITLES, acquisition, contrast
from preflight import normal_part, tangential_part


BASIS_NAMES = dict(pulse='Pulse', fourier='Fourier 81', haar='Fixed Haar 81', haar_oracle='Oracle Haar 81', rt0='RT0')
COLORS = dict(pulse='#152e48', fourier='#d36a35', haar='#068278', haar_oracle='#8b55a0', rt0='#853a29')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': 'white', 'font.size': 10})


def read(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def finish(fig, directory, name):
    fig.savefig(directory / f'{name}.png', dpi=165, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)


def columns(pol):
    return [('pulse', b, n) for b in BASIS_NAMES if b != 'rt0' for n in (24, 32)] + (
           [('rt0', 'pulse', n) for n in (24, 32)] if pol == 'TE' else [])


def matrix(out, dst):
    rows = read(out / 'preflight_matrix.csv')
    idx = {(r['pol'], r['shape'], r['state'], r['basis'], int(r['n'])): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout='constrained')
    fig.suptitle('Projected-material port mismatch at the two acquisition polarizations', fontsize=17)
    fields = [('repr_train', 'Independent fine model, same geometry basis'),
              ('combined_at109_train', 'Inverse-grid model against fine truth')]
    for i, pol in enumerate(('TM', 'TE')):
        for j, (value, title) in enumerate(fields):
            ax = axes[i, j]
            headers = columns(pol)
            raw = np.array([[float(idx[(pol, shape, *cfg)][value]) for cfg in headers] for shape in SHAPES])
            heat = ax.imshow(raw / NOISE, cmap='magma', norm=LogNorm(vmin=.12, vmax=55), aspect='auto')
            for a, b in np.ndindex(raw.shape):
                z = raw[a, b]
                ax.text(b, a, f'{100*z:.1f}', ha='center', va='center', color='white' if z < .33 else 'black',
                        fontsize=8.5, weight='bold' if z > NOISE else 'normal')
            labels = [f'{BASIS_NAMES[s if s == "rt0" else b]}\n{n}²' for s, b, n in headers]
            ax.set_xticks(range(len(headers)), labels, rotation=38, ha='right', fontsize=7)
            ax.set_yticks(range(len(TITLES)), TITLES)
            ax.set_title(f'{pol}  ·  {title}')
            ax.tick_params(length=0)
    fig.colorbar(heat, ax=axes, shrink=.78, label='Error / 5% noise (cell labels are percent)')
    finish(fig, dst, 'port-matrix')


def spectra(out, dst):
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.4), sharey=True, layout='constrained')
    fig.suptitle('Material Jacobian singular values at the projected materials', fontsize=17)
    for i, pol in enumerate(('TM', 'TE')):
        for j, shape in enumerate(SHAPES):
            ax = axes[i, j]
            source = load(out / 'preflight' / f'{obs_id(shape, pol)}.npz')
            for state, basis, n in columns(pol):
                label = state if state == 'rt0' else basis
                sv = source[f'n{n}_{basis}_{state}_singular']
                ax.plot(np.arange(1, len(sv) + 1), np.maximum(sv, 1e-11), color=COLORS[label], lw=1.4,
                        ls='-' if n == 24 else '--', label=BASIS_NAMES[label] if n == 24 else None)
            ax.axhline(1., color='.55', lw=.8, ls=':')
            ax.set_title(f'{pol} · {TITLES[j]}', fontsize=10)
            ax.set_yscale('log')
            ax.set_xscale('log')
            ax.set_ylim(1e-9, 3e4)
            ax.set_xlim(1, 600)
            ax.grid(alpha=.14)
            if j == 0:
                ax.set_ylabel('Whitened response / unit RMS')
            if i == 1:
                ax.set_xlabel('Singular value index')
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=5, frameon=False)
    finish(fig, dst, 'jacobian-spectra')


def spatial_axis(ax):
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def material_map(ax, material, lo=-1., hi=1.):
    n = round(material.size**.5)
    spatial_axis(ax)
    return ax.imshow(1. + material.reshape(n, n), origin='lower', extent=[lo, hi, lo, hi],
                     cmap='viridis', interpolation='nearest', vmin=1., vmax=7.5)


def material_panels(out, dst):
    axis = np.linspace(-1., 1., 240)
    geometry_fit, ga = plt.subplots(5, 6, figsize=(10.6, 9.6), layout='constrained')
    geometry_fit.suptitle('Continuous permittivity and pre-inversion material projections', fontsize=16)
    titles = ['Fine truth', 'Pulse 24²', 'Pulse 32²', 'Fourier 81', 'Fixed Haar 81', 'Oracle Haar 81']
    for i, shape in enumerate(SHAPES):
        source = load(out / 'preflight' / f'{obs_id(shape,"TM")}.npz')
        maps = [contrast(shape, axis[None, :], axis[:, None])]
        maps.extend(source[f'n{n}_{kind}_material'] for n, kind in [(24, 'pulse'), (32, 'pulse'), (24, 'fourier'),
                                                                      (24, 'haar'), (24, 'haar_oracle')])
        for j, values in enumerate(maps):
            im = material_map(ga[i, j], values)
            if i == 0:
                ga[i, j].set_title(titles[j])
        ga[i, 0].set_ylabel(TITLES[i], fontsize=9)
    geometry_fit.colorbar(im, ax=ga, shrink=.64, label='Relative permittivity')
    finish(geometry_fit, dst, 'material-projections')
    rows = read(out / 'inverse_metrics.csv')
    for pol in ('TM', 'TE'):
        arm_titles = ['Fine truth', 'Pulse24 projection', 'SOM', 'CIE-I', 'DBIM']
        configs = [('pulse', 'som'), ('pulse', 'cie_i'), ('pulse', 'dbim')]
        if pol == 'TE':
            configs += [('rt0', 'dbim')]
            arm_titles += ['RT0 DBIM']
        fig, axes = plt.subplots(5, len(arm_titles), figsize=(len(arm_titles)*1.9, 9.8), layout='constrained')
        fig.suptitle(f'{pol}  ·  Recovered permittivity on 24² pulse material cells', fontsize=17)
        for i, shape in enumerate(SHAPES):
            reference = load(out / 'preflight' / f'{obs_id(shape,pol)}.npz')['n24_pulse_material']
            maps = [contrast(shape, axis[None, :], axis[:, None]), reference]
            annot = [None, None]
            for state, method in configs:
                path = key((shape, pol, 24, state, 'pulse'))
                candidate = min((r for r in rows if r['layout'] == path and r['method'] == method), key=lambda r: float(r['train_noisy']))
                maps.append(load(out / 'online' / path / f'{candidate["name"]}.npz')['m'])
                annot.append(float(candidate['material_rel']))
            for j, values in enumerate(maps):
                im = material_map(axes[i, j], values)
                if i == 0:
                    axes[i, j].set_title(arm_titles[j])
                if annot[j] is not None:
                    axes[i, j].set_xlabel(f'Material L² {annot[j]:.1%}', fontsize=8)
            axes[i, 0].set_ylabel(TITLES[i], fontsize=9)
        fig.colorbar(im, ax=axes, shrink=.63, label='Relative permittivity')
        finish(fig, dst, f'inverse-{pol.lower()}')


def plot_fields(out, dst, shape):
    fig, axes = plt.subplots(4, 4, figsize=(11.5, 10.4), layout='constrained')
    title = TITLES[SHAPES.index(shape)]
    fig.suptitle(f'{title}  ·  Physical source 2', fontsize=17)
    labels = ['Fine truth', 'Fine, same pulse material', 'Cell-centered VIE', 'Shared-normal D RT0']
    for i, pol in enumerate(('TM', 'TE')):
        data = load(out / 'preflight' / f'{shape}_{pol}_fields.npz')
        axis = data['axis']
        source_index = np.flatnonzero(data['sources'] == 2)[0]
        for j, field in enumerate(('E', 'D')):
            row = axes[i * 2 + j]
            variants = ['truth', 'same_material_fine', 'pulse'] + (['rt0'] if pol == 'TE' else [])
            values = [np.linalg.norm(data[f'{q}_raster_{field}'][..., source_index], axis=1) for q in variants]
            limit = np.quantile(np.concatenate(values), .985)
            for k, (ax, value) in enumerate(zip(row, values)):
                im = ax.imshow(value.reshape(len(axis), -1), extent=[axis[0], axis[-1], axis[0], axis[-1]],
                               origin='lower', cmap='magma', vmin=0, vmax=limit)
                eps = data['raster_eps']
                ax.contour(axis, axis, eps, [1.5], linewidths=.5, colors='#ebf1fa', alpha=.77)
                spatial_axis(ax)
                if i == 0 and j == 0 or i == 1 and j == 0:
                    ax.set_title(labels[k], fontsize=9)
            row[0].set_ylabel(f'{pol} · |{field}|')
            if pol == 'TM':
                row[3].set_axis_off()
            fig.colorbar(im, ax=row, shrink=.7, label='Incident amplitude units')
    finish(fig, dst, f'{shape}-fields')


def plot_jumps(out, dst, shape):
    fig, axes = plt.subplots(4, 3, figsize=(9.8, 11.8), layout='constrained')
    fig.suptitle(f'{TITLES[SHAPES.index(shape)]}  ·  Two-sided complex field differences', fontsize=16)
    comparisons = [('TE', 'D', normal_part, r'TE $Delta D_n$'), ('TE', 'E', normal_part, r'TE $Delta E_n$'),
                   ('TM', 'E', tangential_part, r'TM $Delta E_z$'), ('TM', 'D', tangential_part, r'TM $Delta D_z$')]
    for i, (pol, field, projection, label) in enumerate(comparisons):
        data = load(out / 'preflight' / f'{shape}_{pol}_fields.npz')
        xy, nv = data['coords'], data['normal']

        def get(name):
            delta = data[f'{name}_true_plus_{field}'] - data[f'{name}_true_minus_{field}']
            return projection(delta, nv, pol)

        g = get('truth')
        third = 'rt0' if pol == 'TE' else 'same_material_fine'
        vals = [np.sqrt(np.mean(abs(x)**2, axis=1)) for x in (g, get('pulse') - g, get(third) - g)]
        upper = max(np.quantile(np.concatenate(vals), .985), 1e-3)
        for j, (ax, by) in enumerate(zip(axes[i], vals, strict=True)):
            im = ax.scatter(*xy.T, c=by, s=7, cmap='inferno', vmin=0, vmax=upper, edgecolors='none')
            ax.set_xlim(-.83, .83)
            ax.set_ylim(-.69, .69)
            spatial_axis(ax)
            if i in (0, 2):
                ax.set_title(['Fine-reference difference', 'VIE error', 'RT0 error' if pol == 'TE' else 'Fine pulse error'][j], fontsize=9)
        axes[i, 0].set_ylabel(label)
        fig.colorbar(im, ax=axes[i], shrink=.78, label='Three-source RMS')
    finish(fig, dst, f'{shape}-interface')


def plot_near_tips(out, dst):
    shapes = ('shell', 'corner_gap')
    paths = [out/'review'/f'{shape}_TE_interface_grids.npz' for shape in shapes]
    if not all(p.exists() for p in paths):
        return
    theta, rx, rx_pol, _, _ = acquisition()
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.7), layout='constrained')
    fig.suptitle('TE normal displacement close to geometric vertices', fontsize=16)
    names = ('Fine-reference difference', 'Cell-centered VIE error', 'Shared-face RT0 error')
    for i, (shape, path) in enumerate(zip(shapes, paths, strict=True)):
        data = load(path)
        m = load(out/'preflight'/f'{obs_id(shape,"TE")}.npz')['n24_pulse_material']
        xy, nv = data['near_vertex_xy'], data['near_vertex_normal']
        offsets = (2./109.)*nv
        exact = data['near_vertex_109_D']
        truth = normal_part(exact[:, 1]-exact[:, 0], nv, 'TE')
        values = [truth]
        for state in ('pulse', 'rt0'):
            model = Coarse('TE', 24, SIDE, K, theta[FIELD_SOURCES], rx, rx_pol, method=state)
            solution = model.forward(m)
            minus = model.sample(m, solution, xy-offsets)[1]
            plus = model.sample(m, solution, xy+offsets)[1]
            values.append(normal_part(plus-minus, nv, 'TE') - truth)
        power = [np.sqrt(np.mean(abs(z)**2, axis=1)) for z in values]
        limit = np.quantile(np.concatenate(power), .985)
        for j, ax in enumerate(axes[i]):
            frame = np.linspace(-.77, .77, 240)
            body = contrast(shape, frame[None,:], frame[:,None])
            ax.contour(frame, frame, body, [.2], colors='#afbbc5', linewidths=.5)
            artist = ax.scatter(*xy.T, c=power[j], vmin=0, vmax=limit, cmap='inferno', s=16,
                                linewidths=.2, edgecolors='#8798a8', zorder=3)
            ax.set_xlim(-.78, .78)
            ax.set_ylim(-.64, .64)
            spatial_axis(ax)
            if i == 0:
                ax.set_title(names[j], fontsize=9)
        axes[i, 0].set_ylabel(TITLES[SHAPES.index(shape)], fontsize=9)
        fig.colorbar(artist, ax=axes[i], shrink=.76, label='Three-source RMS')
    finish(fig, dst, 'near-tips-interface')


def attribution(out, dst):
    rows = [r for r in read(out / 'attribution.csv') if r['n'] == '24' and r['basis'] == 'pulse']
    groups = [('TM', 'pulse', 'TM pulse'), ('TE', 'pulse', 'TE E-VIE'), ('TE', 'rt0', 'TE RT0')]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5), layout='constrained')
    fig.suptitle('The material floor and the reducible training error measure different things', fontsize=16)
    for i, (pol, state, label) in enumerate(groups):
        sort = {r['shape']: r for r in rows if r['pol'] == pol and r['state'] == state}
        y = np.arange(5) + (i - 1) * .23
        floor = np.array([float(sort[s]['floor_fraction_lower']) for s in SHAPES])
        budget = np.array([float(sort[s]['budget_gain_fraction']) for s in SHAPES])
        alternate = np.array([float(sort[s]['distinct_start_additional_gain_fraction']) for s in SHAPES])
        color = ['#1c527a', '#d07445', '#399589'][i]
        axes[0].barh(y, floor, height=.19, color=color, label=label)
        axes[1].barh(y, budget, height=.19, color=color, alpha=.95)
        axes[1].barh(y, alternate, left=budget, height=.19, color=color, alpha=.45)
    for ax in axes:
        ax.set_yticks(np.arange(5), TITLES)
        ax.set_xlim(0, 1.)
        ax.set_xticks(np.arange(0, 1.01, .2), [f'{v:.0%}' for v in np.arange(0, 1.01, .2)])
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.2)
    axes[0].set_title('Share of squared material error forced by the grid')
    axes[1].set_title('Share of squared noisy fit removed offline')
    axes[1].set_xlabel('Dark: continuation   Light: additional gain from projection start', fontsize=9)
    axes[0].legend(ncols=3, fontsize=8, loc='lower center')
    finish(fig, dst, 'error-attribution')


def subcell_maps(out, dst):
    shapes = ('shell', 'corner_gap', 'sparse')
    fig, axes = plt.subplots(3, 3, figsize=(8.6, 8.9), layout='constrained')
    fig.suptitle('What a cellwise linear interface changes at 32²', fontsize=15)
    names = ('Continuous truth', 'Area-average pulse', 'Cellwise linear interface')
    for i, shape in enumerate(shapes):
        poly = load(out/'subcell'/f'{obs_id(shape,"TM")}.npz')
        rect = load(out/'preflight'/f'{obs_id(shape,"TM")}.npz')
        for j, value in enumerate((poly['exact'], rect['n32_pulse_material'], poly['reconstructed'])):
            im = material_map(axes[i, j], value)
            if i == 0:
                axes[i, j].set_title(names[j], fontsize=9)
        axes[i, 0].set_ylabel(TITLES[SHAPES.index(shape)], fontsize=9)
    fig.colorbar(im, ax=axes, shrink=.65, label='Relative permittivity')
    finish(fig, dst, 'subcell-maps')


def ellipse_basin(out, dst):
    folder = out/'scored'/'ellipse_TM_n24_pulse_pulse'
    path = load(folder/'predictions.npz')
    axis = np.linspace(-1., 1., 240)
    original = contrast('ellipse', axis[None, :], axis[:, None])
    continuation = load(folder/'noisy_continue.npz')['m']
    oracle = load(folder/'noisy_projection.npz')['m']
    materials = [original, continuation, oracle]
    titles = ['Continuous truth', 'Continue online material', 'Start at truth projection']
    refined_path = out/'review'/'ellipse_basin_arrays.npz'
    refined = load(refined_path) if refined_path.is_file() else None
    if refined is not None:
        materials.append(refined['noisy_projection_polished_m'])
        titles.append('Further port-only refinement')
    fig = plt.figure(figsize=(2.7*len(materials), 6.8), layout='constrained')
    slots = fig.add_gridspec(2, len(materials), height_ratios=(1.3, 1.))
    fig.suptitle('TM ellipse  ·  Same 24² pulse material box and noisy ports', fontsize=16)
    plots = []
    for j, (m, name) in enumerate(zip(materials, titles, strict=True)):
        ax = fig.add_subplot(slots[0, j])
        im = material_map(ax, m)
        ax.set_title(name, fontsize=10)
        plots.append(ax)
    fig.colorbar(im, ax=plots, shrink=.8, label='Relative permittivity')
    guide = fig.add_subplot(slots[1, :])
    guide.plot(path['segment_t'], path['segment_train']*100, 'o-', color=COLORS['pulse'], lw=1.8, label='Original endpoints')
    if refined is not None:
        guide.plot(refined['segment_t'], refined['segment_train']*100, '--', color=COLORS['haar'],
                   lw=1.6, label='Second-order audited endpoints')
    guide.set_xlabel('Feasible line, continued material → projection-start material')
    guide.set_ylabel('Noisy training residual (%)')
    guide.axhline(5., color='#b76c4a', ls=':', lw=1, label='5% noise')
    guide.grid(alpha=.2)
    guide.legend(frameon=False, loc='lower left')
    finish(fig, dst, 'ellipse-basin')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--figures', type=Path, default=Path(__file__).parent / 'figures')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    out, dst = args.input, args.figures
    dst.mkdir(parents=True, exist_ok=True)
    matrix(out, dst)
    spectra(out, dst)
    for shape in ('shell', 'corner_gap'):
        plot_fields(out, dst, shape)
        plot_jumps(out, dst, shape)
    plot_near_tips(out, dst)
    if not args.preflight_only:
        material_panels(out, dst)
        attribution(out, dst)
        subcell_maps(out, dst)
        ellipse_basin(out, dst)


if __name__ == '__main__':
    main()
