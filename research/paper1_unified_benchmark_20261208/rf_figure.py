"""Figure 1, calibrated RF transfer and the compensation trade-off."""

from itertools import combinations
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
MPL_CACHE = HERE.parents[1] / '.artifacts/paper1_unified_benchmark_20261208/rf/mpl'
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(MPL_CACHE)

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, ScalarFormatter
import numpy as np

from rf_observation import DEFAULT_DIRECTORY, REGIMES


BLUE, TEAL, PURPLE, AMBER, SLATE = '#0B5CAD', '#0F9D8A', '#7C3AED', '#D97706', '#64748B'
INK, MUTED, ICE, GRID = '#1E293B', '#526377', '#EFF6FF', '#DCE6F2'
RUSSET = '#963F26'
MODELS = (
    ('oracle', 'Known RF and shunt', INK),
    ('stale_solt', 'Stale SOLT', SLATE),
    ('per_port_refresh', 'Per-port refresh', AMBER),
    ('shared_m_seven', 'Seven-state plug-in', PURPLE),
    ('native_five', 'Fixed 5+1', BLUE),
    ('four_0p5', '4+1, 0.5% tolerance', SLATE),
    ('four_1p0', '4+1, 1% tolerance', SLATE),
    ('shallow', 'Shallow series', RUSSET),
    ('shallow_profile', 'Shallow + tail fit', RUSSET),
    ('deep_plain', 'Deep, no compensation', BLUE),
    ('deep_fixed', 'Deep, fixed protection', TEAL),
    ('deep_adaptive', 'Deep, adaptive', PURPLE),
)
DEEP = (('deep_plain', 'Uncompensated', BLUE, 'o'),
        ('deep_fixed', 'Fixed protection', TEAL, 's'),
        ('deep_adaptive', 'Adaptive', PURPLE, 'D'))


def style():
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8., 'mathtext.fontset': 'stix',
                         'axes.labelsize': 8., 'axes.titlesize': 9., 'axes.labelcolor': INK,
                         'axes.edgecolor': SLATE, 'axes.linewidth': .62, 'text.color': INK,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'xtick.color': MUTED, 'ytick.color': MUTED,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
                         'xtick.major.width': .62, 'ytick.major.width': .62,
                         'legend.fontsize': 7.5, 'legend.frameon': False, 'axes.axisbelow': True,
                         'grid.color': GRID, 'grid.linewidth': .55, 'grid.linestyle': '--',
                         'figure.facecolor': 'white', 'savefig.dpi': 600,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'pdf.use14corefonts': False})


def inch(fig, x, y, text, **kwargs):
    w, h = fig.get_size_inches()
    return fig.text(x/w, y/h, text, va='center', **kwargs)


def axes(fig, x, y, w, h):
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x/fw, y/fh, w/fw, h/fh])


def heading(fig, x, y, letter, name):
    w, h = fig.get_size_inches()
    fig.add_artist(Rectangle((x/w, (y-.083)/h), .24/w, .166/h,
                             transform=fig.transFigure, facecolor=ICE, edgecolor='none'))
    inch(fig, x+.12, y, f'({letter})', ha='center', color=BLUE, fontweight='bold', fontsize=7.5)
    inch(fig, x+.31, y, name, fontweight='bold', fontsize=9.25)


def group(rows, physics, regime, method):
    return [r for r in rows if r['case'].startswith('TEWB') == (physics == 'TE')
            and r['regime'] == regime and r['method'] == method]


def material_median(rows, property):
    separate = [np.median([band[property] for band in row['bands'] if band.get(property) is not None])
                for row in rows if any(band.get(property) is not None for band in row['bands'])]
    if len(rows) != 6 or len(separate) != 6:
        raise ValueError(f'The printed median of {property} requires all six independent materials.')
    return float(np.median(separate))


def heatmap(fig, x, y, data, cmap, norm, labels=False):
    w, h = 2.22, 1.93
    ax = axes(fig, x, y, w, h)
    mesh = ax.pcolormesh(np.arange(4), np.arange(len(MODELS)+1), data, cmap=cmap, norm=norm,
                         linewidth=.7, edgecolor='white', antialiased=False, rasterized=False)
    ax.set_xlim(0, 3)
    ax.set_ylim(len(MODELS), 0)
    ax.set_xticks(np.arange(3)+.5, ['Nominal\nR1', 'Shared drift\nR2', 'Target-only\nR3'])
    ax.xaxis.set_ticks_position('top')
    ax.tick_params(axis='x', which='both', pad=3, length=0)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j, (key, label, color) in enumerate(MODELS):
        for i in range(len(REGIMES)):
            val = float(data[j, i])
            rgb = to_rgb(cmap(norm(val)))
            text_color = 'white' if sum(x*w for x,w in zip(rgb, (.2126,.7152,.0722))) < .53 else INK
            value = f'{val:.0f}' if val >= 10 else (f'{val:.1f}' if val >= 1 else f'{val:.2f}')
            weight = 'bold' if key in ('native_five', 'deep_plain', 'deep_adaptive') else 'normal'
            ax.text(i+.5, j+.5, value, ha='center', va='center', color=text_color,
                    fontsize=7.5, weight=weight)
        if labels:
            at = y + h*(1. - (j+.5)/len(MODELS))
            inch(fig, x-.07, at, label, ha='right', fontsize=7.5, color=color,
                 weight='bold' if key in ('native_five', 'deep_plain') else 'normal')
    # Thin lines separate historical/background, shallow and deep families.
    for j in (7, 9):
        ax.axhline(j, linewidth=1.1, color='white')
    return mesh


def compensation_panel(fig, rows):
    ax = axes(fig, .61, .61, 2.78, 1.04)
    saved = []
    for physics, line in (('TE', '--'), ('3D', '-')):
        points = []
        for key, label, color, marker in DEEP:
            sample = group(rows, physics, 'R3', key)
            xx = material_median(sample, 'wave_variance_max_factor')
            yy = 100 * material_median(sample, 'observed_relative_delta_u_error')
            points.append((xx, yy, color, marker))
            saved.append({'physics': physics, 'method': label, 'max_wave_sd_amplification': xx,
                          'bare_increment_error_pct': yy})
        ax.plot([p[0] for p in points], [p[1] for p in points], linestyle=line, color=SLATE, lw=.95)
        for xx, yy, color, marker in points:
            ax.plot(xx, yy, ls='none', marker=marker, ms=5.4, markeredgewidth=.65,
                    markeredgecolor='white', color=color, zorder=4)
    ax.set_xlim(1.17, 4.3)
    ax.set_ylim(0, 92)
    ax.set_xticks([1.5, 2., 2.5, 3., 3.5, 4.])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_: f'{value:g}'))
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel('Worst loaded-wave noise factor', labelpad=2)
    ax.set_ylabel(r'Bare $\Delta U$ error (%)', labelpad=3)
    ax.grid(axis='y')
    ax.text(1.53, 73, 'TE', fontsize=7.5, color=SLATE)
    ax.text(3.49, 28, '3D', fontsize=7.5, color=SLATE)
    handles = [Line2D([], [], marker=marker, ms=4.4, linestyle='none', color=color, label=label)
               for _,label,color,marker in DEEP]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.49,1.20), ncol=3,
              borderaxespad=0, handletextpad=.27, handlelength=.58, columnspacing=.96)
    return saved


def slope_panel(fig, rows):
    ax = axes(fig, 4.13, .61, 2.64, 1.19)
    saved = []
    for physics, color, line, marker in (('TE', TEAL, '--', 'o'), ('3D', BLUE, '-', 's')):
        objects = group(rows, physics, 'R3', 'deep_adaptive')
        independent = []
        for row in objects:
            freq_vals = []
            for band in row['bands']:
                series = band['shunt_response_slope']
                g = np.array([r['conductance'] for r in series])
                slope = np.array([r['slope_frobenius'] for r in series])
                freq_vals.append(slope/slope[0])
            independent.append(np.median(freq_vals,axis=0))
        med = np.median(independent, axis=0)
        saved.append({'physics': physics, 'conductance': g.tolist(), 'relative_slope': med.tolist()})
        ax.plot(g, med, color=color, linestyle=line, marker=marker, markerfacecolor='white',
                markeredgewidth=.9, markersize=3.9, linewidth=1.3, label=physics)
    scale = np.array(saved[0]['relative_slope'])[3] * .41
    guide = np.array([18., 30., 100., 300., 1000.])
    ax.plot(guide, scale*(guide/30)**-2, color=SLATE, lw=.85, linestyle=':')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(.76, 1600.)
    ax.set_ylim(8e-8, 2.1)
    ax.xaxis.set_major_locator(FixedLocator([1.,10.,100.,1000.]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_locator(FixedLocator([1.,1e-2,1e-4,1e-6]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'Added conductance $g$ (normalized)', labelpad=2)
    ax.set_ylabel('Relative raw-wave slope', labelpad=3)
    ax.text(350., 7.6e-7, r'$g^{-2}$', color=SLATE, fontsize=8.)
    ax.legend(loc='upper right', borderaxespad=.22, ncol=2, columnspacing=.8, handlelength=1.2,
              handletextpad=.37)
    ax.grid(axis='y')
    return saved


def preflight(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = []
    for artist in fig.findobj(match=lambda obj: isinstance(obj, Text)):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer=renderer)
        if box.x0 < 1. or box.x1 > fig.bbox.x1-1. or box.y0 < 1. or box.y1 > fig.bbox.y1-1.:
            raise ValueError(f'Text outside figure: {artist.get_text()}')
        if not 7.5 <= artist.get_fontsize() <= 9.5:
            raise ValueError(f'Invalid type size for {artist.get_text()}')
        items.append((artist.get_text(), box))
    padding = .8 * fig.dpi/72.
    for (a, aa), (b, bb) in combinations(items, 2):
        if (min(aa.x1,bb.x1)-max(aa.x0,bb.x0) > padding and min(aa.y1,bb.y1)-max(aa.y0,bb.y0) > padding):
            raise ValueError(f'Overlapping labels: {a!r} and {b!r}')


def draw(rows):
    style()
    fig = plt.figure(figsize=(7.16, 5.08), dpi=150)
    inch(fig, .11, 4.94, 'Calibration error on an independent load',
         fontsize=9.5, fontweight='bold')
    heading(fig, 1.59, 4.67, 'a', '2D TE')
    heading(fig, 4.02, 4.67, 'b', '3D single PEC')
    cmap = LinearSegmentedColormap.from_list('cold-warm', [(0., '#DDEBFC'), (.27, '#EDF7F5'),
                                                          (.51, '#FFFAEB'), (.72, '#F7CD8F'),
                                                          (1., '#963F26')])
    norm = LogNorm(.12, 430.)
    saved = {}
    for physics, x in (('TE', 1.59), ('3D', 4.02)):
        data = np.array([[material_median(group(rows, physics, regime, key), 'same_material_state_holdout_sigma')
                          for regime in REGIMES] for key,_,_ in MODELS])
        mesh = heatmap(fig, x, 2.32, data, cmap, norm, labels=(physics == 'TE'))
        saved[physics] = data.tolist()
    cb = fig.colorbar(mesh, cax=axes(fig, 6.52, 2.32, .115, 1.93),
                      ticks=[.2,1.,5.,25.,125.], format=FuncFormatter(lambda value,_: f'{value:g}'))
    cb.minorticks_off()
    cb.outline.set_visible(False)
    cb.ax.tick_params(pad=3, labelsize=7.5)
    cb.solids.set_rasterized(False)
    inch(fig, 6.49, 4.42, r'RMS/$\sigma$', color=MUTED, fontsize=7.5)
    inch(fig, .11, 2.17, 'Six independent materials per panel. We predict a withheld load at each training frequency.',
         color=MUTED, fontsize=7.5)
    heading(fig, .11, 1.99, 'c', 'Compensation under target-only drift')
    heading(fig, 3.66, 1.99, 'd', 'Loss of sensitivity at high conductance')
    comp = compensation_panel(fig, rows)
    slopes = slope_panel(fig, rows)
    inch(fig, .11, .13, 'Complex RMS reference at 40 ms. Independent ports and a new frequency are scored separately.',
         color=MUTED, fontsize=7.5)
    return fig, {'rows': [label for _,label,_ in MODELS], 'conditions': list(REGIMES),
                 'median_hold_load_sigma': saved, 'regime3_compensation': comp, 'regime3_slopes': slopes}


def main():
    rows = json.loads((DEFAULT_DIRECTORY/'mechanisms.json').read_text())
    revised = {'shared_m_seven': 'separated_background_pad_error',
               'shallow_profile': 'tail_profile_used_in_holdout'}
    if any(revised[row['method']] not in band for row in rows if row['method'] in revised for band in row['bands']):
        raise ValueError('The reference-plane and tail-profile monitor results must be current.')
    fig, receipt = draw(rows)
    preflight(fig)
    output = HERE/'figures/fig1_calibration'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix('.pdf'), metadata={'Title': 'Matched RF calibration and compensation'}, dpi=600)
    fig.savefig(output.with_suffix('.png'), dpi=600)
    (DEFAULT_DIRECTORY/'fig1_calibration_values.json').write_text(json.dumps(receipt, indent=2)+'\n')
    plt.close(fig)


if __name__ == '__main__':
    main()
