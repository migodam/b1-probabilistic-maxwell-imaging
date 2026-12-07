"""Render the two figures from the saved wave arrays and the analytic layouts."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


HERE = Path(__file__).resolve().parent
COLORS = ('#176d76', '#a24733')


def wideband():
    report = json.loads((HERE/'wave_evidence.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), layout='constrained')
    with np.load(HERE/'original_waves.npz') as data:
        ghz = data['frequency_ghz']
        isolation = np.linspace(48, 92, 420)
        for color, geom, label in zip(COLORS, ('ellipse','two_disks'), ('椭圆','双圆'), strict=True):
            branch = data[f'{geom}_anchor_aligned_raw'][1, :, :, 3]
            gap = abs(branch[1] - branch[0])
            sd = np.sqrt(np.diag(data[f'{geom}_rho0_conservative_real_cov'])[:len(ghz)])
            axes[0].plot(ghz, gap / (np.sqrt(2)*sd), 'o-', lw=2.3, color=color, label=label)
            disks = 10**(-isolation/20)
            d = np.linalg.norm(np.maximum(gap[None, :] - 2*disks[:, None], 0.)/sd, axis=1)
            axes[1].plot(isolation, d, lw=2.5, color=color, label=label)
            threshold = report['te'][geom]['cases']['0.0']['exact_per_tone_disk']['isolation_db']
            gate = 5*np.sqrt(2)
            axes[1].scatter(threshold,gate,color=color,s=32,zorder=3)
            axes[1].annotate(f'{threshold:.2f} dB', (threshold,gate), xytext=(3,-15),
                             textcoords='offset points',color=color,fontsize=9)
    axes[0].set(xlabel='频率 (GHz)', ylabel='分支间隔 / 锚后复 RMS', xticks=ghz,
                title='同一加载，逐频能辨别多少')
    axes[0].axhline(5,color='#52565b',ls='--',lw=1)
    axes[1].set(xlabel='允许的校准后残余隔离 (dB)', ylabel='最坏两支间隔 / 实方向标准差',
                title='任意相位泄漏下的六频联合判决',xlim=(48,92))
    axes[1].axhline(5*np.sqrt(2),color='#52565b',ls='--',lw=1)
    for ax in axes:
        ax.legend(loc='upper left',frameon=False,ncol=2)
        ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'wideband_certificate.png',dpi=190)
    plt.close(fig)


def fault_layouts():
    fig, axes = plt.subplots(2,1,figsize=(9.8,4.8),layout='constrained')
    panels = [
        (2, [(0,0),(1,1),(1,0)], '双极化 · 每站三条长线', ('x','y')),
        (3, [(0,0),(2,2),(1,0),(2,1)], '三极化短路径 · 每站四条长线', ('x','y','z')),
    ]
    sites = 5
    for ax,(q,long_pairs,title,labels) in zip(axes,panels,strict=True):
        for i in range(sites):
            ax.plot([i]*q,np.arange(q),color='#a24733',lw=2.6,zorder=1)
        for i in range(-1,sites):
            for p,v in long_pairs:
                ax.plot([i,i+1],[p,v],c='#176d76',lw=2.1,ls='--' if i in (-1,sites-1) else '-')
        for p,name in enumerate(labels):
            ax.scatter(range(sites),[p]*sites,s=57,color='#263846',edgecolors='white',linewidth=.6,zorder=3)
            ax.text(-.56,p,name,ha='center',va='center',fontsize=11,
                    bbox=dict(facecolor='white',edgecolor='none',pad=1.))
        ax.set(xlim=(-.66,sites-.62),ylim=(q-.45,-.47),title=title)
        ax.set_axis_off()
    fig.suptitle('首尾闭合 · 红色为本地短桥，蓝色为邻站长线',fontsize=14)
    fig.savefig(HERE/'fault_layouts.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [name for name in ('Arial Unicode MS','Noto Sans CJK SC','Songti SC') if name in available]
    plt.rcParams.update({'font.family':fonts+['DejaVu Sans'],'axes.unicode_minus':False})
    wideband()
    fault_layouts()
