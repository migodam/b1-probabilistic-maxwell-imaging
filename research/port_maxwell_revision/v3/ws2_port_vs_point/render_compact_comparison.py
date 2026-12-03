"""Journal figure from the completed compact-array predictions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os

HERE=Path(__file__).resolve().parent
cache=TemporaryDirectory(prefix='.plot-',dir=HERE)
os.environ['MPLCONFIGDIR']=cache.name

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np

LAYOUT=('near_double__open','near_double__pec','near_ridge__open','near_ridge__pec')
LABELS=('Double, open','Double, PEC','Ridge, open','Ridge, PEC')
SERIES={
    'full_port': ('Full port','#0B5CAD','o',-.30),
    'point': ('Point fields','#D97706','s',-.15),
    'reference_point': ('Reference point','#7C3AED','D',0.),
    'without_feedback': ('Feedback omitted','#C84B31','^',.15),
    'without_pec_propagation': ('Wall term omitted','#64748B','v',.30),
}


def style():
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':8,'mathtext.fontset':'stix',
        'pdf.fonttype':42,'ps.fonttype':42,
        'axes.titlesize':9.0,'axes.labelsize':8,'axes.edgecolor':'#64748B','axes.linewidth':.6,
        'ytick.color':'#1E293B','xtick.color':'#1E293B','text.color':'#1E293B',
        'ytick.labelsize':7.5,'xtick.labelsize':7.5,'legend.fontsize':7.5,'figure.dpi':190,
    })


def validate(fig):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    all_items=fig.texts[:]
    for ax in fig.axes:
        all_items += [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]
    for legend in fig.legends:
        all_items += legend.get_texts()
    for item in all_items:
        if not item.get_visible() or not item.get_text().strip():
            continue
        extent=Text.get_window_extent(item,renderer)
        if (extent.x0 < 0 or extent.y0 < 0 or extent.x1 > fig.bbox.x1 or extent.y1 > fig.bbox.y1):
            raise RuntimeError(f'Text extends beyond the figure page: {item.get_text()}')


def main():
    style()
    data=json.loads((HERE/'compact_results/comparison.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.82),gridspec_kw={'wspace':.24})
    fig.subplots_adjust(left=.165,right=.980,top=.73,bottom=.19)
    for column,(ax,title,xlabel,rows,key) in enumerate(zip(
        axes,('(a) Same material at 350 MHz','(b) After inversion'),
        ('Raw-model difference (%)','425 MHz prediction error (%)'),
        ([r for r in data['fixed_material_model_differences'] if r['frequency_hz']==350e6],data['rows']),
        ('relative_to_full_model_increment','held_wave_relative_clean'),strict=True)):
        observed=[]
        for j,case in enumerate(LAYOUT):
            y=len(LAYOUT)-1-j
            if case.endswith('__pec'):
                ax.axhspan(y-.49,y+.49,color='#EFF6FF',zorder=0)
            for m,(name,color,mark,offset) in SERIES.items():
                if column==0 and m=='full_port':
                    continue
                selected=[r for r in rows if r['case']==case and r['model']==m and key in r]
                if not selected:
                    continue
                value=100*selected[0][key]
                observed.append(value)
                ax.plot(value,y+offset,marker=mark,ms=4.35,lw=0,color=color)
        ax.set(title=title,xlabel=xlabel,ylim=(-.51,len(LAYOUT)-.49))
        ax.set_yticks(range(len(LAYOUT)),list(reversed(LABELS)) if column==0 else ['']*len(LAYOUT))
        low,high=-max(observed)*.025,max(observed)*1.095
        ticks=MaxNLocator(5,steps=[1,2,2.5,5,10]).tick_values(low,high)
        ax.set_xticks(ticks[(low<=ticks)&(ticks<=high)])
        ax.set_xlim(low,high)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',color='#E2E8F0',lw=.55,linestyle=(0,(2,2)))
        ax.set_axisbelow(True)
        ax.tick_params(axis='y',length=0)
    marker_keys=[
        Line2D([0],[0],linestyle='',marker=v[2],color=v[1],markersize=4.6,label=v[0])
        for v in SERIES.values()]
    fig.legend(handles=marker_keys,loc='upper center',ncol=3,
               bbox_to_anchor=(.55,.993),frameon=False,handlelength=1.,columnspacing=1.1)
    validate(fig)
    fig.savefig(HERE/'compact_model_comparison.pdf')
    fig.savefig(HERE/'compact_model_comparison.png',dpi=600)


if __name__=='__main__':
    main()
