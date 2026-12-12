"""All edge figures use public contrasts, checkpoints and scores only."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import figures2 as f

def figures():
    f.E=HERE/'evidence';f.OUT=HERE/'figures';f.OUT.mkdir(exist_ok=True)
    f.ARMS=f.CORE=('LM','Cayley','Port-Cayley','NoUniform')
    f.LABEL['NoUniform']='No attraction';f.MARK['NoUniform']='s';f.COL['NoUniform']='#bb5121'
    h=f.table('trace');references=f.table('paired')
    fig,axes=f.plt.subplots(2,3,figsize=(12.1,6.0))
    for i,t in enumerate(f.NAMES):
        for j,(key,label) in enumerate([('fit','PP training error'),('out_tp_rel','Held TP'),('real_contrast_relative_l2','Contrast error')]):
            ax=axes[i,j]
            f.style(ax,'abcdef'[3*i+j],label,t+'     /     relative error' if not j else None,True)
            for method in f.CORE:
                z=f.rows(h,arm=method,target=t)
                f.line(ax,method,f.series(z,'index'),f.series(z,key))
            if j==1:
                for ref,ls,color in [('V8','--',f.MUTED),('prior Port-Cayley',':',f.COL['NoCap'])]:
                    value=f.fn(references,'baseline_tp',target=t,reference=ref)
                    ax.axhline(value,ls=ls,lw=1.15,color=color)
            ax.xaxis.set_major_locator(f.MaxNLocator(integer=True,nbins=6))
            if i:ax.set_xlabel('Accepted updates after calibration')
    legend=f.handles(f.CORE)+[f.Line2D([],[],label='V8 LM',ls='--',color=f.MUTED,lw=1.1),
               f.Line2D([],[],label='Previous Port-Cayley',ls=':',color=f.COL['NoCap'],lw=1.1)]
    fig.legend(handles=legend,ncol=6,loc='upper center',frameon=False,bbox_to_anchor=(.52,.998),
          fontsize=8.5,columnspacing=1.6,handletextpad=.58)
    fig.subplots_adjust(left=.078,right=.987,bottom=.096,top=.881,hspace=.34,wspace=.29)
    f.save(fig,'edge')
    for name in f.NAMES:f.slices(name)
if __name__=='__main__':figures()

