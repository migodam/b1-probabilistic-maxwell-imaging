"""Pairwise results. Point order is always generation order, no reranking."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plots import *
E=D/'cavity/evidence'
def run():
    rows=read(E/'replication_scores.csv')
    t=sub(rows,cohort='replica',reference='24')
    f,axs=plt.subplots(2,2,figsize=(10.15,6.5))
    f.subplots_adjust(top=.86,bottom=.105,left=.082,right=.99,hspace=.45,wspace=.21)
    idx=np.arange(1,19)
    styles=[('Bare',GREY,'s'),('Port',TEAL,'o'),('Soft',RUST,'^'),('SoftPort',VIOLET,'D')]
    for ax,(k,name,ylabel,th) in zip(axs.ravel()[:3],[
        ('fine_rel','(a)  Material error','Relative volume norm',.50),
        ('fine_iou','(b)  Occupied volume','Fine-grid IoU',.50),
        ('wave','(c)  Unseen measurements','Larger of H1 and H2',.30)]):
        series=[]
        for j,(m,col,sym) in enumerate(styles):
            r=sorted(sub(t,method=m),key=lambda z:z['case'])
            y=data(r,k) if k!='wave' else np.maximum(data(r,'H1'),data(r,'H2'))
            series.append(y)
            ax.scatter(idx+.145*(j-1.5),y,marker=sym,c=col,label=m,s=20,linewidth=.5,edgecolor='white',zorder=4)
        ax.vlines(idx,np.min(series,axis=0),np.max(series,axis=0),lw=.7,color='#b4c4cf',zorder=1)
        ax.axhline(th,color=INK,lw=1,ls='--')
        ax.set(xlim=(.3,18.7),xticks=[1,3,6,9,12,15,18],xlabel='New material ID',ylabel=ylabel)
        ax.grid(axis='y')
        if k=='fine_iou':ax.set_ylim(0,1)
        if k=='wave':ax.set_yscale('log')
        if k=='fine_rel':
            ax.plot(idx,data(r,'floor'),color=BLUE,lw=1,ls=':',label='Projection floor')
        title(ax,name)
    ax=axs[1,1]
    xx=np.arange(4);w=.19
    contracts=[('random',24),('random',32),('replica',24),('replica',32)]
    for j,(m,col,sy) in enumerate(styles):
        counts=[sum(int(r['pass_fine']) for r in sub(rows,method=m,cohort=c,reference=str(n))) for c,n in contracts]
        bars=ax.bar(xx+(j-1.5)*w,counts,width=w*.91,color=col)
        ax.bar_label(bars,padding=2,fontsize=7.5)
    ax.axvline(1.5,lw=.7,color=GREY,ls=':')
    ax.set(ylim=(0,20),yticks=[0,3,6,9,12,15,18],ylabel='Passes out of 18',
           xticks=xx,xticklabels=['Old · 24³','Old · 32³','New · 24³','New · 32³'],xlabel='Material cohort and reference grid')
    ax.grid(axis='y');title(ax,'(d)  Joint test on unprojected volumes')
    h,l=axs[0,0].get_legend_handles_labels()
    f.legend(h,l,loc='upper center',ncol=5,bbox_to_anchor=(.52,.957),columnspacing=2.)
    f.text(.05,.97,'Four active ports per slot    /    26 cavity modes    /    12³ inversion    /    independent 24³ and 32³ data',
           fontsize=11,fontweight='bold')
    save(f,'pec_replication')
if __name__=='__main__':run()
