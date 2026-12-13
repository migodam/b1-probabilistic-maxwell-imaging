"""English vector panels. All numerical labels come from the archived runs."""
from common import *
import csv
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter,LogLocator,MaxNLocator
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.size':8.2,'axes.labelsize':8.1,'axes.titlesize':9.2,
 'axes.linewidth':.6,'axes.spines.right':False,'axes.spines.top':False,'font.family':'DejaVu Sans',
 'axes.titleweight':'bold','legend.fontsize':7.1,'legend.frameon':False,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'ytick.major.width':.6,'xtick.major.width':.6,
 'xtick.major.size':3.,'ytick.major.size':3.,'mathtext.fontset':'dejavusans',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white',
 'axes.edgecolor':'#526277','text.color':'#142940','axes.labelcolor':'#142940',
 'xtick.color':'#344860','ytick.color':'#344860','axes.titlepad':8})
navy='#142940'; colors=['#67768A','#00726F','#B6481E']; line='#B4C3CF'; green=colors[1]; red=colors[2]
names=['S1','S2','S3']
def rows(name):
    with (OUT/f'{name}.csv').open() as file:
        return list(csv.DictReader(file))
def series(R,col):return np.array([float(row[col]) for row in R])
def axes(ax,title):
    ax.set_title(title,loc='left',color=navy)
    ax.grid(axis='y',c='#D4DDE4',lw=.52)
    ax.set_axisbelow(True)
def save(fig,name):
    for suffix in ['pdf','svg','png']:
        fig.savefig(FIG/(name+'.'+suffix),dpi=230,bbox_inches='tight',pad_inches=.075)
    plt.close(fig)
def ceiling():
    fig,axs=plt.subplots(2,2,figsize=(7.35,5.05))
    fig.subplots_adjust(hspace=.66,wspace=.37)
    ax=axs[0,0];axes(ax,'(a)   Extra 16 dimensions at 3 GHz')
    x=np.arange(1,17)
    p=np.load(OUT/'increment.npz')
    for pair,col,m in zip(['01','12','02'],[colors[0],green,red],['s','^','o']):
        ax.semilogy(x,p[pair+'_prof'],color=col,lw=1.1,marker=m,ms=3.5,mfc='white',mew=.85,label=pair[0]+' / '+pair[1])
    maxval=p['02_peak'].max()
    ax.axhline(maxval,color=red,lw=.9,ls=(0,(3,2)))
    ax.text(1.15,maxval*1.65,'Any 20 reads ≤ %.5f σ'%maxval,color=red,fontsize=7.1)
    ax.axhline(1.,color=navy,lw=.9,ls=(0,(1,2)))
    ax.text(1.15,.23,'Detection threshold',color=navy,fontsize=7.1)
    ax.set(xlim=(.6,16.35),xticks=[1,4,8,12,16],ylim=(1e-10,2),ylabel='Whitened singular value',xlabel='Mode in the binary null space')
    ax.set_yticks([1e-10,1e-8,1e-6,1e-4,1e-2,1])
    ax.legend(loc='lower left',ncol=3,handlelength=1.25,columnspacing=.8,borderpad=.08,handletextpad=.3)
    ax=axs[0,1];axes(ax,'(b)   Matched returns, 12³ objects')
    R=rows('old_ratios')
    gains=[1/series(R,'S1ceil_over_S1'),series(R,'S2_over_S1max'),series(R,'S3_over_S1max')]
    ax.axhline(1.,color=navy,lw=1.0,ls=(0,(3,2)))
    x=np.arange(1,7)
    for j,(n,v,c,m) in enumerate(zip(names,gains,colors,['s','^','o'])):
        ax.plot(x+(j-1)*.13,v,marker=m,ms=5,mfc=c if j==2 else 'white',mec=c,mew=1.05,label=n,zorder=5,ls='none')
    ax.legend(loc='upper left',ncol=3,columnspacing=.65,handletextpad=.08,handlelength=1.2)
    ax.set(xlim=(.55,6.48),xticks=x,xlabel='Historical object',ylabel='Plan SNR / S1 upper bound')
    ax.set_xticklabels(['%02d'%i for i in x]);ax.set_ylim(min(np.min(gains)-.03,.91),max(np.max(gains)+.04,1.30))
    ax=axs[1,0];axes(ax,'(c)   Effect of material grid')
    R8=rows('ratios')[1:7]
    for j,(v8,v12,col,lbl) in enumerate([(series(R8,'S2plan_S1peak'),gains[1],green,'S2'),(series(R8,'S3plan_S1peak'),gains[2],red,'S3')]):
        # The main ratios.csv is unconstrained. Use the dual ceiling for each 8^3 anchor.
        rr=rows('matched')
        ref8=series(rr[1:7],'hi')
        v8=np.sqrt(series(rr[(j+1)*15+1:(j+1)*15+7],'plan')/ref8)
        ax.scatter(v8,v12,s=26,edgecolor=col,facecolor='white' if not j else col,marker=['^','o'][j],label=lbl,zorder=4)
    ax.axhline(1.,color=line,ls=(0,(3,2)),lw=.95)
    ax.axvline(1.,color=line,ls=(0,(3,2)),lw=.95)
    xlim=np.r_[ax.get_xlim(),ax.get_ylim()]
    lo=xlim.min()-.012;hi=xlim.max()+.01
    ax.plot([lo,hi],[lo,hi],lw=.8,c=navy,ls=':')
    ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Plan SNR / S1 ceiling, 8³',ylabel='Same ratio, 12³')
    ax.legend(loc='upper left',ncol=2,columnspacing=.4,handletextpad=.12)
    ax=axs[1,1];axes(ax,'(d)   Eight possible sphere positions')
    R=[r for r in rows('matched_probe') if float(r['sigma'])==1.]
    core=series(R,'G_actual')
    upper=series(R,'oracle_upper')
    xx=np.arange(3)
    ax.bar(xx-.16,core,width=.30,color=colors,zorder=3)
    ax.bar(xx+.16,upper,width=.30,color='white',edgecolor=colors,lw=1.05,zorder=3)
    for i in xx:
        ax.text(i-.16,core[i]+.08,f'{core[i]:.2f}',ha='center',color=colors[i],size=7)
    ax.axhline(4,c=red,ls='--',lw=.85)
    ax.text(-.43,3.56,'Twofold SNR requires G ≥ 4',size=7.25,c=red)
    ax.legend(handles=[mpl.patches.Patch(color=navy,label='Pilot + focus'),
      mpl.patches.Patch(facecolor='white',edgecolor=navy,label='Oracle')],loc='upper left',bbox_to_anchor=(.01,.84),ncol=2,
      columnspacing=.9,handlelength=1.05,handletextpad=.45)
    ax.set(xticks=xx,xticklabels=names,ylim=(0,4.25),ylabel='Information / best static',xlabel='Same hardware for each ratio')
    save(fig,'ceiling_bridge')
def catalogue():
    fig,axs=plt.subplots(2,2,figsize=(7.35,5.15))
    fig.subplots_adjust(hspace=.63,wspace=.4)
    ax=axs[0,0];axes(ax,'(a)   Selectivity after a calibrated pilot')
    A=json.loads((OUT/'matched_modes_S3.json').read_text())['unit_0.03']
    R=np.array(A['tail']);R=R/np.diag(R)[:,None]
    m=ax.pcolormesh(np.arange(17),np.arange(17),10*np.log10(np.maximum(R,1e-8)),vmin=-25,vmax=0,cmap='viridis',shading='flat')
    ax.set(xlabel='Selected class',ylabel='True class',xticks=[.5,4.5,9.5,15.5],xticklabels=[1,5,10,16],
           yticks=[.5,4.5,9.5,15.5],yticklabels=[1,5,10,16],ylim=(16,0))
    cb=fig.colorbar(m,ax=ax,pad=.02,fraction=.055)
    cb.set_label('Relative FI (dB)',fontsize=7.5,labelpad=2)
    ax=axs[0,1];axes(ax,'(b)   Local gain at equal return')
    A=rows('matched_modes')
    for j,(n,c,m) in enumerate(zip(names,colors,['s','^','o'])):
        arr=[r for r in A if r['arm']==n and r['weights']=='unit']
        ax.plot(np.arange(4),series(arr,'G_lower'),marker=m,ms=4,c=c,lw=1.1,label=n)
    ax.axhline(4,color=red,ls=(0,(3,2)),lw=.85)
    ax.set(ylim=(1,5.65),xlim=(-.15,3.12),xticks=np.arange(4),xticklabels=['1','.3','.1','.03'],
           xlabel='Direction design penalty λ',ylabel='FI gain over best static')
    ax.legend(ncol=3,loc='upper left',columnspacing=.9,handletextpad=.4,handlelength=1.2)
    data=rows('finite')
    for j,(typ,tit) in enumerate([('unit','(c)   Equal material scale, λ = .03'),('balanced','(d)   Balanced peak scale, λ = .3')]):
        ax=axs[1,j];axes(ax,tit)
        A=[r for r in data if r['arm']=='S3' and r['weights']==typ]
        x=np.arange(len(A))
        top=100*series(A,'static_error_lb')
        bottom=100*series(A,'adaptive_error_ub')
        empirical=100*series(A,'error_mc')
        ax.plot(x,top,marker='^',ms=4.5,c=navy,lw=1.15,label='Static lower bound')
        ax.plot(x,bottom,c=red,lw=1.15,label='Adaptive upper bound')
        ax.scatter(x,empirical,marker='o',s=19,facecolor='white',edgecolor=red,zorder=3,label='Trial errors')
        ax.fill_between(x,bottom,top,where=top>=bottom,color='#CEE7E2',alpha=.65)
        ax.set_xticks(x,[f'{v:g}' for v in series(A,'amp')])
        ax.set(xlabel='Two-sided amplitude',ylabel='Sign error (%)',ylim=(0,53),xlim=(-.14,len(x)-.88))
        if not j:ax.legend(loc='lower left',handlelength=1.25,handletextpad=.4)
    save(fig,'catalogue')
if __name__=='__main__':
    if len(sys.argv)==1 or 'ceiling' in sys.argv:ceiling()
    if len(sys.argv)==1 or 'catalogue' in sys.argv:catalogue()
