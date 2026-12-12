"""Publication figures drawn directly from the post-seal contrast and port scores."""
import csv
from solve import ROOT,HERE,DATA,OUT,IDS,ARMS,read_json,np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import MaxNLocator

INK='#132c3f'
MUTED='#536877'
TEAL='#007d78'
RUST='#bb4e28'
PAPER='#ffffff'
cm=LinearSegmentedColormap.from_list('contrast',['#f3f6f7','#a6ddd3','#239a98','#164d68','#101b38'])
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,
        'axes.edgecolor':'#d0d6da','xtick.color':MUTED,'ytick.color':MUTED,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
    fig.savefig(HERE/(name+'.pdf'),facecolor=PAPER)
    fig.savefig(HERE/(name+'.png'),dpi=250,facecolor=PAPER)
    plt.close(fig)

def sections(pred,ref,names,pairs):
    fig=plt.figure(figsize=(14.1,9.55))
    fig.text(.026,.957,'Closed PEC cavity   /   recovered contrast',size=20,weight='bold')
    fig.text(.026,.919,'Three orthogonal sections at index 3 of 6 (zero-based) and occupied voxels at χ ≥ 0.35.  All views share one scale.',size=10.1,color=MUTED)
    norm=Normalize(0.,4.)
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.786,.938,.185,.014]),
                    ticks=[0,1,2,3,4],orientation='horizontal')
    cb.ax.tick_params(length=2,pad=2,labelsize=8.5)
    cb.outline.set_visible(False)
    fig.text(.879,.962,'Real contrast χ',ha='center',size=10)
    width=.0602
    for j,(label,col) in enumerate(zip(('Reference  •  6³','C  •  physics','B  •  physics + prior'),(INK,RUST,TEAL))):
        left=.166+j*.277
        fig.text(left+.127,.862,label,ha='center',color=col,size=13,weight='bold')
        for l,desc in enumerate(('YZ','XZ','XY','Volume')):
            fig.text(left+(.5+l)*.062+(l==3)*.008,.836,desc,ha='center',size=9,color=MUTED)
    for i,obj in enumerate(IDS):
        ym=.771-i*.131
        fig.text(.026,ym+.032,f'{i+1:02}   '+str(names[i]).replace('_',' ').capitalize(),size=8.8,weight='bold')
        fig.text(.026,ym,'Volume / reference',size=8.7,color=MUTED)
        for j,arm in enumerate(ARMS):
            fig.text(.026+.062*j,ym-.027,f"{arm}  {pairs[obj,arm]['volume_ratio']:.2f}×",size=9.5,
                      color=RUST if j==0 else TEAL,weight='bold')
        for j,a in enumerate([ref[i],*pred[i]]):
            left=.166+j*.277
            for l in range(3):
                ax=fig.add_axes([left+l*.062,ym-.044,width,width*14.1/9.55])
                ax.imshow(np.take(a,3,axis=l).T,origin='lower',norm=norm,cmap=cm,interpolation='nearest')
                ax.set_axis_off()
            ax=fig.add_axes([left+.187,ym-.060,.082,.121],projection='3d')
            occ=a>=.35
            ax.voxels(occ,facecolors=cm(norm(a)),edgecolors='#566b7a',linewidth=.22,shade=False)
            ax.set(xlim=(0,6),ylim=(0,6),zlim=(0,6))
            ax.set_proj_type('ortho')
            ax.set_box_aspect([1,1,1],zoom=1.29)
            ax.view_init(24,-55)
            ax.set_axis_off()
        fig.add_artist(mpl.lines.Line2D([.026,.974],[ym-.066,ym-.066],lw=.55,c='#d3dfe1',transform=fig.transFigure))
    fig.text(.026,.020,'3.00 GHz   /   12 physical modes   /   4 active ports   /   20 switch codes   /   75 dB',size=9,color=MUTED)
    fig.text(.974,.020,'Reference waves generated on a separate 12³ grid',size=9,color=MUTED,ha='right')
    save(fig,'sections')

def paired(pairs):
    fig,axs=plt.subplots(2,2,figsize=(10.4,6.7))
    fig.subplots_adjust(top=.785,left=.10,right=.968,bottom=.12,wspace=.25,hspace=.55)
    fig.text(.034,.925,'Closed cavity   /   paired changes over six materials',weight='bold',size=18)
    fig.text(.036,.867,'C   physics',color=RUST,weight='bold',size=10.5)
    fig.text(.175,.867,'B   physics + prior',color=TEAL,weight='bold',size=10.5)
    fig.text(.39,.867,'Each line joins estimates for one material.  All fits use six steps.',size=10,color=MUTED)
    for ax,(k,label) in zip(axs.ravel(),[('rel_l2','Relative L2   /   lower is better'),('iou','Volume IoU   /   higher is better'),
             ('h1_noisy_rms_over_sigma','H1   /   unseen station, RMS per σ'),
             ('h2_noisy_rms_over_sigma','H2   /   3.36 GHz, RMS per σ')]):
        values=np.array([[pairs[o,a][k] for a in ARMS] for o in IDS])
        x=np.arange(6)+1
        if k.startswith('h'):
            lim=pairs[IDS[0],'C'][k[:2]+'_limit']
            ax.axhline(lim,ls='--',lw=1,color='#597389',zorder=1)
            ax.set_ylim(bottom=0,top=max(values.max(),lim)*1.15)
        for q,(u,v) in enumerate(values):
            ax.plot([q+.87,q+1.13],[u,v],lw=1.5,c='#91a0ac',zorder=2)
        ax.scatter(x-.13,values[:,0],s=40,c=RUST,zorder=3,edgecolor='white',linewidth=.65)
        ax.scatter(x+.13,values[:,1],s=42,c=TEAL,zorder=3,edgecolor='white',linewidth=.65)
        ax.set_xticks(x,[f'{j:02}' for j in x])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis='both',labelsize=9,length=0,pad=4)
        ax.set_xlim(.48,6.52)
        ax.grid(axis='y',alpha=.25)
        ax.set_title(label,loc='left',fontweight='bold',fontsize=11,pad=8)
    fig.text(.034,.028,'H1 and H2 use noisy complex waves. Dashed lines mark the two one-sided noise reference limits.',color=MUTED,size=9.5)
    save(fig,'paired')

if __name__=='__main__':
    assert read_json(OUT/'seal.json')['prediction_seal']
    with (HERE/'scores.csv').open() as f:
        pairs={(r['object_id'],r['arm']):{k:float(r[k]) for k in ('rel_l2','iou','volume_ratio',
              'h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma','h1_limit','h2_limit')} for r in csv.DictReader(f)}
    with np.load(OUT/'predictions.npz') as a,np.load(DATA/'sealed.npz') as truth:
        sections(a['x'],truth['truth'],truth['names'],pairs)
    paired(pairs)
