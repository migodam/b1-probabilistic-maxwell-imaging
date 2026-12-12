"""Publication figures drawn directly from the post-seal contrast and port scores."""
import csv
from engine import ROOT,HERE,DATA,OUT,IDS,ARMS,read_json,np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import MaxNLocator

INK='#132c3f'
MUTED='#536877'
TEAL='#007d78'
RUST='#bb4e28'
PURPLE='#715aaf'
PALETTE=(RUST,PURPLE,TEAL)
PAPER='#ffffff'
cm=LinearSegmentedColormap.from_list('contrast',['#f3f6f7','#a6ddd3','#239a98','#164d68','#101b38'])
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,
        'axes.edgecolor':'#d0d6da','xtick.color':MUTED,'ytick.color':MUTED,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
    fig.savefig(HERE/(name+'.pdf'),facecolor=PAPER)
    fig.savefig(HERE/(name+'.png'),dpi=250,facecolor=PAPER)
    plt.close(fig)

def sections(pred,ref,names,pairs):
    fig=plt.figure(figsize=(18.3,9.55))
    fig.text(.026,.957,'Closed PEC cavity   /   recovered contrast',size=20,weight='bold')
    fig.text(.026,.919,'Three orthogonal sections at index 3 of 6 (zero-based) and occupied voxels at χ ≥ 0.35.  All views share one scale.',size=10.1,color=MUTED)
    norm=Normalize(0.,4.)
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.786,.938,.185,.014]),
                    ticks=[0,1,2,3,4],orientation='horizontal')
    cb.ax.tick_params(length=2,pad=2,labelsize=8.5)
    cb.outline.set_visible(False)
    fig.text(.879,.962,'Real contrast χ',ha='center',size=10)
    width=.046
    for j,(label,col) in enumerate(zip(('Reference  •  6³','C  •  isotropic prior','D  •  physical edges','B  •  neural edges'),(INK,*PALETTE))):
        left=.156+j*.208
        fig.text(left+.099,.862,label,ha='center',color=col,size=13,weight='bold')
        for l,desc in enumerate(('YZ','XZ','XY','Volume')):
            fig.text(left+(.5+l)*.047+(l==3)*.008,.836,desc,ha='center',size=9,color=MUTED)
    for i,obj in enumerate(IDS):
        ym=.771-i*.131
        fig.text(.026,ym+.032,f'{i+1:02}   '+str(names[i]).replace('_',' ').capitalize(),size=8.8,weight='bold')
        fig.text(.026,ym,'Volume / reference',size=8.7,color=MUTED)
        for j,arm in enumerate(ARMS):
            fig.text(.026+.042*j,ym-.027,f"{arm}  {pairs[obj,arm]['volume_ratio']:.2f}×",size=8.65,
                      color=PALETTE[j],weight='bold')
        for j,a in enumerate([ref[i],*pred[i]]):
            left=.156+j*.208
            for l in range(3):
                ax=fig.add_axes([left+l*.047,ym-.044,width,width*18.3/9.55])
                ax.imshow(np.take(a,3,axis=l).T,origin='lower',norm=norm,cmap=cm,interpolation='nearest')
                ax.set_axis_off()
            ax=fig.add_axes([left+.139,ym-.060,.066,.121],projection='3d')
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
    fig,axs=plt.subplots(2,2,figsize=(11.2,7.25))
    fig.subplots_adjust(top=.793,left=.09,right=.966,bottom=.12,wspace=.22,hspace=.52)
    fig.text(.036,.926,'Closed cavity   /   six independent materials',weight='bold',size=18)
    for x,label,col in zip((.036,.21,.399),('C   isotropic prior','D   physical edges','B   neural edges'),PALETTE):
        fig.text(x,.867,label,color=col,weight='bold',size=10.5)
    fig.text(.575,.867,'Same raw waves, box constraints and 210 s budget',size=10,color=MUTED)
    for ax,(k,label) in zip(axs.ravel(),[('rel_l2','6³ relative L2   /   lower is better'),('iou','Volume IoU   /   higher is better'),
             ('h1_noisy_rms_over_sigma','H1   /   unseen station, RMS per σ'),
             ('h2_noisy_rms_over_sigma','H2   /   3.36 GHz, RMS per σ')]):
        values=np.array([[pairs[o,a][k] for a in ARMS] for o in IDS])
        x=np.arange(6)+1
        if k.startswith('h'):
            lim=pairs[IDS[0],'C'][k[:2]+'_limit']
            ax.axhline(lim,ls='--',lw=1,color='#597389',zorder=1)
            ax.set_ylim(bottom=0,top=max(values.max(),lim)*1.17)
        for q,v in enumerate(values):ax.plot(q+np.array([.8,1.,1.2]),v,lw=1.75,c='#91a0ac',zorder=2)
        for j,col in enumerate(PALETTE):
            ax.scatter(x+.2*(j-1),values[:,j],s=45,c=col,zorder=3,edgecolor='white',linewidth=.65)
        ax.set_xticks(x,[f'{j:02}' for j in x])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis='both',labelsize=9,length=0,pad=4)
        ax.set_xlim(.48,6.52)
        ax.grid(axis='y',alpha=.25)
        ax.set_title(label,loc='left',fontweight='bold',fontsize=11,pad=8)
    fig.text(.036,.028,'Dashed lines show noise reference limits. Predictions use the same sealed materials in all four panels.',color=MUTED,size=9.5)
    save(fig,'paired')

def mechanism():
    with (HERE/'decomposition.csv').open() as handle: rows=list(csv.DictReader(handle))
    fig,axs=plt.subplots(2,2,figsize=(11.3,7.2))
    fig.subplots_adjust(top=.791,left=.09,right=.966,bottom=.12,wspace=.215,hspace=.54)
    fig.text(.036,.925,'Where does the held-out wave error come from?',weight='bold',size=18)
    for x,label,col in zip((.036,.245,.46,.692),('C   isotropic prior','D   physical edges','B   neural edges','+    coarse truth replay'),(*PALETTE,INK)):
        fig.text(x,.865,label,color=col,weight='bold',size=10.5)
    for j,group in enumerate(('h1','h2')):
        col=[r for r in rows if r['group']==group]
        for i,(key,title) in enumerate((('clean_rms','Clean residual, RMS per σ'),
                                         ('cosine','Cosine of mesh and estimation errors'))):
            ax=axs[i,j]
            t=np.arange(1,7)
            for h,arm in enumerate(ARMS):
                values=[float(r[key]) for r in col if r['arm']==arm]
                ax.scatter(t+.19*(h-1),values,s=45,c=PALETTE[h],zorder=3,edgecolor='white',linewidth=.65)
            if i==0:
                values=[float(r['mesh_rms']) for r in col if r['arm']=='C']
                ax.scatter(t,values,s=65,c=INK,zorder=2,marker='+',linewidth=1.65)
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0,ls='--',lw=1,color=MUTED,zorder=1)
                ax.set_ylim(-1.085,.085)
                ax.axhspan(-1.085,0,color='#e9f7f6')
            ax.set_xticks(t,[f'{q:02}' for q in t])
            if i==1:ax.set_yticks([-1.,-.75,-.5,-.25,0.])
            else:ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(axis='both',labelsize=9,length=0,pad=4)
            ax.set_xlim(.47,6.53)
            ax.grid(axis='y',alpha=.27)
            ax.set_title(group.upper()+'    /    '+title,loc='left',fontweight='bold',fontsize=11,pad=8)
    fig.text(.036,.028,'Green shading indicates partial cancellation. The coarse truth replay uses labels only after all predictions have been sealed.',color=MUTED,size=9.5)
    save(fig,'mechanism')

def signed():
    with (HERE/'signed.csv').open() as handle:rows=list(csv.DictReader(handle))
    fig,axs=plt.subplots(1,2,figsize=(12,5.3))
    fig.subplots_adjust(top=.69,left=.062,right=.9,bottom=.19,wspace=.39)
    fig.text(.032,.905,'Neural vs. physical edges   /   what changes the measured residual?',weight='bold',size=17)
    colors=['#007d78','#7961ac','#d07f2d']
    for x,label,col in zip((.032,.278,.47,.67),('Estimated material','Grid mismatch','Measurement noise','◆    Signed RMS change, B − D'),(*colors,INK)):
        fig.text(x,.807,label,color=col,weight='bold',size=10.3)
    for j,group in enumerate(('h1','h2')):
        sample=[r for r in rows if r['group']==group and r['contrast']=='B-D']
        ax=axs[j]
        y=np.arange(6,0,-1)
        parts=np.array([[float(r[k])/float(r['sum_rms']) for k in
                ('estimate_square','mesh_cross','noise_cross')] for r in sample])
        left=np.zeros((2,6))
        for l,col in enumerate(colors):
            v=parts[:,l]
            where=np.where(v<0,left[0],left[1])
            ax.barh(y,v,left=where,height=.43,color=col,edgecolor='none',zorder=2)
            left[0]+=np.minimum(0,v)
            left[1]+=np.maximum(0,v)
        net=np.array([float(r['signed_rms_delta']) for r in sample])
        np.testing.assert_allclose(parts.sum(axis=1),net,atol=1e-11)
        ax.scatter(net,y,s=38,marker='D',c=INK,zorder=4,edgecolor='white',linewidth=.65)
        for q,n in zip(y,net):ax.text(.169,q,f'{n:+.5f}',va='center',color=INK,fontsize=9.2)
        ax.axvline(0,lw=.85,c=MUTED,zorder=1)
        ax.set_xlim(-.16,.16)
        ax.set_ylim(.45,6.55)
        ax.set_yticks(y,[f'{k:02}' for k in range(1,7)])
        ax.set_xticks(np.arange(-.15,.151,.05))
        ax.tick_params(axis='both',labelsize=9,length=0,pad=5)
        ax.grid(axis='x',alpha=.25)
        ax.set_title(('H1    /    unseen station','H2    /    3.36 GHz')[j],loc='left',weight='bold',pad=9)
        ax.text(.169,6.98,'Net / σ',color=MUTED,weight='bold',size=9)
    fig.text(.032,.053,'Negative changes favor B. Each contribution is divided by the sum of the two RMS errors. Bars can cancel.',color=MUTED,size=10)
    save(fig,'signed')

if __name__=='__main__':
    assert read_json(OUT/'seal.json')['prediction_seal']
    with (HERE/'scores.csv').open() as f:
        pairs={(r['object_id'],r['arm']):{k:float(r[k]) for k in ('rel_l2','iou','volume_ratio',
              'h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma','h1_limit','h2_limit')} for r in csv.DictReader(f)}
    with np.load(OUT/'predictions.npz') as a,np.load(DATA/'sealed.npz') as truth:
        sections(a['x'],truth['truth'],truth['names'],pairs)
    paired(pairs)
    mechanism()
    signed()
