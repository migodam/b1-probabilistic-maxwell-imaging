"""Re-render comparisons only from the sealed contrasts and post-seal raw scores."""
from score import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
INK='#102d42';MUTED='#527082';GRID='#dae4e6'
palette=dict(C0='#2b577e',C='#b3572a',D='#7659ad',B='#017d76')
names=dict(C0='Direct LM',C='Block means',D='Linear guide',B='Neural guide')
order=tuple(a for a in ('C0','C','D','B') if a in ARMS)
color=LinearSegmentedColormap.from_list('material',['#f5f7f7','#afe0d8','#2d9f9d','#175977','#101b38'])
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,
        'axes.edgecolor':GRID,'xtick.color':MUTED,'ytick.color':MUTED,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
def save(fig,key):
    fig.savefig(HERE/(key+'.png'),dpi=230,facecolor='white')
    fig.savefig(HERE/(key+'.pdf'),facecolor='white')
    plt.close(fig)
def line(fig,x,y,z):
    fig.add_artist(Line2D([x,z],[y,y],lw=.55,c=GRID,transform=fig.transFigure))
def materials(pairs):
    with np.load(OUT/'predictions.npz') as p,np.load(DATA/'sealed.npz') as vault:
        volumes=p['u'];truth=vault['truth_fine'];labels=vault['names']
    fig=plt.figure(figsize=((19.8 if NA==4 else 16.2),9.9))
    fig.text(.021,.952,'Subcell refinement   /   full 12³ PEC model',size=20,weight='bold')
    fig.text(.021,.912,'Sections through index 6 of 12 (zero-based). Occupied voxels show χ ≥ 0.35. Volumes and slices share the same scale.',size=10.4,color=MUTED)
    norm=Normalize(0.,4.)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=color),cax=fig.add_axes([.787,.936,.183,.014]),
                    ticks=[0,1,2,3,4],orientation='horizontal')
    bar.ax.tick_params(length=2,pad=2,labelsize=8.5)
    bar.outline.set_visible(False)
    fig.text(.878,.96,'Real contrast χ',ha='center',size=10)
    w=.172 if NA==4 else .204
    width=w/.172
    for j,arm in enumerate(('truth',)+order):
        left=(.124 if NA==4 else .157)+j*w
        name='Reference' if j==0 else arm+'   /   '+names[arm]
        fig.text(left+.079*width,.853,name,ha='center',color=INK if j==0 else palette[arm],size=12,weight='bold')
        for k,label in enumerate(('YZ','XZ','XY','Volume')):
            fig.text(left+((.5+k)*.038+(k==3)*.006)*width,.825,label,ha='center',size=8.8,color=MUTED)
    for i,obj in enumerate(IDS):
        y=.758-i*.128
        fig.text(.021,y+.039,f'{i+1:02}   '+str(labels[i]).replace('_',' ').capitalize(),size=8.6,weight='bold')
        fig.text(.021,y+.010,'12³ volume / reference',size=8.5,color=MUTED)
        for j,arm in enumerate(order):
            ratio=float(pairs[obj,arm]['fine_volume_ratio'])
            fig.text(.021+.048*(j%2),y-.018-.024*(j//2),f'{arm}  {ratio:.2f}×',size=8.4,
                color=palette[arm],weight='bold')
        for j,v in enumerate([truth[i]]+[volumes[i,ARMS.index(arm)] for arm in order]):
            left=(.124 if NA==4 else .157)+j*w
            for k in range(3):
                ax=fig.add_axes([left+k*.038*width,y-.037,.037*width,.074])
                ax.imshow(np.take(v,6,axis=k).T,origin='lower',interpolation='nearest',norm=norm,cmap=color)
                ax.set_axis_off()
            ax=fig.add_axes([left+.109*width,y-.055,.059*width,.115],projection='3d')
            ax.voxels(v>=.35,facecolors=color(norm(v)),edgecolors='#619092',linewidth=.145,shade=False)
            ax.set(xlim=(0,12),ylim=(0,12),zlim=(0,12))
            ax.set_proj_type('ortho');ax.view_init(24,-56)
            ax.set_box_aspect([1,1,1],zoom=1.35)
            ax.set_axis_off()
        line(fig,.021,y-.064,.976)
    fig.text(.021,.022,'3.00 GHz    /    12 aperture modes    /    20 codes    /    4 driven ports    /    75 dB',size=9.2,color=MUTED)
    fig.text(.976,.022,('C, D and B' if NA==4 else 'C0, D and B')+' preserve the same 216 averages. Only the 12³ fields can differ.',ha='right',size=9.2,color=MUTED)
    save(fig,'sections')

def paired(pairs):
    fig,axs=plt.subplots(2,2,figsize=(11.8,7.5))
    fig.subplots_adjust(top=.775,left=.081,right=.968,bottom=.119,wspace=.215,hspace=.57)
    fig.text(.034,.922,('Same cavity, six materials   /   paired estimates' if NA==4 else 'Direct LM starting point   /   updated details only'),weight='bold',size=18.5)
    for a,x in zip(order,(.036,.257,.48,.735) if NA==4 else (.036,.36,.70)):
        fig.text(x,.845,a+'   '+names[a],weight='bold',color=palette[a],size=11.)
    for ax,(key,title) in zip(axs.ravel(),[('fine_rel_l2','12³ material error    /    lower is better'),
                ('fine_iou','12³ IoU    /    higher is better'),('h1_noisy_rms_over_sigma','H1    /    new station, RMS per σ'),
                ('h2_noisy_rms_over_sigma','H2    /    3.36 GHz and new codes, RMS per σ')]):
        values=np.array([[float(pairs[obj,a][key]) for a in order] for obj in IDS])
        offsets=np.linspace(-.25,.25,len(order))
        for i,v in enumerate(values):
            ax.plot(i+1+offsets,v,lw=1.4,c='#97aaba',zorder=2)
        if key.startswith('h'):
            limit=float(pairs[IDS[0],order[0]][key[:2]+'_limit'])
            ax.axhline(limit,lw=1.,ls='--',c=MUTED,zorder=1)
            ax.set_ylim(bottom=0.,top=max(values.max(),limit)*1.15)
        for k,a in enumerate(order):
            ax.scatter(np.arange(6)+1+offsets[k],values[:,k],s=37,c=palette[a],edgecolor='white',linewidth=.55,zorder=3)
        ax.set_xticks(np.arange(1,7),[f'{j:02}' for j in range(1,7)])
        ax.tick_params(axis='both',labelsize=9,length=0,pad=5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.set_xlim(.48,6.52)
        ax.grid(axis='y',alpha=.29);ax.set_title(title,loc='left',weight='bold',size=11.1,pad=9)
    fig.text(.034,.029,'All four metrics use one locked 12³ output per arm. Dashed lines mark the two thermal noise reference limits.',size=9.6,color=MUTED)
    save(fig,'paired')

def increments():
    data=csvrows(HERE/'signed.csv')
    contrasts=['B-C','B-D','B-C0'] if NA==4 else ['B-C0','B-D']
    fig,axs=plt.subplots(len(contrasts),2,figsize=(12.4,8.2))
    fig.subplots_adjust(left=.121,right=.97,top=.814,bottom=.131,wspace=.25,hspace=.35)
    fig.text(.032,.929,'What changes the measured complex wave error?',size=18.5,weight='bold')
    cols=('#bd6a2d','#037c73','#7470ab')
    for label,x,col in zip(('Squared shift','Clean cross term','Noise cross term','◆   Net change in RMS'),(.033,.238,.465,.694),(*cols,INK)):
        fig.text(x,.872,label,color=col,weight='bold',size=10.5)
    for i,contrast in enumerate(contrasts):
        for j,g in enumerate(('h1','h2')):
            ax=axs[i,j]
            sub=[r for r in data if r['group']==g and r['contrast']==contrast]
            v=np.array([[float(r[k]) for k in ('shift_square','clean_cross','noise_cross')] for r in sub])
            target=np.array([float(r['raw_score_delta']) for r in sub])
            ratio=(np.array([float(r['raw_square_delta']) for r in sub])/target)
            v/=ratio[:,None]
            assert np.max(abs(v.sum(1)-target))<1e-8
            x=np.arange(1,7);lo=np.zeros(6);hi=np.zeros(6)
            for k,col in enumerate(cols):
                w=v[:,k];ax.bar(x,w,bottom=np.where(w<0,lo,hi),color=col,width=.47,edgecolor='none')
                hi+=np.maximum(w,0);lo+=np.minimum(w,0)
            ax.axhline(0,lw=.8,color=MUTED)
            ax.scatter(x,target,c=INK,s=31,marker='D',edgecolor='white',linewidth=.55,zorder=4)
            ax.set_xticks(x,[f'{q:02}' for q in x])
            ax.tick_params(axis='both',labelsize=9,length=0,pad=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_ylim(min(lo.min(),0)-.12*np.ptp(np.r_[lo,hi]),max(0,hi.max())+.12*np.ptp(np.r_[lo,hi]))
            ax.grid(axis='y',alpha=.20)
            if not i:ax.set_title(('H1   /   new station','H2   /   3.36 GHz')[j],loc='left',weight='bold',size=11.6,pad=9)
            if j==0:ax.text(-.176,.5,contrast.replace('-',' − '),transform=ax.transAxes,ha='center',va='center',size=10,weight='bold')
    fig.text(.033,.033,'Negative net changes favor B. Each contribution uses the sum of the two RMS errors as its divisor. Scales differ across panels.',color=MUTED,size=9.8)
    save(fig,'increments')

if __name__=='__main__':
    assert read_json(HERE/'verification.json')['count']==NPOINTS
    pairs={(r['object_id'],r['arm']):r for r in csvrows(HERE/'scores.csv')}
    paired(pairs);increments();materials(pairs)
