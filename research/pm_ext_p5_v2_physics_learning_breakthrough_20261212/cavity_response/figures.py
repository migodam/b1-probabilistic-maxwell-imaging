"""All figures read the same sealed endpoints. No smoothing or postselection."""
from grade import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
INK='#122f42';MUTED='#47637a';EDGE='#d6e1e6';GOOD='#006b68';BAD='#b64c23'
PALETTE=dict(C0='#425f7f',F='#725290',Z='#767045',D='#3769a6',B=GOOD,W=BAD)
TITLES=dict(C0='Direct means',F='Original INR',Z='Zero guide',D='Linear guide',B='Filtered INR',W='Mean response')
ORDER=('C0','F','Z','D','B','W')
MATERIAL=LinearSegmentedColormap.from_list('contrast',['#f5f7f7','#afe0d8','#2d9f9d','#175977','#101b38'])
BIV=LinearSegmentedColormap.from_list('signed',[BAD,'#f6f8f8',GOOD])
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,
        'axes.edgecolor':EDGE,'xtick.color':MUTED,'ytick.color':MUTED,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(BASE/(name+'.png'),dpi=225,facecolor='white')
    fig.savefig(BASE/(name+'.pdf'),facecolor='white')
    plt.close(fig)
def line(fig,x,y,z):
    fig.add_artist(Line2D([x,z],[y,y],lw=.65,c=EDGE,transform=fig.transFigure))

def paired():
    delta={(x['object_id'],x['contrast']):x for x in csv_rows('deltas.csv')}
    scores={(x['object_id'],x['arm']):x for x in csv_rows('scores.csv')}
    fig=plt.figure(figsize=(14.0,9.1))
    fig.text(.032,.935,'One cavity, six materials   /   change from direct physics',weight='bold',size=20)
    fig.text(.033,.890,'Numbers are method minus C0. Teal denotes an improvement, rust a loss. Each metric has a separate color scale.',size=10.5,color=MUTED)
    axes=[]
    for k,(key,title,dirn) in enumerate([('h1','H1   /   new station, RMS per σ',-1),('h2','H2   /   3.36 GHz + new codes, RMS per σ',-1),
                     ('fine_rel_l2','12³ relative material error',-1),('fine_iou','12³ intersection over union',1)]):
        row,col=divmod(k,2)
        x=.149+col*.461
        y=.526-row*.401
        ax=fig.add_axes([x,y,.372,.26])
        axes.append(ax)
        values=np.array([[float(delta[o,a+'-C0'][key]) for o in IDS] for a in ORDER[1:]])
        scale=float(np.abs(values).max())
        colored=dirn*np.sign(values)*np.sqrt(abs(values)/scale)
        ax.imshow(colored,aspect='auto',cmap=BIV,vmin=-1.,vmax=1.,interpolation='none')
        for i in range(5):
            for j in range(6):
                ink='white' if abs(colored[i,j])>.67 else INK
                ax.text(j,i,f'{values[i,j]:+.3f}',ha='center',va='center',size=9.6,color=ink,
                        weight='bold' if i==3 else 'normal')
        ax.text(-.66,-1.22,'C0' if col else 'C0    Direct',ha='right',va='center',color=MUTED,size=9.4)
        for j,o in enumerate(IDS):
            ax.text(j,-1.22,f"{float(scores[o,'C0'][key]):.3f}",ha='center',va='center',color=MUTED,size=9.3)
        ax.set_xticks(range(6),[o[-2:] for o in IDS])
        ax.set_yticks(range(5),[a+'    '+TITLES[a] if col==0 else a for a in ORDER[1:]])
        ax.set_title(title,loc='left',weight='bold',size=11.9,pad=36)
        for a,t in zip(ORDER[1:],ax.get_yticklabels()):
            t.set_color(PALETTE[a]);t.set_weight('bold')
        ax.tick_params(axis='both',length=0,pad=7)
        ax.set_xticks(np.arange(-.5,6.,1.),minor=True)
        ax.set_yticks(np.arange(-.5,5.,1.),minor=True)
        ax.tick_params(which='minor',length=0)
        ax.grid(which='minor',color='white',lw=1.9)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.033,.036,'All forecasts use their own final 12³ material. Six exposed objects, one paired realization each. Intensity scales with the square root of the absolute difference.',size=9.4,color=MUTED)
    save(fig,'paired')

def sections(coarse=False):
    _,pred,_=sealed()
    target=protected()
    truth=target['truth' if coarse else 'truth_fine']
    vols=pred['x' if coarse else 'u']
    methods=('C0','W') if coarse else ORDER
    n=6 if coarse else 12
    w=3.38*(len(methods)+1)+2.6
    fig=plt.figure(figsize=(w,10.25))
    def point(x,y,text,**kw):fig.text(x/w,y,text,**kw)
    point(.29,.945,f'{n}³ material   /   '+('threshold-preserving mean response' if coarse else 'full-wave predictions on the original grid'),size=18.8,weight='bold')
    note=f'Planes at index {n//2} of {n}, zero-based. Occupied cells have χ ≥ 0.35. Color is constant across objects and methods.'
    point(.30,.902,note,size=10.2,color=MUTED)
    norm=Normalize(0.,4.)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=MATERIAL),cax=fig.add_axes([(w-3.16)/w,.941,2.8/w,.013]),ticks=[0,1,2,3,4],orientation='horizontal')
    bar.ax.tick_params(length=2,pad=2,labelsize=8.7)
    bar.outline.set_visible(False)
    point(w-1.8,.964,'Real contrast χ',ha='center',size=9.4)
    for j,a in enumerate(('truth',)+methods):
        l=2.65+j*3.34
        label='Reference' if not j else a+'   /   '+TITLES[a]
        point(l+1.62,.849,label,ha='center',weight='bold',size=11.8,color=PALETTE.get(a,INK))
        for k,z in enumerate(('YZ','XZ','XY','Volume')):point(l+.36+.73*k+.14*(k==3),.822,z,ha='center',color=MUTED,size=8.6)
    for i,o in enumerate(IDS):
        y=.753-.127*i
        point(.28,y+.031,o[-2:]+'   '+str(target['names'][i]).replace('_',' ').capitalize(),size=9.1,weight='bold')
        point(.28,y+.003,'Reference volume',color=MUTED,size=9.1)
        point(.28,y-.024,f'{np.count_nonzero(truth[i]>=.35)} occupied cells',size=9.1)
        for j,v in enumerate([truth[i]]+[vols[i,ORDER.index(a)] for a in methods]):
            l=2.65+j*3.34
            for k in range(3):
                ax=fig.add_axes([(l+.73*k)/w,y-.034,.705/w,.069])
                ax.imshow(np.take(v,n//2,axis=k).T,origin='lower',interpolation='none',norm=norm,cmap=MATERIAL)
                ax.set_axis_off()
            ax=fig.add_axes([(l+2.11)/w,y-.0525,1.11/w,.108],projection='3d')
            ax.voxels(v>=.35,facecolors=MATERIAL(norm(v)),edgecolors='#659696',linewidth=.16,shade=False)
            ax.set(xlim=(0,n),ylim=(0,n),zlim=(0,n))
            ax.set_proj_type('ortho');ax.view_init(24,-56)
            ax.set_box_aspect([1,1,1],zoom=1.4)
            ax.set_axis_off()
        line(fig,.28/w,y-.063,(w-.2)/w)
    point(.28,.018,'C0, F, Z, D and B have exactly the same block averages. W preserves their threshold mask.' if coarse else
        '3 GHz fit    /    4 active ports    /    20 codes    /    75 dB    /    2 Ω    /    1 dB one way',size=9.5,color=MUTED)
    save(fig,'coarse' if coarse else 'sections')

def modes():
    exposure=csv_rows('weak_components.csv')
    changes=csv_rows('components.csv')
    fig,axes=plt.subplots(2,2,figsize=(13.9,8.1))
    fig.subplots_adjust(left=.078,right=.972,top=.768,bottom=.112,hspace=.57,wspace=.23)
    fig.text(.03,.926,'Which part of the material moves the unseen waves?',weight='bold',size=19)
    fig.text(.03,.879,'Contributions to the signed change in RMS per σ. Negative totals favor the first method in the comparison.',color=MUTED,size=10.7)
    cols=('#267ea1','#b16839','#7660a5')
    for x,l,c in zip((.032,.26,.488,.713),('Visible detail  /  mean','Weak detail  /  all detail','Nonlinear remainder','◆    Net change'),(*cols,INK)):
        fig.text(x,.832,l,color=c,size=10,weight='bold')
    for i in range(2):
        for j,g in enumerate(('h1','h2')):
            ax=axes[i,j]
            tag='B-F' if i==0 else 'W-C0'
            source=exposure if i==0 else changes
            fields=('visible','weak','nonlinear') if i==0 else ('mean','detail','remainder')
            selected=[r for r in source if r['contrast']==tag and r['group']==g]
            assert [r['object_id'] for r in selected]==IDS
            X=np.array([[float(r[f]) for f in fields] for r in selected])
            y=np.array([float(r['delta']) for r in selected])
            assert np.max(abs(X.sum(1)-y))<1.e-9
            x=np.arange(1,7)
            hi=np.zeros(6);lo=np.zeros(6)
            for k,c in enumerate(cols):
                z=X[:,k]
                ax.bar(x,z,bottom=np.where(z<0,lo,hi),color=c,width=.52,zorder=2)
                hi+=np.maximum(z,0.);lo+=np.minimum(z,0.)
            ax.scatter(x,y,s=40,color=INK,marker='D',edgecolor='white',linewidth=.7,zorder=3)
            ax.axhline(0,lw=.65,c=MUTED)
            ax.set_title(('B − F   /   split by fit visibility' if not i else 'W − C0   /   mean and detail response')+'   ·   '+g.upper(),loc='left',pad=11,weight='bold',size=11.2)
            ax.set_xticks(x,[o[-2:] for o in IDS])
            ax.set_ylim(lo.min()-.09*np.ptp(np.r_[lo,hi]),hi.max()+.1*np.ptp(np.r_[lo,hi]))
            ax.tick_params(length=0,pad=6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(axis='y',alpha=.26,zorder=1)
    fig.text(.03,.027,'Top row uses fit tangent modes above and below s² = 8. Bottom row uses block averages and zero-mean details. Panels have separate scales.',size=9.8,color=MUTED)
    save(fig,'modes')

if __name__=='__main__':
    assert spec()['arms']==list(ORDER)
    assert read_json(BASE/'verification.json')['count']==36
    paired();modes();sections();sections(coarse=True)
