"""All figures read the same sealed endpoints. No smoothing or postselection."""
from grade import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
INK='#122f42';MUTED='#47637a';EDGE='#d6e1e6';GOOD='#006b68';BAD='#b64c23'
PALETTE=dict(C0='#425f7f',J='#635699',D='#4778a5',B=GOOD,N='#985c2e')
TITLES=dict(C0='Direct means',N='Fixed means',J='Free means',D='Trilinear + trace',B='Neural + trace')
ORDER=('C0','N','J','D','B')
LABELS=[('R' if i<6 else 'T')+o[-2:] for i,o in enumerate(OBJECTS)]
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
    fig=plt.figure(figsize=(19.7,12.8))
    fig.text(.032,.935,'Do new stations, new codes and material maps improve together?',weight='bold',size=20)
    fig.text(.033,.890,'R01–06    Earlier materials, replayed        /        T01–06    New materials        /        Numbers are changes from C0. Teal indicates improvement, rust a loss.',size=10.5,color=MUTED)
    axes=[]
    for k,(key,title,dirn) in enumerate([('h1','H1   /   new station, RMS per σ',-1),('h2','H2   /   3.36 GHz + new codes, RMS per σ',-1),
                     ('fine_rel_l2','12³ relative material error',-1),('fine_iou','12³ intersection over union',1),('rel_l2','6³ relative material error',-1),('iou','6³ intersection over union',1)]):
        row,col=divmod(k,2)
        x=.122+col*.446
        y=.646-row*.285
        ax=fig.add_axes([x,y,.408,.163])
        axes.append(ax)
        values=np.array([[float(delta[o,a+'-C0'][key]) for o in OBJECTS] for a in ORDER[1:]])
        scale=max(1.e-10,float(np.abs(values).max()))
        colored=dirn*np.sign(values)*np.sqrt(abs(values)/scale)
        ax.imshow(colored,aspect='auto',cmap=BIV,vmin=-1.,vmax=1.,interpolation='none')
        for i in range(4):
            for j in range(ND):
                ink='white' if abs(colored[i,j])>.67 else INK
                ax.text(j,i,(f'{values[i,j]:+.3f}' if abs(values[i,j])>=.0005 else (f'{values[i,j]:+.0e}' if values[i,j]!=0 else '0')),ha='center',va='center',size=8.4,color=ink,
                        weight='bold' if i==3 else 'normal')
        ax.text(-.66,-.94,'C0' if col else 'C0    Direct',ha='right',va='center',color=MUTED,size=9.4)
        for j,o in enumerate(OBJECTS):
            ax.text(j,-.94,f"{float(scores[o,'C0'][key]):.3f}",ha='center',va='center',color=MUTED,size=8.5)
        ax.set_xticks(range(ND),LABELS)
        ax.set_yticks(range(4),[a+'    '+TITLES[a] if col==0 else a for a in ORDER[1:]])
        ax.set_title(title,loc='left',weight='bold',size=11.9,pad=30)
        for a,t in zip(ORDER[1:],ax.get_yticklabels()):
            t.set_color(PALETTE[a]);t.set_weight('bold')
        ax.tick_params(axis='both',length=0,pad=7)
        ax.set_xticks(np.arange(-.5,ND,1.),minor=True)
        ax.set_yticks(np.arange(-.5,4.,1.),minor=True)
        ax.tick_params(which='minor',length=0)
        ax.grid(which='minor',color='white',lw=1.5)
        ax.axvline(5.5,color='white',lw=5.)
        ax.axvline(5.5,color=MUTED,lw=.7)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.033,.036,'One paired observation per material. Each method uses its own final 12³ material. Intensity scales with the square root of the absolute change, with a separate scale per metric.',size=9.4,color=MUTED)
    save(fig,'paired')

def sections(panel,n=12):
    _,pred,_=sealed()
    target=protected()
    ix=slice(0,6) if panel=='replay' else slice(6,12)
    truth=target['truth_fine' if n==12 else 'truth'][ix]
    vols=pred['u' if n==12 else 'x'][ix]
    methods=ORDER
    w=3.38*(len(methods)+1)+2.6
    fig=plt.figure(figsize=(w,10.25))
    def point(x,y,text,**kw):fig.text(x/w,y,text,**kw)
    point(.29,.945,f'{n}³ material   /   '+('six earlier materials, replayed' if panel=='replay' else 'six new independent material draws'),size=18.8,weight='bold')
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
    for i,o in enumerate(OBJECTS[ix]):
        y=.753-.127*i
        point(.28,y+.031,LABELS[ix][i]+'   '+(str(target['names'][ix][i]).replace('_',' ').capitalize() if panel=='replay' else 'Random field '+str(i%4+1)),size=9.1,weight='bold')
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
    point(.28,.018,        '3 GHz fit    /    4 active ports    /    20 codes    /    75 dB    /    2 Ω    /    1 dB one way',size=9.5,color=MUTED)
    save(fig,('sections_' if n==12 else 'means_')+panel)


def comparisons():
    ds={(v['object_id'],v['contrast']):v for v in csv_rows('deltas.csv')}
    fig,axs=plt.subplots(3,2,figsize=(16.5,11.8))
    fig.subplots_adjust(left=.067,right=.973,bottom=.088,top=.786,wspace=.18,hspace=.57)
    fig.text(.037,.938,'What is gained by releasing the means and using the residual history?',weight='bold',size=18.6)
    fig.text(.038,.895,'Each segment compares two independent solves on the same object. The same solver and stopping tests apply to all arms.',size=10.8,color=MUTED)
    methods=[('J-N','J','Release means','o'),('B-J','B','Add residual history','s'),('B-D','D','Replace interpolation with INR','D')]
    for i,(tag,key,title,marker) in enumerate(methods):
        fig.text(.038+i*.308,.851,tag.replace('-',' − ')+'      '+title,color=PALETTE[key],weight='bold',size=11.5)
    idx=np.arange(ND)
    for ax,(key,title) in zip(axs.ravel(),[('h1','H1   /   new station, RMS per σ'),('h2','H2   /   new frequency, RMS per σ'),
            ('fine_rel_l2','12³ relative material error'),('fine_iou','12³ intersection over union'),('rel_l2','6³ relative material error'),('iou','6³ intersection over union')]):
        ax.axhline(0.,lw=.75,color=INK);ax.axvline(5.5,color=MUTED,lw=.65,ls='--')
        for i,(tag,k,_,marker) in enumerate(methods):
            x=idx+.21*(i-1);y=[float(ds[o,tag][key]) for o in OBJECTS]
            ax.vlines(x,0.,y,color=PALETTE[k],lw=1.35)
            ax.scatter(x,y,color=PALETTE[k],s=31.,marker=marker,edgecolors='white',linewidths=.55,zorder=3)
        ax.set_xticks(idx,LABELS,size=8.4)
        ax.set_xlim(-.55,11.55)
        ax.set_title(title,loc='left',weight='bold',size=11.,pad=9.)
        ax.tick_params(axis='both',length=0,pad=5)
        ax.grid(axis='y',lw=.58,color=EDGE)
        ax.set_axisbelow(True);ax.margins(y=.15)
    fig.text(.037,.027,'R   replayed materials       /       T   new draws       /       Negative is better for errors. Positive is better for intersection over union. Vertical scales vary.',size=10.2,color=MUTED)
    save(fig,'comparisons')

def trace():
    rr=[x for x in csv_rows('orbit.csv') if x['arm']=='B']
    comp={(q['object_id'],q['group']):q for q in csv_rows('components.csv') if q['contrast']=='B-J'}
    fig=plt.figure(figsize=(16.5,9.7))
    fig.text(.038,.936,'Residual history and extrapolation',size=20,weight='bold')
    fig.text(.038,.884,'Top    /    Weight reduction at the B proposals.        Bottom    /    Wave error change when adding the residual history to J.',size=10.7,color=MUTED)
    for k,(title,key) in enumerate([('Effective dimensions removed, out of 400','df'),('Residual energy downweighted (%)','fraction_removed')]):
        ax=fig.add_axes([.071+.477*k,.562,.413,.232])
        for it,col in enumerate([GOOD,'#6575ba','#b25933']):
            vals=[next((float(x[key]) for x in rr if x['object_id']==o and int(x['step'])==it+1),np.nan) for o in OBJECTS]
            ax.bar(np.arange(12)+.23*(it-1),np.array(vals)*(100 if k else 1),width=.215,label='Trial '+str(it+1),color=col)
        ax.set_title(title,loc='left',weight='bold',size=11.8,pad=12.)
        if not k:ax.legend(frameon=False,bbox_to_anchor=(.97,1.36),ncol=3,fontsize=8.5,loc='upper right')
    for k,g in enumerate(['h1','h2']):
        ax=fig.add_axes([.071+.477*k,.132,.413,.245])
        for it,(key,color) in enumerate([('mean','#4778a5'),('detail','#723c80'),('remainder','#cd804b')]):
            ax.bar(np.arange(12)+.23*(it-1),[float(comp[o,g][key]) for o in OBJECTS],width=.215,color=color,label=key.capitalize())
        ax.scatter(range(12),[float(comp[o,g]['delta']) for o in OBJECTS],color=INK,edgecolors='white',s=32,zorder=4,label='Sum')
        ax.axhline(0.,lw=.72,color=INK)
        ax.set_title(g.upper()+'   /   signed contributions to ΔRMS, per σ',loc='left',weight='bold',size=11.3,pad=12.)
        if not k:ax.legend(frameon=False,bbox_to_anchor=(.97,1.38),ncol=4,fontsize=8.5,loc='upper right')
    for ax in fig.axes:
        ax.axvline(5.5,lw=.7,ls='--',color=MUTED)
        ax.set_xticks(range(12),LABELS,size=8.6);ax.set_xlim(-.58,11.58)
        ax.grid(axis='y',lw=.6,color=EDGE);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
    fig.text(.037,.036,'R   earlier materials       /       T   new draws       /       Bottom panels split wave changes using the C0 Jacobian. Negative contributions reduce error.',size=10.,color=MUTED)
    save(fig,'response')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if 'diagnostics' in sys.argv:trace()
        elif 'charts' in sys.argv:paired();trace()
        else:
            paired();comparisons()
            for group_name in ('replay','new'):
                for n in (6,12):sections(group_name,n)
