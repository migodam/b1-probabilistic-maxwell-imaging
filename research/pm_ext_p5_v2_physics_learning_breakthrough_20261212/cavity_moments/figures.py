"""All figures read the same sealed endpoints. No smoothing or postselection."""
from grade import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
INK='#122f42';MUTED='#47637a';EDGE='#d6e1e6';GOOD='#006b68';BAD='#b64c23'
PALETTE=dict(C0='#425f7f',D='#4778a5',B=GOOD,N='#985c2e')
TITLES=dict(C0='Direct means',N='7 modes, neural',D='3 axes, trilinear',B='3 axes, neural')
ORDER=('C0','N','D','B')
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
    fig=plt.figure(figsize=(19.7,9.4))
    fig.text(.032,.935,'Do three moments preserve spatial detail and predict new waves?',weight='bold',size=20)
    fig.text(.033,.890,'R01–06    Earlier materials, replayed        /        T01–06    New materials        /        Numbers are changes from C0. Teal indicates improvement, rust a loss.',size=10.5,color=MUTED)
    axes=[]
    for k,(key,title,dirn) in enumerate([('h1','H1   /   new station, RMS per σ',-1),('h2','H2   /   3.36 GHz + new codes, RMS per σ',-1),
                     ('fine_rel_l2','12³ relative material error',-1),('fine_iou','12³ intersection over union',1)]):
        row,col=divmod(k,2)
        x=.122+col*.446
        y=.515-row*.397
        ax=fig.add_axes([x,y,.408,.255])
        axes.append(ax)
        values=np.array([[float(delta[o,a+'-C0'][key]) for o in OBJECTS] for a in ORDER[1:]])
        scale=max(1.e-10,float(np.abs(values).max()))
        colored=dirn*np.sign(values)*np.sqrt(abs(values)/scale)
        ax.imshow(colored,aspect='auto',cmap=BIV,vmin=-1.,vmax=1.,interpolation='none')
        for i in range(3):
            for j in range(ND):
                ink='white' if abs(colored[i,j])>.67 else INK
                ax.text(j,i,(f'{values[i,j]:+.3f}' if abs(values[i,j])>=.0005 else (f'{values[i,j]:+.0e}' if values[i,j]!=0 else '0')),ha='center',va='center',size=8.4,color=ink,
                        weight='bold' if i==2 else 'normal')
        ax.text(-.66,-.94,'C0' if col else 'C0    Direct',ha='right',va='center',color=MUTED,size=9.4)
        for j,o in enumerate(OBJECTS):
            ax.text(j,-.94,f"{float(scores[o,'C0'][key]):.3f}",ha='center',va='center',color=MUTED,size=8.5)
        ax.set_xticks(range(ND),LABELS)
        ax.set_yticks(range(3),[a+'    '+TITLES[a] if col==0 else a for a in ORDER[1:]])
        ax.set_title(title,loc='left',weight='bold',size=11.9,pad=36)
        for a,t in zip(ORDER[1:],ax.get_yticklabels()):
            t.set_color(PALETTE[a]);t.set_weight('bold')
        ax.tick_params(axis='both',length=0,pad=7)
        ax.set_xticks(np.arange(-.5,ND,1.),minor=True)
        ax.set_yticks(np.arange(-.5,3.,1.),minor=True)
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



def panel(ax,title):
    ax.axvline(5.5,lw=.9,color=MUTED,ls='--')
    ax.set_xticks(range(12),LABELS,size=8.8);ax.set_xlim(-.58,11.58)
    ax.grid(axis='y',lw=.6,color=EDGE);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
    ax.set_title(title,loc='left',weight='bold',size=11.4,pad=12.)

def visibility():
    read={(x['object_id'],x['band']):x for x in csv_rows('visibility.csv') if x['subset']=='active'}
    ref={x['object_id']:x for x in csv_rows('oracle.csv')}
    fig=plt.figure(figsize=(16.2,10.5))
    fig.text(.041,.941,'Which child patterns are visible to the ports?',size=20.5,weight='bold')
    fig.text(.041,.900,'At the direct estimate, we split seven zero-mean patterns into three axial and four mixed terms. All sensitivity calculations use the actual 3D fields.',size=10.7,color=MUTED)
    for i in range(7):
        a=fig.add_axes([.041+i*.132,.686,.111,.163],projection='3d')
        coords=np.array(list(itertools.product([0,1],repeat=3)))
        x,y,z=2*coords.T-1
        q=[x,y,z,x*y,x*z,y*z,x*y*z][i]
        for v,sign in zip(coords,q):
            a.bar3d(*v,.915,.915,.915,shade=False,edgecolor='white',linewidth=.8,color=GOOD if sign==1 else '#eb9868')
        a.set_xlim(0,2);a.set_ylim(0,2);a.set_zlim(0,2)
        a.set_proj_type('ortho');a.view_init(24,-56);a.set_box_aspect([1,1,1],zoom=1.17)
        a.set_axis_off()
        label=['x','y','z','xy','xz','yz','xyz'][i]
        fig.text(.097+i*.132,.671,label,ha='center',weight='bold',size=12.7)
    fig.text(.232,.858,'3 AXIAL MODES',ha='center',weight='bold',size=10,color=GOOD)
    fig.text(.69,.858,'4 MIXED MODES',ha='center',weight='bold',size=10,color=BAD)
    line(fig,.045,.655,.965)
    x=np.arange(12)
    ax=fig.add_axes([.069,.390,.886,.193])
    for j,(key,title,c,marker) in enumerate([('fit','3 GHz fit',GOOD,'o'),('h1','New station','#4275ac','D'),('h2','3.36 GHz','#935080','s')]):
        vals=np.array([float(read[o,key]['main']) for o in OBJECTS])
        ax.scatter(x+.16*(j-1),100*vals,c=c,marker=marker,s=50,edgecolors='white',lw=.55,zorder=3,label=title)
    ax.scatter(x,[100.*float(ref[o]['truth_share']) for o in OBJECTS],c=BAD,s=42,marker='x',lw=1.8,zorder=3,label='True detail energy')
    ax.axhline(50.,color=INK,ls=':',lw=.8)
    ax.set_ylim(0,104);ax.set_yticks([0,25,50,75,100])
    panel(ax,'Energy fraction in the three axial modes   /   %')
    ax.legend(frameon=False,ncol=4,loc='upper right',bbox_to_anchor=(1.,1.25),fontsize=9.3)
    ax=fig.add_axes([.069,.105,.886,.189])
    for j,(key,label,c) in enumerate([('c0_rel','C0',INK),('best_three','Best axial with box',GOOD),('best_full','Best full with box','#7a5a99')]):
        vals=[float(ref[o][key]) for o in OBJECTS]
        ax.bar(x+.24*(j-1),vals,width=.23,color=c,label=label)
    panel(ax,'12³ relative error at fixed estimated means   /   offline lower bounds')
    ax.legend(frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(1.,1.26),fontsize=9.2)
    fig.text(.041,.026,'R   earlier cases       /       T   new confirmation       /       Top patterns use teal for +1 and orange for −1. Sensitivities use movable blocks. Reference detail includes all blocks.',size=9.8,color=MUTED)
    save(fig,'visibility')
def compare():
    rows={(v['object_id'],v['contrast']):v for v in csv_rows('deltas.csv')}
    fig=plt.figure(figsize=(16.1,10.))
    fig.text(.041,.935,'Three moments versus seven, and a neural field versus interpolation',size=19.6,weight='bold')
    fig.text(.041,.886,'B − N    Restrict the neural estimate to three moments.                     B − D    Replace trilinear guidance by the neural field in the same three-dimensional space.',size=10.2,color=MUTED)
    x=np.arange(12)
    for k,(key,title) in enumerate([('h1','H1   /   new station, RMS per σ'),('h2','H2   /   new frequency, RMS per σ'),
             ('fine_rel_l2','12³ relative material error'),('fine_iou','12³ intersection over union')]):
        ax=fig.add_axes([.067+.475*(k%2),.525-.405*(k//2),.410,.260])
        for j,(tag,c,marker) in enumerate([('B-N',GOOD,'o'),('B-D','#b66525','D')]):
            vals=np.array([float(rows[o,tag][key]) for o in OBJECTS])
            xp=x+(.11 if j else -.11)
            ax.vlines(xp,0.,vals,color=c,lw=1.8)
            ax.scatter(xp,vals,c=c,s=39,edgecolors='white',linewidth=.65,marker=marker,label=tag,zorder=4)
        ax.axhline(0.,lw=.8,c=INK)
        panel(ax,title)
        ax.margins(y=.16)
        ax.legend(frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(1.,1.21),fontsize=9.3)
    fig.text(.041,.032,'R   earlier cases       /       T   new confirmation       /       Negative changes reduce errors. Positive changes raise intersection over union.',size=10,color=MUTED)
    save(fig,'comparisons')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if 'diagnostics' in sys.argv:visibility()
        elif 'charts' in sys.argv:paired();compare()
        else:
            paired();compare()
            for group_name in ('replay','new'):
                for n in (6,12):sections(group_name,n)
