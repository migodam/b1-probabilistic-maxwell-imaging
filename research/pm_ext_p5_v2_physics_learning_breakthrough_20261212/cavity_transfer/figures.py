"""All figures read the same sealed endpoints. No smoothing or postselection."""
from grade import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
INK='#122f42';MUTED='#47637a';EDGE='#d6e1e6';GOOD='#006b68';BAD='#b64c23'
PALETTE=dict(C0='#425f7f',D='#4778a5',B=GOOD,N='#985c2e',I='#95528a')
TITLES=dict(C0='Direct means',N='Point fit',D='Trilinear',I='Block metric',B='Coherent fit')
ORDER=('C0','N','D','I','B')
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
    fig.text(.032,.935,'Does a coherent loss improve material recovery and predict new waves?',weight='bold',size=20)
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
        ax.set_title(title,loc='left',weight='bold',size=11.9,pad=36)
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



def panel(ax,title):
    ax.axvline(5.5,lw=.9,color=MUTED,ls='--')
    ax.set_xticks(range(12),LABELS,size=8.8);ax.set_xlim(-.58,11.58)
    ax.grid(axis='y',lw=.6,color=EDGE);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
    ax.set_title(title,loc='left',weight='bold',size=11.4,pad=12.)

def compare():
    rows={(v['object_id'],v['contrast']):v for v in csv_rows('deltas.csv')}
    fig=plt.figure(figsize=(16.1,10.))
    fig.text(.041,.935,'What changes when responses from different cells add coherently?',size=19.6,weight='bold')
    fig.text(.041,.886,'B − I     Keep the same diagonal blocks and restore their interference.                         B − N     Add the full-wave tangent metric to the original pointwise fit.',size=10.2,color=MUTED)
    x=np.arange(12)
    for k,(key,title) in enumerate([('h1','H1   /   new station, RMS per σ'),('h2','H2   /   new frequency, RMS per σ'),
             ('fine_rel_l2','12³ relative material error'),('fine_iou','12³ intersection over union')]):
        ax=fig.add_axes([.067+.475*(k%2),.525-.405*(k//2),.410,.260])
        for j,(tag,c,marker) in enumerate([('B-I',GOOD,'o'),('B-N','#b66525','D')]):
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
def transfer():
    # Compare full and block-metric priors at every stage in the same units.
    paths={(v['object_id'],v['arm'],v['band']):v for v in csv_rows('propagation.csv')}
    geometry={(v['object_id'],v['band']):v for v in csv_rows('metric_geometry.csv')}
    metric={(v['object_id'],v['arm']):v for v in csv_rows('mechanism.csv')}
    fig=plt.figure(figsize=(16.4,10.6))
    fig.text(.037,.945,'From a coordinate loss to a physical wave change',size=20.8,weight='bold')
    fig.text(.037,.902,'The upper row compares two quadratic forms at the same direct estimate. Lower panels follow the full 3 GHz response from fitting to a held-out wave.',size=10.7,color=MUTED)
    x=np.arange(12)
    for j,(g,title) in enumerate([('h1','New stations  /  3.00 GHz'),('h2','New codes  /  3.36 GHz')]):
        ax=fig.add_axes([.061+j*.483,.604,.415,.198])
        for n,(key,arm) in enumerate([('overlap','B'),('local_overlap','I')]):
            vals=[float(geometry[o,g][key]) for o in OBJECTS]
            ax.bar(x+.32*(n-.5),vals,width=.31,color=PALETTE[arm],label=arm)
        panel(ax,title+'    ·    Gram cosine')
        ax.set_ylim(0.,1.05)
        ax.legend(frameon=False,ncol=2,bbox_to_anchor=(1.02,1.23),loc='upper right')
    keys=['network_coherent','guide_coherent','final_coherent','fit','h1','h2']
    lbl=['Fitted field','Box + mean','Final field','3 GHz move','H1 move','H2 move']
    vals=[]
    for j,k in enumerate(keys):
        def value(o,arm):
            if j<3:return np.sqrt(float(metric[o,arm][k]))
            return float(paths[o,arm,k]['true_move'])
        vals.append([np.log2(max(1.e-20,value(o,'B'))/max(1.e-20,value(o,'I'))) for o in OBJECTS])
    values=np.asarray(vals)
    ax=fig.add_axes([.145,.147,.812,.305])
    limit=max(1.e-7,abs(values).max())
    ax.imshow(values,cmap=BIV.reversed(),vmin=-limit,vmax=limit,interpolation='none',aspect='auto')
    for i in range(6):
        for j in range(ND):
            ax.text(j,i,f'{2.**values[i,j]:.3f}×',color='white' if abs(values[i,j])/limit>.6 else INK,ha='center',va='center',fontsize=9.3)
    ax.set_xticks(range(ND),LABELS);ax.set_yticks(range(6),lbl)
    ax.set_xticks(np.arange(-.5,12.,1.),minor=True);ax.set_yticks(np.arange(-.5,6.,1.),minor=True)
    ax.grid(which='minor',color='white',lw=1.2);ax.tick_params(axis='both',which='both',length=0,pad=8)
    ax.axvline(5.5,color=INK,lw=.75);ax.axhline(2.5,color=INK,lw=.75)
    ax.set_title('Response magnitude   /   B divided by I',loc='left',size=12,weight='bold',pad=14)
    fig.text(.037,.061,'Top three rows use the 3 GHz derivative after block centering. Bottom rows show exact wave displacement from C0. Teal is smaller, orange is larger.',size=10.,color=MUTED)
    fig.text(.037,.029,'Color follows log₂ of the displayed ratio. R denotes the six earlier materials and T denotes the six newly drawn materials.',size=9.8,color=MUTED)
    save(fig,'transfer')
def residuals():
    receipt,p,_=sealed()
    truth=protected()
    data={}
    for g in ('h1','h2'):
        v=p[g]-truth[g+'_raw'][:,None]
        data[g]=abs(upper(v) if g=='h2' else v).reshape(ND,len(ORDER),-1)/.0002
    maximum=max(v.max() for v in data.values())
    normalization=mpl.colors.FuncNorm((np.log1p,np.expm1),vmin=0.,vmax=maximum)
    palette=LinearSegmentedColormap.from_list('absolute',['#eff5f4','#95d7c6','#2c8e91','#175374','#141b42'])
    fig=plt.figure(figsize=(16.75,11.2))
    fig.text(.033,.948,'Where does the complex wave prediction fail?',weight='bold',size=20.6)
    fig.text(.033,.908,'Each cell shows |prediction − observation| in units of the complex RMS noise. All panels share a log(1 + error) color scale.',color=MUTED,size=10.4)
    ticks=[0,1,2,5,10,20,50]
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=normalization,cmap=palette),
                     cax=fig.add_axes([.72,.93,.25,.014]),orientation='horizontal',
                     ticks=[k for k in ticks if k<maximum])
    cb.outline.set_visible(False);cb.ax.tick_params(length=0,labelsize=9.)
    fig.text(.845,.956,'Absolute complex error  /  σ',ha='center',size=10.1)
    fw=.0125
    for ix,tag in enumerate(('Earlier materials','New confirmations')):
        x=.075+.48*ix
        fig.text(x-.042,.846,tag,size=13.5,weight='bold')
        for key,title,left,width in [('h1','H1  /  two stations',x,.085),('h2','H2  /  eight codes × ten port pairs',x+.105,.294)]:
            fig.text(left+width/2,.811,title,size=9.7,color=INK,ha='center')
            for row in range(6):
                y=.676-.118*row
                ax=fig.add_axes([left,y,width,.090])
                i=6*ix+row
                v=data[key][i]
                ax.imshow(v,aspect='auto',interpolation='none',cmap=palette,norm=normalization)
                if key=='h1':
                    fig.text(x-.046,y+.046,LABELS[i],size=11.5,weight='bold',va='center')
                    ax.set_yticks(range(5),ORDER,size=8.5)
                    ax.axvline(3.5,color='white',lw=1.2)
                else:
                    ax.set_yticks([])
                    for k in range(1,8):ax.axvline(k*10-.5,color='white',lw=1.)
                for k in range(1,5):ax.axhline(k-.5,color='white',lw=.6)
                ax.set_xticks([]);ax.tick_params(length=0,pad=4)
                for spine in ax.spines.values():spine.set_visible(False)
                if row==5:
                    for j in range(2 if key=='h1' else 8):
                        n=2 if key=='h1' else 8
                        fig.text(left+width*(j+.5)/n,y-.017,str(j+1),ha='center',size=8.8,color=MUTED)
    fig.text(.033,.026,'H1    Four drives per receiver, at 3 GHz.          H2    Upper triangle in row order for each new load, at 3.36 GHz.          C0    direct means      N    point fit      D    trilinear      I    block metric      B    coherent fit',size=9.2,color=MUTED)
    save(fig,'residuals')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if 'diagnostics' in sys.argv:transfer()
        elif 'charts' in sys.argv:paired();compare()
        elif 'residuals' in sys.argv:residuals()
        else:
            paired();compare();residuals()
            for group_name in ('replay','new'):
                for n in (6,12):sections(group_name,n)
