"""All figures read the same sealed endpoints. No smoothing or postselection."""
from grade import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
INK='#122f42';MUTED='#47637a';EDGE='#d6e1e6';GOOD='#006b68';BAD='#b64c23'
PALETTE=dict(C0='#425f7f',L='#5977a1',B=GOOD,N='#985c2e')
TITLES=dict(C0='Direct means',N='χ neural field',L='p trilinear',B='p neural field')
ORDER=('C0','N','L','B')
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
    fig.text(.032,.935,'Does the local-field coordinate improve both material and wave predictions?',weight='bold',size=20)
    fig.text(.033,.890,'R01–06    Earlier materials, replayed        /        T01–06    New materials        /        Numbers are changes from C0. Teal indicates improvement, rust a loss.',size=10.5,color=MUTED)
    axes=[]
    for k,(key,title,dirn) in enumerate([('h1','H1   /   new station, RMS per σ',-1),('h2','H2   /   3.36 GHz + new codes, RMS per σ',-1),
                     ('fine_rel_l2','12³ relative material error',-1),('fine_iou','12³ intersection over union',1)]):
        row,col=divmod(k,2)
        x=.108+col*.454
        y=.526-row*.401
        ax=fig.add_axes([x,y,.41,.26])
        axes.append(ax)
        values=np.array([[float(delta[o,a+'-C0'][key]) for o in OBJECTS] for a in ORDER[1:]])
        scale=float(np.abs(values).max())
        colored=dirn*np.sign(values)*np.sqrt(abs(values)/scale)
        ax.imshow(colored,aspect='auto',cmap=BIV,vmin=-1.,vmax=1.,interpolation='none')
        for i in range(3):
            for j in range(ND):
                ink='white' if abs(colored[i,j])>.67 else INK
                ax.text(j,i,f'{values[i,j]:+.3f}',ha='center',va='center',size=8.4,color=ink,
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

def sections(panel):
    _,pred,_=sealed()
    target=protected()
    ix=slice(0,6) if panel=='replay' else slice(6,12)
    truth=target['truth_fine'][ix]
    vols=pred['u'][ix]
    methods=ORDER
    n=12
    w=3.38*(len(methods)+1)+2.6
    fig=plt.figure(figsize=(w,10.25))
    def point(x,y,text,**kw):fig.text(x/w,y,text,**kw)
    point(.29,.945,f'{n}³ material   /   '+('six earlier materials, replayed' if panel=='replay' else 'first confirmation on six new random fields'),size=18.8,weight='bold')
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
    save(fig,'sections_'+panel)

def coarse():
    _,p,_=sealed()
    t=protected()
    fig=plt.figure(figsize=(17.,10.3))
    norm=Normalize(0.,4.)
    fig.text(.023,.943,'6³ material   /   the block averages are identical across all four methods',size=18.3,weight='bold')
    fig.text(.024,.900,'All volumes use χ ≥ 0.35. Planes at index 3 of 6, zero-based. Left group uses the original 6³ reference. Right group uses exact block averages.',size=10.3,color=MUTED)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=MATERIAL),cax=fig.add_axes([.832,.953,.136,.012]),ticks=[0,1,2,3,4],orientation='horizontal')
    bar.ax.tick_params(length=2,pad=2,labelsize=8.1)
    bar.outline.set_visible(False)
    fig.text(.9,.976,'Real contrast χ',ha='center',size=9.2)
    for column in range(2):
        left=.03+column*.488
        fig.text(left,.845,['R   /   Earlier materials','T   /   First confirmation'][column],weight='bold',size=12.7)
        for j,source in enumerate(('Reference','Shared estimate')):
            x=left+.044+.202*j
            fig.text(x+.093,.809,source,ha='center',weight='bold',size=11.5)
            for k,view in enumerate(('YZ','XZ','XY','Volume')):
                fig.text(x+.020+.043*k+.009*(k==3),.785,view,size=8.1,ha='center',color=MUTED)
        for row in range(6):
            i=column*6+row
            y=.716-.118*row
            fig.text(left,y,LABELS[i],va='center',size=10.4,weight='bold',color=INK)
            for j,v in enumerate((t['truth'][i],p['x'][i,0])):
                x=left+.044+.202*j
                for k in range(3):
                    ax=fig.add_axes([x+.043*k,y-.034,.040,.068])
                    ax.imshow(np.take(v,3,axis=k).T,origin='lower',interpolation='none',norm=norm,cmap=MATERIAL)
                    ax.set_axis_off()
                ax=fig.add_axes([x+.125,y-.051,.064,.102],projection='3d')
                ax.voxels(v>=.35,facecolors=MATERIAL(norm(v)),edgecolors='#659696',linewidth=.20,shade=False)
                ax.set(xlim=(0,6),ylim=(0,6),zlim=(0,6))
                ax.set_proj_type('ortho');ax.view_init(24,-56)
                ax.set_box_aspect([1,1,1],zoom=1.32)
                ax.set_axis_off()
            line(fig,left,y-.059,left+.438)
    fig.text(.025,.024,'Each estimate is held fixed during 12³ refinement. The four method columns coincide by construction.',size=10.2,color=MUTED)
    save(fig,'coarse')

def effects():
    ds={(r['object_id'],r['contrast']):r for r in csv_rows('deltas.csv')}
    fig,ax=plt.subplots(2,2,figsize=(16.4,8.65))
    fig.subplots_adjust(left=.062,bottom=.105,top=.773,right=.977,wspace=.205,hspace=.49)
    fig.text(.035,.929,'What changes when the same network learns polarizability?',weight='bold',size=19.5)
    fig.text(.036,.881,'Differences from two matched controls. Lower errors favor B. Higher intersection over union favors B. One observation per material.',size=10.9,color=MUTED)
    fig.text(.036,.833,'●    B − N     Change the coordinate in the neural field',size=11,weight='bold',color=PALETTE['N'])
    fig.text(.498,.833,'◆    B − L     Replace interpolation with a neural field',size=11,weight='bold',color=PALETTE['L'])
    idx=np.arange(ND)
    for a,k,title in zip(ax.ravel(),('h1','h2','fine_rel_l2','fine_iou'),
            ('H1     New station, RMS per σ','H2     New frequency, RMS per σ','12³ relative material error','12³ intersection over union')):
        a.axhline(0.,color=INK,lw=.85)
        a.axvline(5.5,color=MUTED,lw=.65,ls='--')
        for j,t in enumerate(('N','L')):
            xx=idx+(-.115 if j==0 else .115)
            y=np.array([float(ds[obj,'B-'+t][k]) for obj in OBJECTS])
            a.vlines(xx,0.,y,color=PALETTE[t],lw=1.7)
            a.scatter(xx,y,color=PALETTE[t],s=38,marker='D' if j else 'o',edgecolors='white',linewidths=.6,zorder=3)
        a.set_xticks(idx,LABELS,fontsize=8.7)
        a.set_xlim(-.56,11.56)
        a.set_title(title,loc='left',weight='bold',size=11.4,pad=10.)
        a.tick_params(axis='both',length=0,pad=6)
        a.grid(axis='y',lw=.62,color=EDGE)
        a.set_axisbelow(True);a.margins(y=.16)
    fig.text(.036,.032,'R    Earlier materials, replayed       /       T    Six new random fields       /       Each panel uses its own scale. Changes on the 6³ grid are identically zero.',size=9.7,color=MUTED)
    save(fig,'effects')

def mechanism():
    entries=csv_rows('mechanism.csv')
    coords=csv_rows('coordinate.csv')
    byarm={(r['object_id'],r['arm']):r for r in entries}
    fig=plt.figure(figsize=(16.5,9.2))
    fig.text(.036,.93,'The prior and the accepted material can move in different directions',weight='bold',size=19.)
    fig.text(.037,.882,'All observations share the same forward model. Below, a positive value means less squared error in the eight children of each fixed 6³ cell.',size=10.6,color=MUTED)
    xx=np.linspace(0.,4.,201)
    a=fig.add_axes([.060,.555,.227,.226]);b=fig.add_axes([.365,.555,.220,.226]);c=fig.add_axes([.663,.555,.303,.226])
    a.plot(xx,xx,color='#9bafb4',ls='--',lw=1.3)
    a.plot(xx,xx/(1+xx/3.),color=GOOD,lw=2.5)
    a.set_xticks(range(5));a.set_yticks(range(5))
    a.set_xlabel('Contrast χ');a.set_ylabel('Prior coordinate')
    a.set_title('1    Compressed coordinate',loc='left',size=11.5,weight='bold',pad=14)
    a.text(2.5,2.99,'χ',color=MUTED)
    a.text(2.85,.94,'p(χ)',color=GOOD,weight='bold')
    b.plot(xx,(1.+xx/3.)**4,color=PALETTE['N'],lw=2.5)
    pos=np.array([float(q['actual_mean_max']) for q in coords])
    b.scatter(pos,(1.+pos/3.)**4,color=GOOD,s=32,edgecolors='white',linewidths=.45,zorder=4)
    b.set_xticks(range(5))
    b.set_xlabel('Contrast χ');b.set_ylabel('Curvature ratio')
    b.set_title('2    Chain rule before normalization',loc='left',size=11.5,weight='bold',pad=14)
    b.text(.07,.87,'Dots mark estimated maxima',size=9,color=MUTED,transform=b.transAxes)
    idx=np.arange(ND)
    vals=[float(q['harmonic_gap_rms']) for q in coords]
    c.bar(idx,vals,color=[PALETTE['L'] if i<6 else GOOD for i in idx],width=.69)
    c.set_title('3    Effect of p on raw linear interpolation',loc='left',size=11.5,weight='bold',pad=14)
    c.set_xticks(idx,LABELS,fontsize=7.8);c.set_ylabel('RMS change in χ')
    for ax in (a,b,c):
        ax.grid(axis='y',color=EDGE,lw=.7);ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    for j,key in enumerate(('guide_gain','output_gain')):
        ax=fig.add_axes([.06+.485*j,.119,.421,.257])
        for k,t in enumerate(('N','L','B')):
            y=100*np.array([float(byarm[o,t][key]) for o in OBJECTS])
            ax.bar(idx+(k-1)*.243,y,width=.231,color=PALETTE[t])
        ax.axhline(0.,lw=.9,color=INK)
        ax.axvline(5.5,lw=.7,ls='--',color=MUTED)
        ax.set_xticks(idx,LABELS,fontsize=8.4);ax.set_xlim(-.57,11.57)
        ax.set_ylabel('Detail error removed (%)')
        ax.set_title(('4    Projected guide alone','5    After full-wave acceptance')[j],loc='left',size=11.7,weight='bold',pad=11)
        ax.grid(axis='y',color=EDGE,lw=.7);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
        ax.margins(y=.13)
    for xx0,key in zip((.061,.225,.385),('N','L','B')):
        fig.text(xx0,.045,'■   '+key+'    '+TITLES[key],color=PALETTE[key],weight='bold',size=10.2)
    fig.text(.555,.045,'Squared error is relative to the block-constant C0 estimate.',size=10.,color=MUTED)
    save(fig,'mechanism')
if __name__=='__main__':
    assert spec()['arms']==list(ORDER)
    assert read_json(BASE/'verification.json')['count']==ND*len(ORDER)
    paired();effects();coarse()
    sections('replay');sections('new')
    if (BASE/'mechanism.json').is_file():mechanism()
