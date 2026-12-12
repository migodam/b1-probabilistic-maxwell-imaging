"""All figures read the same sealed endpoints. No smoothing or postselection."""
from grade import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
INK='#122f42';MUTED='#47637a';EDGE='#d6e1e6';GOOD='#006b68';BAD='#b64c23'
PALETTE=dict(C0='#425f7f',P='#725290',Z='#767045',D='#3769a6',B=GOOD,N='#985c2e')
TITLES=dict(C0='Direct means',P='Filtered INR',N='Unweighted INR',Z='Zero guide',D='Linear guide',B='Whitened INR')
ORDER=('C0','P','N','Z','D','B')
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
    fig.text(.032,.935,'How well does a material correction predict waves at new ports and frequencies?',weight='bold',size=20)
    fig.text(.033,.890,'R01–06    Earlier materials, replayed        /        T01–06    First confirmation        /        Numbers are changes from C0. Teal indicates improvement, rust a loss.',size=10.5,color=MUTED)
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
        for i in range(5):
            for j in range(ND):
                ink='white' if abs(colored[i,j])>.67 else INK
                ax.text(j,i,f'{values[i,j]:+.3f}',ha='center',va='center',size=8.4,color=ink,
                        weight='bold' if i==4 else 'normal')
        ax.text(-.66,-1.22,'C0' if col else 'C0    Direct',ha='right',va='center',color=MUTED,size=9.4)
        for j,o in enumerate(OBJECTS):
            ax.text(j,-1.22,f"{float(scores[o,'C0'][key]):.3f}",ha='center',va='center',color=MUTED,size=8.5)
        ax.set_xticks(range(ND),LABELS)
        ax.set_yticks(range(5),[a+'    '+TITLES[a] if col==0 else a for a in ORDER[1:]])
        ax.set_title(title,loc='left',weight='bold',size=11.9,pad=36)
        for a,t in zip(ORDER[1:],ax.get_yticklabels()):
            t.set_color(PALETTE[a]);t.set_weight('bold')
        ax.tick_params(axis='both',length=0,pad=7)
        ax.set_xticks(np.arange(-.5,ND,1.),minor=True)
        ax.set_yticks(np.arange(-.5,5.,1.),minor=True)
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
    fig.text(.023,.943,'6³ material   /   the block averages are identical across all six methods',size=18.3,weight='bold')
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
    fig.text(.025,.024,'Each estimate is held fixed during 12³ refinement. The six method columns coincide by construction.',size=10.2,color=MUTED)
    save(fig,'coarse')

def hardware():
    phys=csv_rows('hardware.csv')
    fits=csv_rows('fit_split.csv')
    colors=(PALETTE['C0'],BAD,'#7763a4')
    fig,axes=plt.subplots(2,2,figsize=(15.7,8.9))
    fig.subplots_adjust(left=.07,right=.977,bottom=.11,top=.784,wspace=.20,hspace=.51)
    fig.text(.033,.935,'Does the switch model separate hardware variation from material error?',size=19.5,weight='bold')
    fig.text(.034,.886,'R   Earlier materials      /      T   First confirmation      /      Fit residuals use noise-normalized real and imaginary parts. Both error decompositions include signs.',size=10.7,color=MUTED)
    pos=np.arange(12)
    for ax in axes.ravel():
        ax.set_xticks(pos,LABELS,fontsize=8.5)
        ax.set_xlim(-.65,11.65)
        ax.axvline(5.5,color='#9cb0bf',lw=.8,ls='--')
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='y',color=EDGE,lw=.6)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax=axes[0,0]
    ax.set_title('A    Hardware effect on the fitted wave, RMS per σ',size=11.2,weight='bold',loc='left',pad=19)
    for key,col,sym,name in [('actual_rms',colors[0],'o','Original'),('white_rms',GOOD,'s','Whitened')]:
        ax.plot(pos,[float(r[key]) for r in phys],color=col,ls='none',marker=sym,ms=6,label=name)
    for k,r in enumerate(phys):ax.vlines(k,float(r['white_rms']),float(r['actual_rms']),color='#aac3c9',lw=1.3,zorder=0)
    ax.set_ylim(0.,1.28*max(float(r['actual_rms']) for r in phys))
    ax.legend(loc='upper left',ncol=2,frameon=False,labelcolor='linecolor',fontsize=9)
    ax=axes[0,1]
    ax.set_title('B    Error relative to the actual hardware perturbation (%)',size=11.2,weight='bold',loc='left',pad=19)
    for key,col,sym,name in [('nonlinearity',colors[2],'s','At true material'),('net_error',BAD,'D','At C0')]:
        ax.plot(pos,[float(r[key])*100 for r in phys],color=col,ls='none',marker=sym,ms=5,label=name)
    ax.set_ylim(0.,1.28*max(float(r['net_error'])*100 for r in phys))
    ax.legend(loc='upper left',ncol=2,frameon=False,labelcolor='linecolor',fontsize=9)
    for j,metric in enumerate(('raw','weighted')):
        ax=axes[1,j]
        part=[r for r in fits if r['contrast']=='B-N' and r['metric']==metric]
        assert [r['object_id'] for r in part]==OBJECTS
        ax.set_title(['C    B − N   /   raw fit MSE','D    B − N   /   whitened fit MSE'][j],size=11.2,weight='bold',loc='left',pad=15)
        hi=np.zeros(12);lo=hi.copy()
        for key,name,col in zip(('nominal','switch','noise'),('Material','Switch','Noise'),colors):
            v=np.array([float(r[key]) for r in part])
            ax.bar(pos,v,bottom=np.where(v<0.,lo,hi),color=col,width=.70,label=name)
            hi+=np.maximum(v,0.);lo+=np.minimum(v,0.)
        ax.scatter(pos,[float(r['total']) for r in part],color=INK,edgecolor='white',lw=.7,marker='D',s=32,zorder=5,label='Total')
        ax.axhline(0.,color=INK,lw=.8)
        pad=np.max(hi)-np.min(lo)
        ax.set_ylim(np.min(lo)-.10*pad,np.max(hi)+.28*pad)
        ax.legend(loc='upper left',ncol=4,frameon=False,labelcolor='linecolor',fontsize=8.8,handlelength=1.2,columnspacing=1.1)
    fig.text(.034,.029,'B and N have the same neural guidance. Only B uses correlated switch uncertainty. Negative bars favor B. Scales differ by panel.',size=9.8,color=MUTED)
    save(fig,'hardware')

if __name__=='__main__':
    assert spec()['arms']==list(ORDER)
    assert read_json(BASE/'verification.json')['count']==len(ORDER)*ND
    paired()
    hardware()
    for panel in ('replay','new'):sections(panel)
    coarse()
