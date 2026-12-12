"""Rebuild the charts and orthogonal sections from scored arrays, with no learned display transform."""
from common import *
from contract import TARGETS
from infer import resultpath
from evaluate import validate
import csv,json,argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.cm import ScalarMappable
OUT=HERE/'figures'
OUT.mkdir(exist_ok=True)
INK='#152B42'; MUTED='#506479'; LINE='#D8E1E7'; PARCH='#F3F6F8'
COL={'A':'#006F77','B':'#C95C21','C':'#51647B','PM':'#813D84','A_cal':'#006F77','A_raw':'#B83436',
     'A_drift':'#83428C','A_noise':'#DA832A','DBIM':'#51647B'}
LABELS=['Four cubes','Eccentric core / shell','Hollow cube','Two cubes','Crossed bars','Graded shell']
cm=mc.LinearSegmentedColormap.from_list('mineral',['#101F36','#194763','#157777','#58BAA0','#E2E399','#FFAE57','#F77F45','#FFF4E0'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold','text.color':INK,
    'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.edgecolor':LINE,
    'pdf.fonttype':42,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def read(f):
    with f.open() as stream: return list(csv.DictReader(stream))
def save(fig,stem,dpi=330):
    fig.savefig(OUT/(stem+'.pdf'),dpi=300,bbox_inches='tight',pad_inches=.16)
    fig.savefig(OUT/(stem+'.png'),dpi=dpi,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
def heading(fig,tag,title,desc):
    fig.text(.04,.981,tag,color='#00766A',fontsize=9.5,weight='bold',va='top')
    fig.text(.04,.936,title,fontsize=18,weight='bold',va='top')
    fig.text(.04,.876,desc,fontsize=10,color=MUTED,va='top')
def plots(ax,title,log=False):
    ax.grid(axis='y',color=LINE,lw=.7)
    if log: ax.set_yscale('log')
    ax.set_title(title,loc='left',fontsize=11,pad=9)
    ax.tick_params(axis='y',labelsize=9)
def figures_rf():
    rows=read(EVIDENCE/'rf_cases.csv')
    front=read(EVIDENCE/'frontend_trajectory.csv')
    fig,axes=plt.subplots(2,2,figsize=(11,7.2))
    fig.subplots_adjust(left=.085,right=.975,bottom=.095,top=.77,wspace=.26,hspace=.5)
    heading(fig,'01   /   REFERENCE PLANE','What survives the calibration plane?',
        '4 active ports   /   24 switch codes   /   4 frequencies   /   6 objects at two paired noise levels')
    a,b,c,d=axes.flat
    plots(a,'a    Recovery error on all measured waves',True)
    for k,z in enumerate(['raw_rel','cal_rel']):
        for snr,sym,color in [(70,'o',COL['A']),(80,'^',COL['B'])]:
            v=[float(r[z]) for r in rows if int(r['snr'])==snr]
            a.scatter(np.linspace(-.15,.15,len(v))+k+(.015 if snr==80 else -.015),v,marker=sym,c=color,
                      label=f'{snr} dB' if not k else None,s=28,alpha=.8)
    a.set_xticks([0,1],['No correction','Differential 5+1']); a.set_xlim(-.45,1.45)
    a.set_ylim(1e-16,1e2); a.set_yticks([1e-15,1e-10,1e-5,1]);a.set_ylabel('Relative error vs ideal S')
    a.legend(frameon=False,fontsize=9,loc='center right')
    plots(b,'b    Added error relative to material signal')
    for i,(snr,co) in enumerate([(70,COL['A']),(80,COL['B'])]):
        v=[100*np.median([float(r[z+'_delta_rel']) for r in rows if int(r['snr'])==snr]) for z in ('standard_noise','target_noise','both_noise','drift')]
        b.bar(np.arange(4)+(i-.5)*.34,v,.32,color=co,label=f'{snr} dB')
    b.set_xticks(range(4),['Standards','Target','Both','0.10 mm\ndrift setting'],fontsize=9)
    b.set_ylabel('Median error (%)'); b.legend(ncol=2,frameon=False,fontsize=8,loc='upper left'); b.margins(y=.25)
    plots(c,'c    Amplification through six layers',True)
    for arm,title in [('A_cal','Corrected'),('A_noise','Extra noise'),('A_drift','Drift'),('A_raw','Raw')]:
        mat=np.array([[float(r['step_'+str(i)]) for i in range(1,7)] for r in front if r['arm']==arm])
        z=np.arange(1,7)
        c.plot(z,np.maximum(np.median(mat,axis=0),1e-16),'.-',color=COL[arm],label=title,lw=2)
        c.fill_between(z,np.maximum(mat.min(0),1e-16),mat.max(0),color=COL[arm],alpha=.09)
    c.set_xlabel('Layer'); c.set_ylabel('Relative material change vs A')
    c.legend(frameon=False,fontsize=8,ncol=2,loc='best')
    plots(d,'d    Blind wave change vs ideal A',True)
    for i,(g,co) in enumerate([('h1','#277BB4'),('h2','#BA5B23')]):
        for j,arm in enumerate(['A_cal','A_noise','A_drift','A_raw']):
            v=np.array([float(r[g+'_rel_to_ideal']) for r in front if r['arm']==arm])
            xx=j+(i-.5)*.32
            d.scatter(xx+np.linspace(-.07,.07,len(v)),np.maximum(v,1e-16),s=13,color=co,alpha=.45)
            d.plot([xx-.105,xx+.105],[max(np.median(v),1e-16)]*2,lw=2,color=co,label=g.upper() if not j else None)
    d.set_ylabel('Relative change in prediction')
    d.set_xticks(range(4),['Corrected','Extra noise','Drift','Raw'],fontsize=9);d.legend(frameon=False,fontsize=8,loc='upper left')
    save(fig,'calibration')

def figures_panel():
    scores=read(EVIDENCE/'scores.csv'); parent=read(EVIDENCE/'historical.csv')
    fig,axes=plt.subplots(2,3,figsize=(13.6,7.6))
    fig.subplots_adjust(left=.06,right=.987,top=.77,bottom=.1,hspace=.43,wspace=.22)
    heading(fig,'02   /   PAIRED INVERSION','Imaging accuracy and unseen complex waves',
            'Small markers show individual objects. Bars show medians. PM is the archived direct solver. Dotted lines mark the thermal reference.')
    configs=[('rel_l2','Material  /  relative L2'),('iou_30','3D IoU at 0.30'),('charged_s','Wall time incl. prediction (s)'),
             ('h1_sigma','H1   /   hidden receivers (σ)'),('h2_sigma','H2   /   4.6 GHz (σ)'),('fit_sigma','Four-band fitted waves (σ)')]
    groups=[('C','six','C'),('A','six','A'),('B','six','B'),('A','polish','A+'),('B','polish','B+'),('pm_one_stage','fast','PM\nfast'),('pm_one_stage','full','PM\nlong')]
    for ax,(key,title) in zip(axes.flat,configs):
        plots(ax,title,key.endswith('sigma') or key=='charged_s')
        for j,(arm,budget,lab) in enumerate(groups):
            for idx,snr in enumerate((70,80)):
                vals=[float(r[key]) for r in scores+parent if (r['arm'],r['budget'],int(r['snr']))==(arm,budget,snr)]
                co=COL['A'] if idx==0 else COL['B']; xx=j+(idx-.5)*.32
                ax.scatter(np.linspace(-.09,.09,6)+xx,vals,marker='o' if not idx else '^',s=17,c=co,alpha=.5)
                ax.plot([xx-.125,xx+.125],[np.median(vals)]*2,lw=2.1,color=co)
        if key in ('h1_sigma','h2_sigma'):
            ax.axhline(float(scores[0][key[:2]+'_limit']),ls=':',color=INK,lw=1.4)
        if key=='iou_30': ax.set_ylim(0,1)
        ax.set_xticks(range(len(groups)),[v[2] for v in groups],fontsize=9)
        ax.axvspan(4.5,6.5,color=PARCH,zorder=-10)
        ax.set_xlim(-.5,6.5)
    fig.text(.06,.017,'C   Physics only      A   Learned      B   Plug-and-play      +   Shared refinement      PM   Earlier session on the same host',color=MUTED,fontsize=9)
    fig.legend([Line2D([],[],c=COL['A'],marker='o',lw=0),Line2D([],[],c=COL['B'],marker='^',lw=0)],['70 dB','80 dB'],frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(.986,.955))
    save(fig,'paired')

def volume(ax,arr,threshold,vmax):
    # Visible faces of actual grid voxels viewed along (1.2,-1.5,1), back to front.
    camera=np.array([1.2,-1.5,1.]); camera/=np.linalg.norm(camera)
    ex=np.cross([0.,0.,1.],camera);ex/=np.linalg.norm(ex)
    ey=np.cross(camera,ex)
    axes=np.stack([ex,ey],axis=1)
    mask=arr>=threshold
    verts=[]; colors=[]; depth=[]
    for axis in range(3):
        sign=int(np.sign(camera[axis]))
        neighbor=np.roll(mask,-sign,axis=axis)
        np.moveaxis(neighbor,axis,0)[-1 if sign>0 else 0]=False
        idx=np.argwhere(mask & ~neighbor)
        if not len(idx):continue
        unit=np.eye(3); i,j=[k for k in range(3) if k!=axis]
        coords=(idx+.5-len(arr)/2)+.5*sign*unit[axis]
        corners=np.array([-.5*unit[i]-.5*unit[j], .5*unit[i]-.5*unit[j], .5*unit[i]+.5*unit[j], -.5*unit[i]+.5*unit[j]])
        verts.append((coords[:,None,:]+corners)@axes)
        depth.append(coords@camera)
        colors.append(cm(np.clip(arr[tuple(idx.T)]/vmax,0,1))[:,:3]*[.80,.65,1.][axis])
    if verts:
        perm=np.argsort(np.concatenate(depth))
        col=np.concatenate(colors)[perm]
        ax.add_collection(PolyCollection(np.concatenate(verts)[perm],facecolors=col,edgecolors=col,linewidths=.18,rasterized=True))
    bound=len(arr)*.805
    ax.set(xlim=(-bound,bound),ylim=(-bound,bound),aspect='equal')
    ax.set_facecolor('#EFF4F7')
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

def section_page(title,columns,coords,th,vmax,stem,sub):
    ncols=len(columns)
    fig,axs=plt.subplots(4,ncols,figsize=(1.68*ncols+.9,7.95),squeeze=False)
    fig.subplots_adjust(left=.086,right=.985,top=.834,bottom=.094,wspace=.055,hspace=.055)
    fig.text(.055,.975,title,fontsize=15.5,weight='bold',va='top')
    fig.text(.055,.929,sub,fontsize=9,color=MUTED,va='top')
    for j,(lab,arr) in enumerate(columns):
        axs[0,j].set_title(lab,fontsize=10,pad=7)
        for r,axis in enumerate((2,1,0)):
            a=axs[r,j]
            i=int(coords[axis]*len(arr)//24)
            a.imshow(np.take(arr,i,axis=axis).T,origin='lower',interpolation='nearest',vmin=0,vmax=vmax,cmap=cm)
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():sp.set_visible(False)
        volume(axs[3,j],arr,th,vmax)
    for r,lab in enumerate(['XY','XZ','YZ','3D']):
        axs[r,0].set_ylabel(lab,rotation=0,labelpad=14,va='center',color=MUTED,fontsize=9,weight='bold')
    cb=fig.colorbar(ScalarMappable(mc.Normalize(0,vmax),cm),cax=fig.add_axes([.105,.055,.5,.012]),orientation='horizontal')
    cb.ax.tick_params(labelsize=8)
    fig.text(.635,.047,f'χ   /   surface ≥ {th:.2f}',fontsize=9,color=MUTED)
    save(fig,stem,300)

def figures_sections():
    for j,name in enumerate(TARGETS):
        with np.load(SRC/'vault'/f'{name}.npz') as v:
            fine=v['x_fine']
        idx=[(6,17,7),(14,11,13),(12,12,12),(7,10,13),(12,11,15),(13,12,12)][j]
        for snr in SNRS:
            def loadx(arm,bud='six'):
                with np.load(resultpath(name,snr,arm)) as z: return z[bud+'_x']
            with np.load(SRC/'predictions'/f'{name}_{snr}_pm_one_stage.npz') as old: pm=old['x'][1]
            cols=[('24³ reference',fine),('C   Physics',loadx('C')),('A   Learned',loadx('A')),('B   PnP',loadx('B')),
                  ('A   Refined',loadx('A','polish')),('B   Refined',loadx('B','polish')),('PM   Long',pm)]
            section_page(f'{LABELS[j]}   /   {snr} dB',cols,np.array(idx),.30,5.5,f'{name}_{snr}',
                         f'12³ reconstruction    /    Matched sections at 24³ cell {idx} (zero-based x, y, z)    /    Same contrast range')
def figures_real():
    with np.load(HERE/'fresnel/maps.npz') as maps:
        for name in ('TwoCubes','CubeSpheres'):
            coords=maps[name+'_idx']
            cols=[(label,maps[name+'_'+key]) for label,key in [('Nominal','gt'),('DBIM–LM','DBIM'),('B   PnP','B')]]
            section_page(name+'   /   Institut Fresnel',cols,coords,.5,3.,'fresnel_'+name,
                         '24³    /    160 mm box    /    Same scale, clipped at 3')
    rows=[r for r in read(HERE/'fresnel/waves.csv') if r['selection']=='primary' and r['group']=='out_tp']
    fig,axs=plt.subplots(1,2,figsize=(10,4.6))
    fig.subplots_adjust(left=.08,right=.985,bottom=.14,top=.73,wspace=.22)
    fig.text(.05,.96,'03   /   INSTITUT FRESNEL',color=COL['A'],fontsize=9.5,weight='bold',va='top')
    fig.text(.05,.88,'Cross-polarized prediction outside the fitted band',fontsize=16,weight='bold',va='top')
    for ax,target in zip(axs,['TwoCubes','CubeSpheres']):
        plots(ax,target)
        freq=['7500','7750','8000','pooled']
        for i,arm in enumerate(['DBIM','B']):
            group=[r for r in rows if r['target']==target and r['arm']==arm]
            v=[100*float(next(r['relative_l2'] for r in group if r['frequency_MHz']==s)) for s in freq]
            bars=ax.bar(np.arange(4)+(i-.5)*.34,v,.32,color=COL[arm],label=['DBIM–LM','B   PnP'][i])
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
        ax.axhline(100,color=INK,ls=':',lw=1.1)
        ax.set_xticks(range(4),['7.50','7.75','8.00','Pooled']); ax.set_xlabel('Frequency (GHz)')
        ax.set_ylim(0,max(120,ax.get_ylim()[1]*1.15))
    axs[0].set_ylabel('Relative complex error (%)')
    axs[1].legend(ncol=2,frameon=False,fontsize=8,loc='upper right')
    save(fig,'fresnel_waves')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--only',choices=['real','sim'])
    args=ap.parse_args()
    if args.only!='sim': figures_real()
    if args.only!='real':
        validate()
        figures_panel(); figures_rf(); figures_sections()
