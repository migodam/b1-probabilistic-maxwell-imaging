"""Draw only actual arrays, including all disconnected components. Read truth after the full seal."""
from seal_predictions import verify, E4, here5 as xdir, store5 as store
import sys
sys.path.insert(0,str(xdir))
from panels import *
sys.path.insert(0,str(xdir))
from gallery import GROUPS
from matplotlib.patches import FancyBboxPatch
import time
F=xdir/'figures';F.mkdir(exist_ok=True)
RED='#bd5036';BLUE='#395586';IND='#775285';SEA='#067965'
BANDS={'old':'Original six','new':'Previous six','offset':'Offset panel','shift':'Fresh six'}
NAMES={'old':['Four blocks','Eccentric core','Hollow cube','Two blocks','Crossed bars','Graded shell'],
 'new':['Curved core','Four-lobe shell','Helical tube','Split ring','Graded bend','Perforated sheet'],
 'shift':['Arc with core','Twisted void','Bifurcation','Air layer','Graded wave','Wedge crack'],
 'offset':['Eccentric lens','Septate pear','Three prongs','Corrugated plates','Smooth valley','Layered tunnels']}
def art(fig,key):
    fig.savefig(F/(key+'.png'),dpi=181,facecolor='white')
    fig.savefig(F/(key+'.pdf'),dpi=210,facecolor='white')
    plt.close(fig)
    print(key,flush=True)
def rows(f,**criteria):
    return [r for r in getcsv(E4/(f+'.csv')) if all(r[k]==v for k,v in criteria.items())]
def clean(ax):
    for s in ax.spines.values():s.set_visible(False)
    ax.tick_params(axis='both',length=0,labelsize=9.5,colors=GRAY,pad=6)
    ax.set_axisbelow(True)
def sections(g,i,db):
    name=GROUPS[g][i][0]
    with np.load({'old':SRC,'new':J/'confirmation','offset':J/'offset_panel','shift':J/'shift_panel'}[g]/'vault'/(name+'.npz')) as truth:
        t=truth['x_fine'];core='core' in name or name in ('offset00','shift00')
        if core:mask=t>3.9 if g=='old' else truth['core_mask'].astype(bool)
        elif g=='old':mask=np.zeros_like(t,dtype=bool)
        else:mask=truth['void_mask'].astype(bool)
        pt=np.rint(np.argwhere(mask).mean(0)).astype(int) if mask.any() else np.array([11,12,11])
        if g in ('offset','shift') and i in (3,5) and mask.any():
            q=np.argwhere(mask)
            pt=q[np.argmin(((q-pt)**2).sum(1))]
    cut=core or name in ('offset01','hollow_cube','conf05','offset03','shift01','shift03','shift05')
    views=[('Reference',t,None,INK)]
    for a,k,title,color in [('C','U','C   physics',BLUE),('A','base','A   before',GRAY),('A','G','G   geometry',GOLD),('A','U','A   physics prior',SEA)]:
        q=rows('scores',group=g,target=name,snr=str(db),arm=a,stage=k)[0]
        with np.load(store/'results'/g/f'{g}{i:02d}_{db}_{a}.npz') as arr:views.append((title,arr[k+'_material'],q,color))
    fig,axes=plt.subplots(4,5,figsize=(13.2,12.0))
    fig.subplots_adjust(left=.076,bottom=.148,right=.969,top=.799,hspace=.029,wspace=.041)
    sub='All volumes at χ = 0.30. '+('An identical octant is removed. ' if cut else '')+('The core is shown at χ = 2.95.' if core else 'All disconnected regions are included.')
    header(fig,'INVERSION   24³',NAMES[g][i],sub,BANDS[g]+'    /    '+str(db)+' dB')
    for j,(name1,a,r,color) in enumerate(views):
        axes[0,j].set_title(name1,fontsize=12,color=color,weight='bold',pad=10)
        for l,k in enumerate((2,1,0)):
            ax=axes[l,j]
            ax.imshow(np.take(a,pt[k],axis=k).T,cmap=CM,vmin=0,vmax=5.5,origin='lower',interpolation='nearest')
            ax.set(xticks=[],yticks=[])
            if j==0:ax.set_ylabel(('XY','XZ','YZ')[l]+'\n'+'zyx'[l]+f' = {pt[k]}',rotation=0,labelpad=8,ha='right',va='center',color=GRAY)
        mesh(axes[3,j],a,core,cut)
        if j==0:axes[3,j].set_ylabel('3D',rotation=0,labelpad=16,ha='right',color=GRAY)
        box=axes[3,j].get_position()
        def write(y,text,c=GRAY):
            fig.text(.5*(box.x0+box.x1),y,text,ha='center',color=c,fontsize=9.6)
        if r is None:
            write(.116,'24³ reference',INK)
            if core:write(.096,'Core mean   %.2f'%t[mask].mean())
            continue
        v=lambda k:float(r[k])
        write(.123,'L2   %.3f     IoU   %.3f'%(v('native_l2'),v('native_iou')),INK)
        write(.103,'H1   %.1fσ     H2   %.1fσ'%(v('h1_sigma'),v('h2_sigma')),SEA if int(r['waves']) else RED)
        if core:write(.083,'Core   %.2f     IoU   %.2f'%(v('core_mean'),v('core_iou')))
        elif name=='hollow_cube':write(.083,'Cavity ≥ .30    %.1f%%'%(100*v('void_fill')))
        elif r.get('void_fill'):write(.083,'Air filled   %.1f%%'%(100*v('void_fill')))
        else:write(.083,'Volume ratio   %.3f'%v('native_volume'))
    fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),cax=fig.add_axes([.081,.045,.412,.012]),orientation='horizontal')
    fig.text(.522,.046,'χ = εᵣ − 1       /       Both material scores use the displayed 24³ field.',fontsize=9.8,color=GRAY)
    art(fig,name+'_'+str(db))

def grid():
    fig,axes=plt.subplots(1,2,figsize=(13.8,13.35))
    fig.subplots_adjust(left=.168,right=.981,bottom=.102,top=.793,wspace=.09)
    header(fig,'ALL OBJECTS','Which structures also predict the withheld waves?',
      'A  /  final reconstruction.  Green passes a single limit.  Orange misses it.  Both noise levels share the same objects.', '24 objects   /   2 noise levels')
    records=rows('scores',arm='A',stage='U')
    for j,db in enumerate(('70','80')):
        ax=axes[j];clean(ax)
        labels=['12³ L2','12³ IoU','24³ L2','24³ IoU','H1 / σ','H2 / σ','Time / s']
        fields='rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma charged_s'.split()
        ax.set(xlim=(-.55,6.55),ylim=(25.15,-.65),yticks=[])
        ax.set_xticks(range(7),labels,color=INK)
        ax.xaxis.tick_top()
        ax.text(0,1.057,db+' dB',color=SEA,fontsize=13,weight='bold',transform=ax.transAxes)
        for m,g in enumerate(BANDS):
            for i,(n,_) in enumerate(GROUPS[g]):
                y=i+6.38*m
                r=next(r for r in records if (r['target'],r['snr'])==(n,db))
                if j==0:ax.text(-.68,y,NAMES[g][i],ha='right',va='center',fontsize=10.3,color=INK)
                for ix,(k,h) in enumerate(zip(fields,[.30,.70,.30,.70,9.,12.,80.])):
                    v=float(r[k]);good=v>=h if ix in (1,3) else v<=h
                    dx=.481-(.034 if ix in (1,3,5) else 0.)
                    ax.add_patch(FancyBboxPatch((ix-dx,y-.46),2*dx,.92,boxstyle='round,pad=0.006,rounding_size=.075',
                       edgecolor='none',facecolor='#def1eb' if good else '#fae1d5'))
                    ax.text(ix,y,('%.3f' if ix<4 else '%.2f' if ix<6 else '%.1f')%v,ha='center',va='center',
                         color='#165946' if good else '#963c26',fontsize=10.2,weight='normal' if good else 'bold')
            if not j:ax.text(-3.0,2.5+6.38*m,BANDS[g],ha='center',va='center',fontsize=10.2,rotation=90,weight='bold',color=BLUE)
        for ix,s in enumerate(('≤ .30','≥ .70','≤ .30','≥ .70','≤ 9','≤ 12','≤ 80')):
            ax.text(ix,24.85,s,ha='center',va='center',color=GRAY,fontsize=9.2)
    fig.text(.055,.046,'12³ IoU repeats block decisions on the fine grid.    24³ uses the field that produced H1 and H2.    Time includes both forecasts.',fontsize=10.1,color=GRAY)
    art(fig,'joint')

def paired():
    fig,axes=plt.subplots(2,2,figsize=(12.3,8.45))
    fig.subplots_adjust(left=.168,right=.94,top=.765,bottom=.135,hspace=.48,wspace=.49)
    header(fig,'MECHANISM', 'Does the training projector still help after inversion?',
        'A against G at fixed trajectory length. A dot is one material, averaged over its two noise levels.', '24 objects    /    Four panels')
    for ax,(field,name) in zip(axes.flat,[('native_l2','24³ relative L2'),('native_iou','24³ intersection over union'),
                              ('h1_sigma','Hidden receivers    /    σ'),('h2_sigma','4.60 GHz    /    σ')]):
        sign=1 if 'iou' in field else -1
        clean(ax)
        ax.axvline(0,color=GRAY,lw=.7)
        ax.set_ylim(3.72,-.69)
        ax.grid(axis='x',color='#e2e9ec',lw=.6)
        ax.set_title(name,loc='left',pad=11,color=INK,weight='bold',fontsize=12)
        vals=[]
        for j,g in enumerate(BANDS):
            v=rows('paired_material',group=g,baseline='A_G')
            d=np.array([float(r[field])*sign for r in v])
            vals.extend(d)
            span=sign*np.array([float(r['mean']) for r in rows('omit_one',group=g,baseline='A_G',field=field)])
            assert len(d)==len(span)==6
            ax.plot([span.min(),span.max()],[j+.206,j+.206],color=INK,lw=2.1)
            ax.plot(d.mean(),j+.206,marker='D',ms=5.4,color=INK)
            ax.scatter(d,j+np.linspace(-.22,.07,6),s=36,color=np.where(d>=0,SEA,RED),edgecolors='white',linewidth=.55)
        limit=max(abs(np.array(vals)))*1.075
        ax.set_xlim(-limit,limit)
        ax.set_yticks(range(4),list(BANDS.values()),fontsize=9.8)
        ax.locator_params(axis='x',nbins=5)
        ax.ticklabel_format(style='sci',axis='x',scilimits=(-3,3))
    fig.text(.055,.043,'Orange    Geometry wins           Green    Projector wins          Diamond    Mean          Line    Range after omitting each material',color=GRAY,fontsize=10.3)
    art(fig,'paired')

def alignment():
    fig,axes=plt.subplots(1,3,figsize=(13.4,6.15))
    fig.subplots_adjust(left=.075,right=.966,top=.721,bottom=.218,wspace=.40)
    header(fig,'FIXED ANCHORS','How much does the full-wave correction change?',
         'Same start and input measurement. Each arrow connects geometric training to projected training for a single noise level.', 'First-use panel    /    six objects')
    pairs=rows('anchors',group='shift')
    for ax,(metric,name) in zip(axes,[('native_l2','24³ relative L2'),('h1_sigma','Hidden receivers    /    σ'),('h2_sigma','4.60 GHz    /    σ')]):
        clean(ax)
        ax.set_title(name,loc='left',color=INK,fontsize=12.2,pad=10,weight='bold')
        a=np.array([[float(r['direct_'+metric]),float(r['final_'+metric])] for r in pairs])
        lo=max(a.min()*.76,1.e-8);hi=a.max()*1.3
        ax.set(xscale='log',yscale='log',xlim=(lo,hi),ylim=(lo,hi),xlabel='Before correction',ylabel='After correction')
        ax.set_aspect('equal',adjustable='box')
        ax.plot([lo,hi],[lo,hi],color=GRAY,ls='--',lw=.8)
        ax.fill_between([lo,hi],[lo,hi],lo,color='#e1f3ec',alpha=.7)
        for i in range(6):
            for db in (70,80):
                q={r['method']:a[j] for j,r in enumerate(pairs) if int(r['idx'])==i and int(r['snr'])==db}
                ax.annotate('',xy=q['U'],xytext=q['G'],arrowprops=dict(arrowstyle='->',lw=.9,color='#61788c',shrinkB=2.7))
                for m,c in [('U',SEA),('G',GOLD)]:ax.scatter(*q[m],marker='o' if db==70 else 'D',s=32,c=c,edgecolors='white',lw=.5,zorder=4)
        for axis in (ax.xaxis,ax.yaxis):
            from matplotlib.ticker import FuncFormatter,LogLocator,NullFormatter
            axis.set_major_locator(LogLocator(base=10,subs=(1.,2.,5.)))
            axis.set_major_formatter(FuncFormatter(lambda x,t:f'{x:.2g}'))
            axis.set_minor_formatter(NullFormatter())
        ax.grid(color='#bbccd4',alpha=.4)
    fig.text(.056,.055,'Gold    G       Green    A        Circle    70 dB        Diamond    80 dB         Shading    The admitted output reduces error relative to its raw anchor.',fontsize=10,color=GRAY)
    art(fig,'anchors')
def calibration():
    fig,ax=plt.subplots(1,2,figsize=(12.9,6.4))
    fig.subplots_adjust(left=.082,right=.959,top=.714,bottom=.206,wspace=.245)
    header(fig,'FRONT END','One reference plane through the full inversion',
      'Twelve independent replays of the two feeds on six objects.  Numerical agreement requires the same reference-plane noise.', 'Bend   /   −20 dB coupling')
    a=rows('front',arm='CAL',stage='U')
    b=rows('front',arm='RAW',stage='U')
    for ax1 in ax:clean(ax1);ax1.grid(axis='y',color='#e0eaed')
    xx=np.arange(12)
    for k,title,c in [('margin','Nearest rounding boundary',BLUE),('max_abs','Largest de-embedding error',GOLD)]:
        ax[0].semilogy(xx,[float(v[k]) for v in a],'o-',color=c,lw=1.4,ms=5.5,label=title)
    ax[0].set_title('Before rounding   /   absolute wave error',loc='left',color=INK,fontsize=12,pad=12,weight='bold')
    ax[0].set_xticks(xx,[str(1+x//2)+('a' if x%2==0 else 'b') for x in xx])
    ax[0].legend(loc='lower left',bbox_to_anchor=(-.01,-.385),frameon=False,fontsize=9.4)
    labels=['Input','12³','Block','24³','H1','H2']
    keys=['input_rel','coarse_history_worst','block_history_worst','U_history_worst','h1_rel','h2_rel']
    for items,c,m in [(b,RED,'o'),(a,SEA,'D')]:
        for i,k in enumerate(keys):
            x=np.arange(12)*.042-.23+i
            z=[100*float(r[k]) for r in items]
            ax[1].scatter(x,z,s=22,c=c,marker=m,linewidth=.4,edgecolor='white')
    ax[1].set_title('Relative to ideal input   /   %',loc='left',color=INK,fontsize=12,pad=12,weight='bold')
    ax[1].set_xticks(range(6),labels)
    fig.text(.543,.073,'Orange circles   Bare cable        Green diamonds   5+1 calibration',fontsize=9.7,color=GRAY)
    fig.text(.543,.037,'a = 70 dB,  b = 80 dB.  Material columns show the largest step error.',fontsize=9.4,color=GRAY)
    art(fig,'front')
def main():
    verify()
    start=time.monotonic();cpu=time.process_time()
    def wait():
        nap=(time.process_time()-cpu)/.26-(time.monotonic()-start)
        if nap>0:time.sleep(nap)
    for plot in (grid,paired,alignment,calibration):
        plot();wait()
    for g,i in [('old',1),('old',2),('offset',3),('shift',0),('shift',1),('shift',2),('shift',3),('shift',4),('shift',5)]:
        for db in (70,80):
            sections(g,i,db);wait()
if __name__=='__main__':main()
