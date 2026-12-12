"""Draw only actual arrays, including all disconnected components. Read truth after the full seal."""
from close_panel import verify, E4, xdir, store
from panels import *
from gallery import GROUPS
from matplotlib.patches import FancyBboxPatch
import time
F=xdir/'figures';F.mkdir(exist_ok=True)
RED='#bd5036';BLUE='#395586';IND='#775285';SEA='#067965'
BANDS={'old':'Original six','new':'Previous six','offset':'New six'}
NAMES={'old':['Four blocks','Eccentric core','Hollow cube','Two blocks','Crossed bars','Graded shell'],
 'new':['Curved core','Four-lobe shell','Helical tube','Split ring','Graded bend','Perforated sheet'],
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
    with np.load({'old':SRC,'new':J/'confirmation','offset':J/'offset_panel'}[g]/'vault'/(name+'.npz')) as truth:
        t=truth['x_fine'];core='core' in name or name=='offset00'
        if core:mask=t>3.9
        elif g=='old':mask=np.zeros_like(t,dtype=bool)
        else:mask=truth['void_mask'].astype(bool)
        pt=np.rint(np.argwhere(mask).mean(0)).astype(int) if mask.any() else np.array([11,12,11])
        if g=='offset' and i==3:
            q=np.argwhere(mask)
            pt=q[np.argmin(((q-pt)**2).sum(1))]
    cut=core or name in ('offset01','hollow_cube','conf05','offset03')
    views=[('Reference',t,None,INK)]
    for a,k,title,color in [('C','U','C   physics',BLUE),('A','base','A   before',GRAY),('A','I','I   no guide',GOLD),('A','U','A   full 24³',SEA)]:
        q=rows('scores',group=g,target=name,snr=str(db),arm=a,stage=k)[0]
        with np.load(store/'results'/g/f'{g}{i:02d}_{db}_{a}.npz') as arr:views.append((title,arr[k+'_material'],q,color))
    fig,axes=plt.subplots(4,5,figsize=(13.2,12.0))
    fig.subplots_adjust(left=.076,bottom=.148,right=.969,top=.799,hspace=.029,wspace=.041)
    sub='All volumes at χ = 0.30. '+('An identical octant is removed. ' if cut else '')+('The core is shown at χ = 2.95.' if core else 'All disconnected regions are included.')
    header(fig,'NATIVE 24³',NAMES[g][i],sub,BANDS[g]+'    /    '+str(db)+' dB')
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
    fig,axes=plt.subplots(1,2,figsize=(13.8,10.6))
    fig.subplots_adjust(left=.168,right=.981,bottom=.102,top=.793,wspace=.09)
    header(fig,'ALL OBJECTS','Which structures also predict the withheld waves?',
      'A  /  final reconstruction.  Green passes a single limit.  Orange misses it.  Both noise levels share the same objects.', '18 objects   /   2 noise levels')
    records=rows('scores',arm='A',stage='U')
    for j,db in enumerate(('70','80')):
        ax=axes[j];clean(ax)
        labels=['12³ L2','12³ IoU','24³ L2','24³ IoU','H1 / σ','H2 / σ','Time / s']
        fields='rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma charged_s'.split()
        ax.set(xlim=(-.55,6.55),ylim=(18.55,-.65),yticks=[])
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
            ax.text(ix,18.42,s,ha='center',va='center',color=GRAY,fontsize=9.2)
    fig.text(.055,.046,'12³ IoU repeats block decisions on the fine grid.    24³ uses the field that produced H1 and H2.    Time includes both forecasts.',fontsize=10.1,color=GRAY)
    art(fig,'joint')

def paired():
    fig,axes=plt.subplots(2,2,figsize=(12.9,8.9))
    fig.subplots_adjust(left=.154,right=.964,top=.766,bottom=.115,hspace=.36,wspace=.34)
    header(fig,'PAIRED EFFECTS','What changes when all fine cells are released?',
        'New six objects.  For each object, average the two paired differences.  Positive numbers favour the full method A.', 'Conditional controls   /   n = 6')
    q=rows('paired_material',group='offset')
    controls=[('C_U','Physics C'),('A_base','Before release'),('A_I','No guide I'),('A_L','Linear L'),('A_S','One phase S')]
    cl=[SEA,BLUE,'#b87922',IND,'#469cc2',RED]
    for ax,(k,title,sign) in zip(axes.flat,[('native_l2','24³   /   reduction in Rel-L2',-1),('native_iou','24³   /   increase in IoU',1),('h1_sigma','H1   /   lower error in σ',-1),('h2_sigma','H2   /   lower error in σ',-1)]):
        clean(ax);ax.axvline(0,color=INK,alpha=.65,lw=.9);ax.grid(axis='x',lw=.65,color='#e2e9ec')
        ax.set_title(title,loc='left',color=INK,fontsize=12,pad=9,weight='bold')
        ax.set_yticks(range(5),[label for _,label in controls])
        ax.set_ylim(4.6,-.65)
        for i,(base,_) in enumerate(controls):
            z=np.array([sign*float(next(t[k] for t in q if (t['target'],t['baseline'])==(n,base))) for n,_ in GROUPS['offset']])
            ax.plot([z.min(),z.max()],[i]*2,color='#b0c6cb',lw=1.35,zorder=1)
            ax.scatter(z,i+np.linspace(-.145,.145,6),s=44,c=cl,edgecolors='white',linewidth=.72,zorder=3)
            ax.scatter([z.mean()],[i],s=49,c=INK,marker='D',edgecolors='white',linewidth=.75,zorder=4)
        ax.margins(x=.1)
    h=[Line2D([],[],marker='o',color=c,ls='none',markersize=7,label=k) for c,k in zip(cl,NAMES['offset'])]
    h+=[Line2D([],[],marker='D',color=INK,ls='none',markersize=6,label='Mean')]
    fig.legend(handles=h,loc='lower center',ncol=7,fontsize=9.2,frameon=False,bbox_to_anchor=(.51,.013),columnspacing=1.2,handletextpad=.16)
    art(fig,'effects')

def modes():
    fig,axs=plt.subplots(1,3,figsize=(13.5,6.6))
    fig.subplots_adjust(left=.109,right=.975,top=.714,bottom=.204,wspace=.26)
    header(fig,'ERROR DECOMPOSITION','Where is the squared error removed?',
        'Each bar starts at zero and averages both noise levels for six materials.  Below zero, error increased.', '24³   /   orthogonal components')
    lab=['A   full','I   none','L   linear','S   single']
    groups=[('block','Original means',BLUE),('overlap','Additional means',SEA),('alternating','Alternating',GOLD)]
    for i,g in enumerate(BANDS):
        ax=axs[i];clean(ax)
        ax.axhline(0,color=INK,lw=.85)
        ax.set_title(BANDS[g],pad=12,fontsize=12,color=INK,weight='bold',loc='left')
        x=np.arange(4)
        for j,(key,_,c) in enumerate(groups):
            d=[np.mean([float(t['reduction_'+key]) for t in rows('energy',group=g,stage=s)]) for s in 'UILS']
            ax.bar(x+.245*(j-1),np.array(d)*100,width=.222,color=c)
        ax.set_xticks(x,lab,rotation=21,ha='right')
        ax.grid(axis='y',color='#dae5ea',linewidth=.65)
        if i==0:ax.set_ylabel('Reduction  /  % of reference energy',color=GRAY,fontsize=10)
    fig.legend(handles=[Rectangle((0,0),1,1,color=c,label=f) for _,f,c in groups],ncol=3,loc='lower center',bbox_to_anchor=(.5,.019),frameon=False)
    art(fig,'energy')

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
    for plot in (grid,paired,modes,calibration):
        plot();wait()
    for g,i in [('old',1),('old',2),('offset',0),('offset',1),('offset',3),('new',5)]:
        for db in (70,80):
            sections(g,i,db);wait()
if __name__=='__main__':main()
