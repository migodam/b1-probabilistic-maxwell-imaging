"""Generate the English-language diagnostic figures directly from archived arrays."""
from core import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,LogNorm
from matplotlib.ticker import NullFormatter
from matplotlib.backends.backend_pdf import PdfPages

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titleweight':'bold',
 'axes.titlesize':9.5,'axes.titlepad':8,'axes.labelsize':8.2,'axes.linewidth':.7,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#6c7b8d','axes.labelcolor':'#152e48','text.color':'#142f46',
 'xtick.color':'#314659','ytick.color':'#314659','xtick.labelsize':7.6,'ytick.labelsize':7.6,
 'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.minor.size':1.5,'ytick.minor.size':1.5,
 'xtick.major.width':.65,'ytick.major.width':.65,'legend.fontsize':7.7,'axes.axisbelow':True,
 'grid.color':'#dce5eb','grid.linewidth':.55,'pdf.fonttype':42,'savefig.facecolor':'white',
 'mathtext.fontset':'dejavusans','figure.dpi':140})
PALETTE=['#205b9c','#c64514','#00836e']
LABELS=['Original','Inward','Calibrated']
MARKS='o^s'
F=HERE/'figures'
def fetch(records,**where):
    return [r for r in records if all(r[k]==str(v) for k,v in where.items())]
def select(records,key,**where):
    return np.asarray([float(r[key]) for r in fetch(records,**where)])
def legend(fig):
    handles=[Line2D([],[],lw=1.5,ms=5,marker=m,markeredgecolor='white',markeredgewidth=.45,color=c,label=l)
             for c,l,m in zip(PALETTE,LABELS,MARKS)]
    fig.legend(handles=handles,bbox_to_anchor=(.53,.998),loc='upper center',frameon=False,ncol=3,
               handlelength=2.4,handletextpad=.75,columnspacing=3.6,fontsize=8.7)
def export(fig,name):
    fig.savefig(F/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(F/(name+'.png'),dpi=310)
    plt.close(fig)
def interval(ax,cols,titles,log=False,scale=100):
    for i,(c,m,data) in enumerate(zip(PALETTE,MARKS,cols)):
        x=np.arange(len(data))+(i-1)*.214
        y=np.asarray(data)*scale
        center=np.median(y,axis=1)
        lo,hi=y.min(axis=1),y.max(axis=1)
        ax.vlines(x,lo,hi,color=c,lw=.9,zorder=2,alpha=.78)
        for k,t in zip(x,y):
            ax.scatter(np.full(len(t),k),t,s=6,color=c,marker='o',alpha=.45,linewidths=0,zorder=3)
        ax.scatter(x,center,color=c,marker=m,s=32,lw=.5,edgecolor='white',zorder=5)
    ax.set_xticks(np.arange(len(titles)),titles)
    ax.set_xlim(-.5,len(titles)-.5)
    if log:ax.set_yscale('log')
    else:ax.set_ylim(bottom=0)
    ax.grid(axis='y')

def diagnosis():
    vec=csvfile('vector_split.csv')
    fig,axs=plt.subplots(2,2,figsize=(8.30,5.78))
    fig.subplots_adjust(left=.078,right=.978,bottom=.098,top=.86,hspace=.56,wspace=.275)
    legend(fig)
    ax=axs[0,0]; ax.set_title('(a)  Same images, different hidden readouts',loc='left')
    records=csvfile('crossed_medians.csv')
    matrix=np.asarray([[select(records,'relative',estimate=src,geometry=physical(dst),protocol=dst)[0]
                        for src in NAMES] for dst in NAMES])*100
    cmap=LinearSegmentedColormap.from_list('blue',['#f1f8f9','#a2d6df','#306e99','#142e51'])
    ax.imshow(matrix,cmap=cmap,vmin=0,vmax=24,aspect='auto',interpolation='nearest')
    for i,j in product(range(3),repeat=2):
        val=matrix[i,j]
        ax.text(j,i,f'{val:.2f}%',ha='center',va='center',color='white' if val>12 else '#10293d',
                fontsize=9,fontweight='bold' if i==j else 'normal')
        if i==j:
            ax.add_patch(plt.Rectangle((j-.475,i-.465),.95,.93,fill=False,ec=PALETTE[i],lw=1.25))
    for val in [.5,1.5]:
        ax.axvline(val,c='white',lw=1.25);ax.axhline(val,c='white',lw=1.25)
    ax.set_yticks(range(3),LABELS,rotation=0)
    ax.set_xticks(range(3),LABELS)
    ax.set_xlabel('Image source'); ax.set_ylabel('')
    ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    ax=axs[0,1];ax.set_title('(b)  Cancellation in the complex wave error',loc='left')
    for name,c,m in zip(NAMES,PALETTE,MARKS):
        by=dict(arm=name,vol=6,readout='H')
        x=select(vec,'cosine',**by)
        y=select(vec,'total',**by)*1e4
        ax.scatter(x,y,s=30,marker=m,color=c,edgecolors='white',linewidth=.5,zorder=3)
    ax.set_xlabel('Cosine between grid and estimation errors')
    ax.set_ylabel(r'Hidden error, RMS ($\times 10^{-4}$)')
    ax.set_xlim(-1.02,-.63);ax.set_ylim(0,3.75)
    ax.set_xticks([-1,-.9,-.8,-.7])
    ax.grid()
    ax=axs[1,0]; ax.set_title('(c)  Path-integrated error components',loc='left')
    rows=csvfile('transfer_parts.csv')
    cols=[[select(rows,k,arm=name,threshold='1.0') for k in ['incompatibility','residual','weak','total']] for name in NAMES]
    interval(ax,cols,['Grid mismatch\nafter transfer','Active residual\nafter transfer','Weak\nsubspace','Vector\nsum'],log=True)
    ax.set_ylabel('Hidden amplitude / signal (%)')
    ax.set_ylim(.013,30)
    ax=axs[1,1];ax.set_title('(d)  Nonlinear refits with the same bounds',loc='left')
    rows=csvfile('refit_scores.csv')
    jobs=[(5,'clean','both'),(6,'clean','both'),(6,'noise','both'),(6,'noise','gradient'),(6,'noise','ridge'),(6,'noise','none')]
    cols=[[select(rows,'matched_rel',arm=name,n=n,noise=s,penalty=p) for n,s,p in jobs] for name in NAMES]
    interval(ax,cols,['5³ clean\nboth','6³ clean\nboth','6³ noisy\nboth','6³ noisy\ngrad.','6³ noisy\nridge','6³ noisy\nnone'])
    ax.set_ylabel('Hidden error (%)');ax.set_yticks([0,5,10,15,20])
    ax.set_ylim(0,max(20.8,np.max(cols)*108))
    ax.tick_params(axis='x',labelsize=7.1)
    export(fig,'diagnosis')

def alignment():
    fig=plt.figure(figsize=(8.35,5.86))
    gs=fig.add_gridspec(2,2,left=.082,right=.974,bottom=.093,top=.86,hspace=.52,wspace=.28)
    legend(fig)
    ax=fig.add_subplot(gs[0,0]);ax.set_title('(a)  Active sensitivity at the 6³ objects',loc='left')
    archive=read(OUT/'tangent_arrays.npz')
    for name,c in zip(NAMES,PALETTE):
        y=np.array([archive[f'{name}_truth6_{i:02}_sa'] for i in range(1,7)])
        x=np.arange(1,y.shape[1]+1)
        ax.fill_between(x,y.min(0),y.max(0),color=c,alpha=.10,lw=0)
        ax.plot(x,np.median(y,0),lw=1.4,color=c)
    ax.axhline(1,ls=(0,(4,3)),color='#516674',lw=.8)
    ax.axvspan(156.5,216,color='#dbe3e8',zorder=0)
    ax.set_yscale('log');ax.set_ylim(1.e-17,1.e5)
    ax.set_xlim(0,216);ax.set_xticks([1,50,100,156,216])
    ax.set_yticks([1e-16,1e-12,1e-8,1e-4,1,1e4])
    ax.set_ylabel('Whitened singular value');ax.set_xlabel('Active singular index')
    ax.text(186,7e-5,'Shared\nnull space\n(60)',fontsize=7.3,ha='center',va='center')
    ax.text(119,3.4,'Threshold',fontsize=7.1,ha='center')
    ax.grid(axis='y')
    ax=fig.add_subplot(gs[0,1]);ax.set_title('(b)  Active-to-hidden alignment at 6³',loc='left')
    rows=csvfile('tangents.csv')
    for name,c,m in zip(NAMES,PALETTE,MARKS):
        x=select(rows,'weak_H_energy',arm=name,anchor='truth6')*100
        y=select(rows,'weak_H_max',arm=name,anchor='truth6')
        ax.scatter(x,y,s=34,marker=m,c=c,edgecolors='white',lw=.55,zorder=3)
    ax.axhline(1,lw=.85,c='#516674',ls=(0,(4,3)))
    ax.set_xlim(.00085,.05);ax.set_xscale('log')
    ax.set_xticks([1e-3,.002,.005,.01,.02,.05],['0.001','0.002','0.005','0.01','0.02','0.05'])
    ax.set_ylim(0,4.0)
    ax.set_xlabel(r'Hidden energy in weak active directions (%)')
    ax.set_ylabel(r'Absolute gain $\|H P_{s<1}\|_2$')
    ax.grid()
    ax=fig.add_subplot(gs[1,0]);ax.set_title('(c)  Spatial spectrum of hidden sensitivity',loc='left')
    arch=read(OUT/'spatial_arrays.npz')
    w=arch['lambda'];xs=np.unique(w)
    for name,c in zip(NAMES,PALETTE):
        b=np.array([arch[f'{physical(name)}_{name}_H_{i:02}_laplace'] for i in range(1,7)])
        frac=np.array([b[:,w>=q].sum(1)/b.sum(1) for q in xs])
        ax.fill_between(xs,100*frac.min(1),100*frac.max(1),color=c,alpha=.095,lw=0)
        ax.plot(xs,np.median(frac,axis=1)*100,lw=1.45,color=c)
    ax.set_yscale('log');ax.set_ylim(1.e-5,150);ax.set_xlim(0,11)
    ax.axvline(4,color='#657681',lw=.8,ls='--')
    ax.set_xlabel(r'Grid Laplacian eigenvalue $\lambda$ on 5³')
    ax.set_ylabel(r'Energy at or above $\lambda$ (%)');ax.grid()
    panel=fig.add_subplot(gs[1,1]);panel.set_axis_off()
    panel.set_title('(d)  Hidden sensitivity across the image',loc='left')
    sub=gs[1,1].subgridspec(3,3,height_ratios=[.23,1,.4],hspace=.1,wspace=.12)
    for j,(name,lab) in enumerate(zip(NAMES,LABELS)):
        ax=fig.add_subplot(sub[1,j])
        b=np.array([arch[f'{physical(name)}_{name}_H_{i:02}_physical'] for i in range(1,7)])
        density=(b/b.sum(axis=1,keepdims=True)).mean(axis=0).reshape((5,)*3).sum(axis=2)*100
        im=ax.imshow(density.T,norm=LogNorm(.02,20.),cmap='magma',origin='lower',interpolation='nearest')
        ax.set_title(lab,fontsize=7.8,fontweight='normal',pad=4)
        ax.set_axis_off()
    cb=fig.colorbar(im,cax=panel.inset_axes([.095,.105,.81,.053]),orientation='horizontal')
    cb.set_ticks([.02,.1,1,5,20],labels=['0.02','0.1','1','5','20'])
    cb.ax.tick_params(labelsize=7.2,pad=1.5)
    cb.set_label('Mean energy per xy column (%), summed along z',labelpad=1.7,fontsize=7.7)
    export(fig,'alignment')

def mesh():
    fig,axs=plt.subplots(2,2,figsize=(8.35,5.62))
    fig.subplots_adjust(left=.087,right=.974,bottom=.105,top=.865,hspace=.53,wspace=.28)
    legend(fig)
    metal=csvfile('metal.csv');bulk=csvfile('volume.csv')
    for j,obs in enumerate('AH'):
        ax=axs[0,j]
        ax.set_title(['(a)  Metal refinement, active ports','(b)  Metal refinement, hidden ports'][j],loc='left')
        cols=[[select(metal,k,arm=name,mesh=a,ref=b,readout=obs)
            for k in ['target_rel','calibrated_rel'] for a,b in [('coarse','main'),('main','fine')]] for name in NAMES]
        interval(ax,cols,['876–1968\nraw','1968–2856\nraw','876–1968\ncalibrated','1968–2856\ncalibrated'],log=True)
        ax.axvline(1.5,color='#8493a3',linestyle='--',lw=.6)
        ax.set_ylabel('Change in target wave (%)')
        ax.yaxis.set_minor_formatter(NullFormatter())
        if j==1:
            ax.set_ylim(1.5,41)
            ax.set_yticks([2,5,10,20,40],[2,5,10,20,40])
        ax=axs[1,j]
        ax.set_title(['(c)  Fixed 5³ projection, hidden ports','(d)  Fixed P6 estimate, hidden ports'][j],loc='left')
        terms=['original6','projection6','n8','n10','n12']
        cols=[[select(bulk,['P5_','est_'][j]+v,arm=name,readout='H') for v in terms] for name in NAMES]
        interval(ax,cols,['6³\noriginal','6³\nprojected','8³','10³','12³'])
        ax.set_ylabel('Hidden error (%)')
        ax.set_xlabel('Reference grid',labelpad=2)
    export(fig,'mesh')

def slices():
    truth=parents()
    fields=[('Reference 12³',truth['fine']),('Projection 5³',np.asarray([project(x) for x in truth['fine']]))]
    fields.extend((lab,oldset(name)[2]['x']) for lab,name in zip(LABELS,NAMES))
    with PdfPages(F/'six_objects.pdf',metadata={'CreationDate':None,'ModDate':None}) as pdf:
        for i,obj in enumerate(CASES):
            fig,axs=plt.subplots(4,5,figsize=(8.45,6.72))
            fig.subplots_adjust(left=.064,right=.985,bottom=.118,top=.892,hspace=.075,wspace=.054)
            pos=.01
            for j,(lab,ar) in enumerate(fields):
                a=ar[i];n=round(a.size**(1/3))
                a=a.reshape([n]*3)
                k=int((.12+pos)*n/.24)
                for u,b in enumerate([a[:,:,k],a[:,k,:],a[k,:,:],a.max(2)]):
                    ax=axs[u,j]
                    im=ax.imshow(b.T,origin='lower',interpolation='nearest',cmap='viridis',vmin=0,vmax=3.2)
                    ax.set_xticks([]);ax.set_yticks([])
                    for s in ax.spines.values():s.set_visible(False)
                    if j==0:ax.set_ylabel(['xy','xz','yz','max over z'][u],fontsize=9)
                axs[0,j].set_title(lab,fontsize=9.3)
            fig.suptitle('P6 archived images   /   '+obj+'   /   slices at +0.01 λ',fontsize=11,y=.971)
            cb=fig.colorbar(im,cax=fig.add_axes([.24,.060,.54,.018]),orientation='horizontal')
            cb.set_ticks([0,.3,1,2,3.2]);cb.set_label('Contrast  χ  on a 0.24 λ cube')
            pdf.savefig(fig)
            plt.close(fig)

if __name__=='__main__':
    t=now()
    diagnosis()
    alignment()
    mesh()
    slices()
    receipt('figures',t)
