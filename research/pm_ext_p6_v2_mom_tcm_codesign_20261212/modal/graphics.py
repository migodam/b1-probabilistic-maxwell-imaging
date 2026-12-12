"""Orthographic cutaways and spectra from saved RWG currents, without smoothing."""
from common import *
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,LinearSegmentedColormap
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.ticker import ScalarFormatter
from scipy.spatial import ConvexHull
from itertools import product
import design as d

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,
            'axes.titlesize':9.5,'legend.fontsize':7.5,'axes.titlepad':7,
            'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
            'xtick.major.width':.65,'ytick.major.width':.65,'pdf.fonttype':42,
            'axes.edgecolor':'#3d5265','text.color':'#162e40','axes.labelcolor':'#162e40',
            'xtick.color':'#344e63','ytick.color':'#344e63','grid.color':'#dce4eb',
            'grid.linewidth':.5,'lines.linewidth':1.5,'savefig.facecolor':'white'})
COL=['#135b87','#c55025','#078175','#8a4a9f','#d09225','#354055']
def read(name):
    with (DATA/name).open() as f:return list(csv.DictReader(f))
def saveplot(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',pad_inches=.05,dpi=250)
    plt.close(fig)
def axis(a,title,xlabel,ylabel):
    a.set_title(title,loc='left',fontweight='bold')
    a.set(xlabel=xlabel,ylabel=ylabel)
    a.grid(True);a.set_axisbelow(True)

def degeneracy():
    raw=read('bare.csv');split=read('split.csv');rank=read('split_rank.csv')
    fig,axs=plt.subplots(1,3,figsize=(10.5,2.95),layout='constrained')
    a=axs[0]
    for i,label in enumerate(['TE101','TE011']):
        rows=[r for r in raw if int(r['n'])==6 and r['polarization']==label]
        delta=np.linspace(-.03,.03,201)
        exact=1.5*np.hypot(1/(.71*np.exp((-1)**i*delta)),1/.63)
        a.plot(100*delta,exact,'-',color=COL[i],lw=1.25,label=r'$\mathrm{TE}_{'+label[2:]+'}$')
        a.plot([100*float(r['deformation']) for r in rows],[float(r['fit_GHz']) for r in rows],
               'o',color=COL[i],mfc='white',ms=4,mew=1.1)
    a.plot([],[],'o',color='#405568',mfc='white',ms=4,label='RWG poles')
    a.legend(frameon=False,loc='lower center',ncol=3,columnspacing=.8,handlelength=1.2,fontsize=7)
    a.set_ylim(3.104,3.236);a.set_xticks([-3,-1.5,0,1.5,3])
    axis(a,'(a)  Constant volume','Log stretch, 100δ','Resonance (GHz)')
    a=axs[1];rows=[r for r in split if int(r['n'])==6]
    xx=[float(r['deltaX']) for r in rows]
    for lab,name,style,col in [('mobile','Coupled','o-',COL[1]),('pinned','Null projection','-',COL[0]),
                               ('predicted_mobile','First order','--',COL[5])]:
        a.plot(xx,[float(r[lab]) for r in rows],style,color=col,label=name,ms=3,mfc='white')
    a.set_ylim(1.530,2.080)
    a.legend(frameon=False,loc='upper left',fontsize=7)
    axis(a,'(b)  One reactive port','Added reactance (Ω)','Characteristic number, λ')
    a=axs[2];rows=[r for r in rank if int(r['n'])==6]
    x=np.arange(3)
    bars=a.bar(x,[float(r['rank']) for r in rows],color=[COL[5],COL[0],COL[2]],width=.56)
    a.bar_label(bars,padding=3,fontsize=8,fontweight='bold')
    a.set_ylim(0,56)
    a.set_xticks(x,['None','One','Eight'])
    axis(a,'(c)  Same 20 code slots','Switched ports','Detectable directions')
    a.grid(False,axis='x')
    saveplot(fig,'splitting')

def current_cutaway(ax,raw,mode,cmap,norm):
    v=raw['vertices'];tri=raw['faces'];xyz=v[tri]
    jc=raw['Jsurf'][mode];w=int(raw['wall']);centers=xyz.mean(1)
    # Orthographic unit basis without angle-dependent projective distortion.
    camera=np.array([1.4,-2.,1.38]);camera/=la.norm(camera)
    horizontal=np.cross([0.,0.,1.],camera);horizontal/=la.norm(horizontal)
    vertical=np.cross(camera,horizontal)
    P=np.column_stack((horizontal,vertical));uv=xyz@P
    # Rendering crop removes only faces between the camera and the interior.
    normals=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    back=np.flatnonzero(normals[:w]@camera<0)
    values=20*np.log10(np.maximum(la.norm(jc,axis=1),1e-12))
    colors=cmap(norm(values))
    ax.add_collection(PolyCollection(uv[back],facecolors=colors[back],edgecolors='#3e526219',
                                        linewidths=.22,zorder=1))
    # Arrows are at unsmoothed centroid locations; each shows the signed projection.
    def arrows(ids,r,layer,wall=False):
        start=centers[ids]@P
        dr=(jc[ids]/np.maximum(la.norm(jc[ids],axis=1)[:,None],1e-12))@P*r
        col=np.where(values[ids]<-1,'#fcfefe','#102f47')
        ax.quiver(start[:,0],start[:,1],dr[:,0],dr[:,1],color=col,angles='xy',
                  scale_units='xy',scale=1,pivot='mid',width=.0026 if wall else .003,
                  headwidth=3.,headlength=4.,headaxislength=3.7,zorder=layer)
    arrows(back[::5],.040,2,True)
    count=(len(xyz)-w)//12
    blocks=np.arange(w,len(xyz)).reshape(12,count)
    ranks=np.argsort(centers[blocks].mean(1)@camera)
    for i,r in enumerate(ranks):
        block=blocks[r];layer=4+3*i
        ax.add_collection(PolyCollection(uv[block],facecolors=colors[block],
                                     edgecolors=colors[block],linewidths=.17,zorder=layer))
        V=uv[block].reshape(-1,2)
        rim=ConvexHull(V).vertices
        hull=V[np.r_[rim,rim[0]]]
        ax.plot(*hull.T,color='#162e40',lw=.39,zorder=layer+.25)
        # Two arrows per strip, selected away from the feed line.
        arrows(block[[count//4,3*count//4]],.037,layer+1)
        if r in d.active:
            center=V.mean(axis=0)
            ax.plot(*center,'o',ms=4,mew=1.,markeredgecolor='white',mfc='#192e46',zorder=layer+2)
    corners=np.array(list(product([-1,1],repeat=3)))*d.DIMS/2
    lines=[];dashes=[]
    for i,p in enumerate(corners):
        for q in corners[i+1:]:
            if (p!=q).sum()!=1:continue
            front=(np.sign(p+q)==np.sign(camera)).sum()==2
            (dashes if front else lines).append(np.stack([p,q])@P)
    ax.add_collection(LineCollection(lines,colors='#193950',linewidths=.5,zorder=3))
    ax.add_collection(LineCollection(dashes,colors='#38536c99',linewidths=.55,linestyles='dashed',zorder=50))
    origin=np.array([-.45,-.462])
    for label,arr in zip(('x','y','z'),P):
        tip=origin+.10*arr
        ax.annotate('',tip,origin,arrowprops=dict(arrowstyle='->',color='#3d5265',lw=.8,shrinkA=0,shrinkB=0))
        ax.text(*(origin+.132*arr),label,fontsize=7,ha='center',va='center')
    ax.set(xlim=(-.54,.54),ylim=(-.546,.546),aspect='equal')
    ax.axis('off')

def currents(name,label):
    sources=[np.load(DATA/(arm+'_main_empty_3000.npz')) for arm in ['original',name]]
    fig,axs=plt.subplots(2,2,figsize=(7.7,7.8),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('mom',['#182a58','#29578a','#34879a','#7fbeb5',
                                    '#eedf9f','#ed9a4f','#be4733','#75153a'])
    norm=Normalize(-36,28)
    for row,raw in enumerate(sources):
        for mode in range(2):
            ax=axs[row,mode]
            current_cutaway(ax,raw,mode,cmap,norm)
            lam=raw['lam'][raw['order'][mode]]
            letter='abcd'[2*row+mode]
            n='Baseline' if not row else label
            ax.set_title(f'({letter})  {n}   /   Mode {mode+1}      λ = {lam:.3f}',loc='left',fontsize=9.5,weight='bold')
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm,cmap),ax=axs,orientation='horizontal',aspect=42,
                     fraction=.042,pad=.018,ticks=np.arange(-32,25,8),extend='both')
    bar.set_label('Centroid surface current (dB re 1 A / λ₀)     •     white rings mark active feeds')
    saveplot(fig,'currents_3d')
    for s in sources:s.close()

def gram(name,label):
    fig,axs=plt.subplots(2,3,figsize=(8.9,5.4),layout='constrained')
    for row,arm in enumerate(['original',name]):
        n='Baseline' if not row else label
        raw=np.load(DATA/(arm+'_main_empty_3000.npz'))
        for col,(key,title) in enumerate([('power_gram','Total real power'),('electric_gram','Imaging volume'),
                                           ('product_gram','Field products')]):
            a=axs[row,col]
            mat=abs(raw[key]);g=len(mat)
            handle=a.imshow(mat,origin='upper',cmap='magma',vmin=0,vmax=1,interpolation='nearest')
            if g==8:
                a.set_xticks(range(8),range(1,9));a.set_yticks(range(8),range(1,9))
            else:
                ticks=[0,7,14,21,28,35]
                a.set_xticks(ticks,[x+1 for x in ticks]);a.set_yticks(ticks,[x+1 for x in ticks])
            a.tick_params(labelsize=7,length=0)
            a.set_title(f"({'abcdef'[row*3+col]})  {title}",loc='left',weight='bold',fontsize=8.8)
            m=np.max(mat[~np.eye(g,dtype=bool)])
            val=f'{m:.1e}' if m<1e-5 else f'{m:.5f}'
            a.set_xlabel(f'Maximum off-diagonal  {val}',fontsize=7.5)
            if col==0:a.set_ylabel(n,fontsize=9,weight='bold')
        raw.close()
    fig.colorbar(handle,ax=axs,aspect=38,fraction=.028,pad=.025,label='Absolute normalized inner product')
    saveplot(fig,'orthogonality')

def trajectories():
    fig,axs=plt.subplots(2,2,figsize=(9.1,5.25))
    fig.subplots_adjust(left=.082,right=.985,top=.91,bottom=.09,wspace=.22,hspace=.44)
    for j,tag in enumerate(['original','fin']):
        name=['Baseline','Fin'][j]
        with np.load(DATA/f'{tag}_trajectory.npz') as u:
            for i,key in enumerate(['frequency','loading']):
                a=axs[i,j]
                X=u[key+'_t'];y=u[key+'_lambda'];flags=u[key+'_ambiguous'].astype(bool)
                if i==0:X=(1+X)*3
                a.axhspan(-np.arcsinh(1),np.arcsinh(1),color='#eaf3ed',zorder=-1)
                for b in range(6):
                    a.plot(X,np.arcsinh(y[:,b]),color=COL[b],lw=1.35,label=f'Branch {b+1}')
                    keep=flags[:,b]
                    a.plot(X[keep],np.arcsinh(y[keep,b]),'o',mfc='white',mec=COL[b],ms=4,mew=1.,zorder=6)
                ticks=[-50,-10,-3,-1,0,1,3,10,30]
                a.set_yticks(np.arcsinh(ticks),ticks,fontsize=7.25)
                a.set_ylim(np.arcsinh([-66,32]))
                a.set_xlim(X[0],X[-1])
                if not i:a.set_xticks(np.linspace(2.7,3.3,7))
                label='Fixed components, GHz' if not i else 'Reactance fraction from code 0 to 1'
                title='Frequency sweep' if not i else 'Load sweep at 3 GHz'
                axis(a,f"({'abcd'[i*2+j]})  {name}    /    {title}",label,'Characteristic number, λ')
    lh=axs[0,0].get_legend_handles_labels()[0]
    lh.append(mpl.lines.Line2D([],[],marker='o',ms=4,mfc='white',color='#213445',ls='none',label='Ambiguous'))
    fig.legend(handles=lh,ncol=7,frameon=False,loc='upper center',bbox_to_anchor=(.53,1.015),columnspacing=1.4)
    saveplot(fig,'trajectory')

def ranks():
    fig,axs=plt.subplots(2,2,figsize=(8.1,5.),layout='constrained')
    for i,(tag,label) in enumerate([('originalB','Baseline'),('fin','Fin')]):
        rows=[x for x in read(f'{tag}_main_combined.csv') if x['state']=='empty']
        raw=np.load(DATA/f'{tag}_main_empty_combined.npz')
        for j,key in enumerate(['active','hidden']):
            a=axs[0,j]
            sv=raw[key]
            a.semilogy(np.arange(1,len(sv)+1),sv,color=COL[i],lw=1.5,
                label=f'{label}   ({(sv>=1).sum()} above threshold)')
            a.axhline(1.,color='#536277',ls='--',lw=.85)
            a.set_xlim(0,125);a.set_ylim(1e-6,1e4)
            axis(a,f"({'ab'[j]})  {key.capitalize()} material spectrum",'Singular-value index','Whitened singular value')
            a.legend(frameon=False,loc='upper right',fontsize=7)
            a=axs[1,j]
            cut=[int(r['cut']) for r in rows[:-1]]
            vals=[float(r['err_J'+'AH'[j]]) for r in rows[:-1]]
            a.semilogy(range(len(cut)),vals,'o-',mfc='white',ms=3.8,color=COL[i],label=label)
            a.set_xticks(range(len(cut)),cut)
            a.set_ylim(3e-5,4.)
            axis(a,f"({'cd'[j]})  {key.capitalize()} modal truncation",'Retained modes per frequency','Relative Jacobian error')
            a.legend(frameon=False,loc='lower left')
        raw.close()
    saveplot(fig,'modal_rank')

if __name__=='__main__':
    t=now()
    degeneracy()
    currents('fin','Fin')
    gram('fin','Fin')
    trajectories()
    ranks()
    save('graphics_cost.json',cost(t))
