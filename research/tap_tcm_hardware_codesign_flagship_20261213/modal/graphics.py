"""Vector figures at real triangle centroids, with orthographic projection."""
from aggregate import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.colors import Normalize,LinearSegmentedColormap
from scipy.spatial import ConvexHull
from itertools import product
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.,
      'axes.titlesize':9,'axes.titleweight':'bold','legend.fontsize':7.25,
      'axes.titlepad':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.62,
      'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42,'ps.fonttype':42,
      'axes.edgecolor':'#325471','text.color':'#162e40','axes.labelcolor':'#162e40',
      'xtick.color':'#344e63','ytick.color':'#344e63','grid.color':'#dde6ea',
      'grid.linewidth':.52,'lines.linewidth':1.5,'savefig.facecolor':'white'})
PAL=['#305583','#d1612f','#008375']
CMAP=LinearSegmentedColormap.from_list('coherent',['#172749','#285491','#318caa','#8fc3be',
                                                  '#f2e4ab','#f5ad58','#d45838','#7b214a'])
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.045)
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',pad_inches=.045,dpi=235)
    plt.close(fig)
def read(name):return list(csv.DictReader((DATA/name).open()))
def title(ax,text,x=None,y=None):
    ax.set_title(text,loc='left')
    if x:ax.set_xlabel(x)
    if y:ax.set_ylabel(y)
    ax.grid(True);ax.set_axisbelow(True)
def cutaway(ax,z,norm,driven=False):
    vertices=z['vertices'];faces=z['faces'];xyz=vertices[faces]
    cent=xyz.mean(1);nw=int(z['wall'])
    # Look up from below. The near-side three walls are cropped for display only.
    eye=np.array([1.49,-2.,-1.25]);eye/=la.norm(eye)
    x=np.cross([0.,0.,1.],eye);x/=la.norm(x)
    y=np.cross(eye,x)
    projection=np.column_stack((x,y))
    uv=xyz@projection
    normals=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    rear=np.flatnonzero(normals[:nw]@eye<0)
    j=z['centroid'][0]
    ref=la.norm(j,axis=1)
    amplitude=z['rms_surface'] if driven else ref
    val=20*np.log10(np.maximum(amplitude,1.e-14))
    color=CMAP(norm(val))
    ax.add_collection(PolyCollection(uv[rear],facecolors=color[rear],edgecolors='#43596f23',
                                         linewidths=.19,zorder=1))
    def arrow(inds,scale,level):
        if driven:return
        pos=cent[inds]@projection
        dr=(j[inds]/np.maximum(ref[inds,None],1.e-12))@projection*scale
        arrow_color=np.where((val[inds]<-9)|(val[inds]>17),'#ffffff','#102a43')
        ax.quiver(*pos.T,*dr.T,color=arrow_color,angles='xy',scale_units='xy',scale=1.,
                  pivot='mid',width=.0028,headwidth=3.45,headlength=4.6,headaxislength=3.8,
                  zorder=level)
    arrow(rear[::5],.041,2)
    blocks=np.arange(nw,len(faces)).reshape(12,-1)
    ordering=np.argsort(cent[blocks].mean(1)@eye)
    for i,r in enumerate(ordering):
        block=blocks[r];layer=4+3*i
        ax.add_collection(PolyCollection(uv[block],facecolors=color[block],edgecolors=color[block],
                                       linewidths=.17,zorder=layer))
        path=uv[block].reshape(-1,2)
        rim=ConvexHull(path).vertices
        hull=path[np.r_[rim,rim[0]]]
        ax.plot(*hull.T,color='#102942',lw=.38,zorder=layer+.2)
        arrow(block[[len(block)//4,3*len(block)//4]],.040,layer+1)
        marker=z['active_share'][r] if driven else float(r in z['ref_active'])
        if marker>0:
            ax.plot(*path.mean(axis=0),'o',ms=2.1+2.8*np.sqrt(marker),mew=.9,mfc='#142b42',
                    markeredgecolor='white',zorder=57)
    corners=np.array(list(product([-1.,1.],repeat=3)))*d.DIMS/2
    solid=[];hidden=[]
    for i,p in enumerate(corners):
        for q in corners[i+1:]:
            if sum(p!=q)!=1:continue
            front=(np.sign(p+q)==np.sign(eye)).sum()==2
            (hidden if front else solid).append(np.stack([p,q])@projection)
    ax.add_collection(LineCollection(solid,colors='#243e51',linewidths=.52,zorder=3))
    ax.add_collection(LineCollection(hidden,colors='#43617d9a',linewidths=.54,linestyles='dashed',zorder=50))
    o=np.array([-.43,-.42])
    for tag,arr in zip('xyz',projection):
        ax.annotate('',o+.102*arr,o,arrowprops=dict(arrowstyle='->',lw=.8,color='#354954',shrinkA=0,shrinkB=0))
        ax.text(*(o+.129*arr),tag,fontsize=7,ha='center',va='center')
    ax.set(xlim=(-.55,.55),ylim=(-.53,.52),aspect='equal')
    ax.axis('off')
def currents(freq):
    fig,axs=plt.subplots(2,3,figsize=(8.7,6.1),layout='constrained')
    titles=['S1  •  Original enclosure','S2  •  Fixed asymmetry','S3  •  Sparse routing']
    norm=Normalize(-37,24)
    for c,name in enumerate(ARMS):
        with np.load(paths(name,freq)[0]) as z:
            lam=z['lam'][z['order'][0]]
            for r in range(2):
                a=axs[r,c];cutaway(a,z,norm,driven=r==1)
                suffix=titles[c] if r==0 else f'{name}  •  Driven RMS'
                a.set_title(f"({'abcdef'[3*r+c]})  {suffix}",pad=2,loc='left',fontsize=8.7)
                if r==0:sub=f'Reference mode    λ = {lam:.3f}'
                else:sub=f"{np.count_nonzero(z['active_share']>0)} feeds used   /   {len(z['L'])} codes"
                a.text(.5,-.01,sub,transform=a.transAxes,ha='center',fontsize=7.8)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm,CMAP),ax=axs,orientation='horizontal',
                     aspect=53,fraction=.04,pad=.032,ticks=np.arange(-36,25,10),extend='both')
    bar.set_label(f'Surface current at {freq:.2f} GHz (dB re 1 A / λ₀)      •      White rings indicate driven ports')
    save(fig,'currents')
def panels(freq):
    fig,axs=plt.subplots(3,3,figsize=(7.05,6.93),layout='constrained')
    titles=['Total real power','ROI electric fields','Bilinear field products']
    for r,name in enumerate(ARMS):
        with np.load(paths(name,freq)[0]) as z:
            for c,key in enumerate(['power_gram','field_gram','product_gram']):
                a=axs[r,c];G=abs(z[key]);n=len(G)
                m=a.pcolormesh(np.arange(n+1),np.arange(n+1),G,vmin=0,vmax=1,cmap='magma',shading='flat')
                a.set_aspect('equal',adjustable='box');a.invert_yaxis()
                ticks=np.arange(8) if n==8 else np.arange(0,36,7)
                a.set_xticks(ticks+.5,ticks+1);a.set_yticks(ticks+.5,ticks+1)
                a.tick_params(length=0,labelsize=7.)
                if c==0:a.set_ylabel(name,labelpad=7,weight='bold')
                if r==0:a.set_title(titles[c],fontsize=8.5)
                off=offdiag(G);val=f'{off:.1e}' if c==0 else f'{off:.5f}'
                a.set_xlabel('Max. off diagonal  '+val,fontsize=7.6)
    bar=fig.colorbar(m,ax=axs,orientation='vertical',fraction=.034,aspect=46,pad=.018)
    bar.set_label(f'Absolute normalized inner product   /   {freq:.2f} GHz')
    save(fig,'products')
def sections(freq):
    fig,axs=plt.subplots(3,3,figsize=(7.,6.9),layout='constrained')
    labels=[('y','z'),('x','z'),('x','y')];planes=['x','y','z']
    values=[]
    for name in ARMS:
        with np.load(paths(name,freq)[0]) as z:values.append(20*np.log10(z['rms_electric'].reshape(N,N,N)))
    cuts=[np.take(E,N//2,axis=c) for E in values for c in range(3)]
    lo=np.floor(np.min(cuts));hi=np.ceil(np.max(cuts))
    for r,(name,E) in enumerate(zip(ARMS,values)):
        for c in range(3):
            a=axs[r,c];p=np.take(E,N//2,axis=c).T;grid=np.linspace(-.12,.12,N+1)
            surf=a.pcolormesh(grid,grid,p,cmap=CMAP,shading='flat',vmin=lo,vmax=hi)
            a.set_aspect('equal');a.set_xticks([-.12,0,.12]);a.set_yticks([-.12,0,.12])
            if r==0:a.set_title(f'{planes[c]} = +0.015 λ₀')
            a.set_ylabel((name+'     ' if c==0 else '')+labels[c][1]+' / λ₀')
            if r==2:a.set_xlabel(labels[c][0]+' / λ₀')
            else:a.tick_params(labelbottom=False)
            a.tick_params(labelsize=7,length=2.5)
    fig.colorbar(surf,ax=axs,fraction=.03,aspect=45,pad=.015,label=f'Driven RMS electric field at {freq:.2f} GHz (dB re 1 V / λ₀)')
    save(fig,'fields')

def certificate():
    fig,axs=plt.subplots(1,3,figsize=(9.5,3.),layout='constrained',gridspec_kw={'width_ratios':[1.05,.9,1.08]})
    a,b,c=axs
    fixed=json.loads((DATA/'S1_dual.json').read_text())
    flex=json.loads((DATA/'S1_flex.json').read_text())
    Q=json.loads((DATA/'Q_continuous.json').read_text())
    cap=fixed['cap']
    for name,col,label in [('S1_dual','#315689','20 per tone'),('S1_flex','#9b5b26','80 across tones')]:
        data=read(name+'.csv')
        idx=np.arange(1,len(data)+1)
        colq='mixed_bound' if name=='S1_dual' else 'mixed_free_bound'
        ub=np.minimum.accumulate([float(r[colq]) for r in data])
        lb=np.maximum.accumulate([float(r['relaxed_primal']) for r in data])
        a.fill_between(idx,lb,ub,color=col,alpha=.10)
        a.plot(idx,ub,lw=1.3,color=col,label=label)
        a.plot(idx,lb,lw=1.05,ls='--',color=col)
    a.set(xlim=(1,96),ylim=(40,58),xticks=[1,24,48,72,96])
    title(a,'(a)  Fixed wiring, S1','Iteration','Capped information trace')
    a.legend(frameon=False,loc='upper right')
    a.text(.955,.045,'Solid  upper bound\nDashed  feasible value',ha='right',va='bottom',
           transform=a.transAxes,fontsize=7.1)
    controls=[r for r in read('active.csv') if r['case']=='main']
    x=np.arange(3);rank=[int(r['rank']) for r in controls];odd=[int(r['rOdd']) for r in controls]
    shift=.19
    bars=b.bar(x-shift,rank,width=.34,color=PAL,edgecolor='none',label='Full')
    bp=b.bar(x+shift,odd,width=.32,facecolor='white',edgecolor=PAL,hatch='////',linewidth=.9,
              label='Odd only')
    for i,(rb,ob) in enumerate(zip(bars,bp)):
        for rect in (rb,ob):
            ht=rect.get_height()
            b.text(rect.get_x()+rect.get_width()/2,ht+1.3,str(ht),ha='center',va='bottom',color=PAL[i],fontsize=7.7,fontweight='bold')
    b.set_xticks(x,ARMS);b.set_ylim(0,max(rank)*1.27)
    title(b,'(b)  Delivered schedules',None,'Detected directions')
    b.grid(False,axis='x')
    b.legend(handles=[mpl.patches.Patch(facecolor='#637687',label='Full'),mpl.patches.Patch(facecolor='white',edgecolor='#637687',hatch='////',label='Odd only')],
             frameon=False,loc='upper left',ncol=2,handlelength=1.25,columnspacing=.75)
    bounds=[cap,flex['free_cap'],Q['free_cap']]
    for r,col in zip(controls[1:],PAL[1:]):
        s=np.load(DATA/(r['name']+'_spectrum.npz'))['s']
        n=np.arange(1,min(131,len(s)+1))
        c.semilogy(n,s[n-1],color=col,label=r['name'])
    tones=['#315789','#5f7493','#94adc6']
    c.axvspan(1,bounds[0],color=tones[0],alpha=.075)
    c.axvspan(bounds[0],bounds[-1],color=tones[1],alpha=.14)
    for ix in [0,2]:
        x=bounds[ix]
        c.axvline(x,color=tones[ix],lw=.95,ls=':')
        c.text(x+(2 if ix==2 else -2),4.e3 if ix==0 else 1.5e2,f'{x}',ha='left' if ix==2 else 'right',
                color='#334b67',fontsize=7.5)
    c.axhline(1,color='#364452',ls='--',lw=.8)
    c.text(5,1.4,'1σ',fontsize=7.4)
    c.set(xlim=(1,130),ylim=(3e-3,3e4),xticks=[1,30,60,90,120])
    title(c,'(c)  Crossing the S1 bounds','Material direction','Whitened response')
    c.legend(frameon=False,loc='upper right',handlelength=1.1)
    save(fig,'certificate')
def spectrum():
    fig,axs=plt.subplots(2,2,figsize=(8.3,5.65),layout='constrained')
    controls=[r for r in read('active.csv') if r['case']=='main']
    for j,(key,label) in enumerate([('s','(a)  Full material space'),('s_odd','(b)  Mirror-odd material space')]):
        a=axs[0,j]
        for name,c in zip(ARMS,PAL):
            with np.load(DATA/f'{name}_spectrum.npz') as src:s=src[key]
            a.semilogy(np.arange(1,len(s)+1),s,label=f"{name}     {asrank(s)} detected",color=c)
        a.axhline(1.,ls='--',color='#354450',lw=.8)
        a.set(xlim=(1,175),ylim=(1.e-5,3.e4) if not j else (1.e-12,3.e4))
        title(a,label,'Singular-value index','Whitened response')
        a.legend(frameon=False,loc='upper right',handlelength=1.3)
    data=read('truncation.csv')
    a,b=axs[1]
    for name,c in zip(ARMS,PAL):
        rows=[r for r in data if r['name']==name and r['cut'].isdigit()]
        xx=np.arange(len(rows))
        a.semilogy(xx,[float(r['rel']) for r in rows],'o-',mfc='white',ms=3.9,label=name,color=c)
        b.plot(xx,[int(r['rank']) for r in rows],'o-',mfc='white',ms=3.9,label=name,color=c)
        aim=int([r for r in controls if r['name']==name][0]['rank'])
        b.axhline(aim,color=c,ls='--',lw=.8)
    a.set_xticks(xx,CUTS);b.set_xticks(xx,CUTS)
    title(a,'(c)  Truncation error','Modes per tone','Relative Jacobian error')
    title(b,'(d)  Rank recovery','Modes per tone','Detected directions')
    a.legend(frameon=False,loc='lower left')
    b.text(.98,.04,'Dashed lines   full expansion',ha='right',va='bottom',transform=b.transAxes,fontsize=7.1)
    save(fig,'spectrum')
if __name__=='__main__':
    start=d.clock()
    currents(3.15);panels(3.15);sections(3.15);certificate();spectrum()
    d.dump(DATA/'graphics_cost.json',d.runtime(start))
