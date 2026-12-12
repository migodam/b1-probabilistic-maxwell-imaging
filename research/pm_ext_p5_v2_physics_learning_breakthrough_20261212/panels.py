"""Post-seal figures. Each image keeps its physical array and the common contrast scale."""
import importlib.util
from offline import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize,LogNorm
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.ticker import ScalarFormatter
from matplotlib.patches import Rectangle
f=importlib.util.spec_from_file_location('surface_tools',U/'fresnel/figures.py')
surface=importlib.util.module_from_spec(f)
f.loader.exec_module(surface)
INK,GRAY,TEAL,GOLD=surface.INK,surface.GRAY,surface.GREEN,surface.GOLD
CM=surface.CMAP
OUT=U/'figures'
LABEL=dict(four_cubes='Four blocks',eccentric_core_shell='Eccentric inclusion',hollow_cube='Hollow cube',
        two_cubes='Two blocks',crossed_bars='Crossed bars',graded_shell='Graded shell')
PALETTE={'PM':'#6d8197','C':'#3f7cb0','INIT':'#ab6539','A':'#03816c','CAL':'#824e85','RAW':'#c45132'}
def save(fig,key):
    fig.savefig(OUT/(key+'.png'),dpi=230,facecolor='white')
    fig.savefig(OUT/(key+'.pdf'),dpi=310,facecolor='white')
    plt.close(fig)
def header(fig,code,title,sub,tag):
    fig.text(.053,.962,'PORT–MAXWELL     /     P5-v2       •       '+code,weight='bold',color=TEAL,fontsize=9.6)
    fig.text(.95,.962,tag,color=GRAY,fontsize=10,ha='right')
    fig.text(.053,.901,title,weight='bold',color=INK,fontsize=21)
    fig.text(.053,.86,sub,color=GRAY,fontsize=10)
def mesh(ax,x,showcore,cut):
    # Marching tetrahedra in units of the problem domain. The cut removes the same octant for every method.
    camera=surface.unit(np.array([1.05,-1.3,.94]))
    right=surface.unit(np.cross([0.,0.,1.],camera))
    R=np.stack([right,np.cross(camera,right),camera],axis=1)
    grid=np.indices(x.shape)+.5
    cutmask=(grid[0]>=.52*len(x))&(grid[1]<.53*len(x))&(grid[2]>=.46*len(x))
    face=[];tones=[]
    for th,color in [(.3,[.13,.77,.73]),(2.95,[1.,.51,.13])][:1+int(showcore)]:
        arr=x.copy()
        if cut and th==.3:arr[cutmask]=0.
        tri=surface.triangles(arr,th)/160.
        if not len(tri):continue
        v=tri@R
        n=surface.unit(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]))
        n*=np.where(n[:,2]>=0,1.,-1.)[:,None]
        sun=surface.unit(np.array([-.61,.73,.79]))
        l=.23+.58*np.maximum(n@sun,0)+.2*n[:,2]+.12*v[:,:,2].mean(1)
        spec=np.maximum(n@surface.unit(sun+[0.,0.,1.]),0)**20
        rgb=np.array([.06,.135,.2])+l[:,None]*(np.array(color)-np.array([.06,.135,.2]))+.22*spec[:,None]
        face.append(v);tones.append(np.clip(rgb,0,1))
    if face:
        xyz=np.concatenate(face)
        order=np.argsort(xyz[:,:,2].mean(1))
        rgb=np.concatenate(tones)[order]
        ax.add_collection(PolyCollection(xyz[order,:,:2],facecolors=rgb,edgecolors=rgb,linewidths=.21,rasterized=True))
    ax.set(xlim=(-.73,.73),ylim=(-.73,.73),xticks=[],yticks=[],aspect='equal')
    ax.set_facecolor('#eff5f7')
    for i,lab in enumerate('xyz'):
        corner=np.array([-.55,-.50])
        d=R[i,:2]*.14
        ax.plot(*np.array([corner,corner+d]).T,lw=.95,color=GRAY)
        ax.text(*(corner+1.32*d),lab,ha='center',va='center',color=GRAY,fontsize=7)
    ax.plot([.39,.59],[-.52,-.52],color=GRAY,lw=1.4)
    ax.text(.49,-.48,r'0.25 $\lambda_0$',color=GRAY,fontsize=7,ha='center')
def photo(name,snr,index):
    with np.load(SRC/'vault'/f'{name}.npz') as gt:x=gt['x_fine']
    views=[('Reference',x,None)]
    cols=[('PM full','PM','full'),('C physics','C','fine'),('A, step 6','A','six'),('A, refined','A','fine')]
    for lab,arm,stage in cols:
        if arm=='PM':
            with np.load(SRC/'predictions'/f'{name}_{snr}_pm_one_stage.npz') as z:v=z['x'][1]
        else:
            with np.load(J/'panel'/f'{name}_{snr}_{arm}.npz') as z:v=z[stage+'_material']
        views.append((lab,v,index[name,snr,arm,stage]))
    core=name=='eccentric_core_shell'
    cut=core or name in ('hollow_cube','graded_shell')
    point={'eccentric_core_shell':np.rint(np.argwhere(x>3.9).mean(0)).astype(int) if core else None,
        'four_cubes':[6,17,7],'hollow_cube':[12,12,12],'two_cubes':[7,10,13],
        'crossed_bars':[12,11,15],'graded_shell':[13,12,12]}[name]
    fig,axes=plt.subplots(4,len(views),figsize=(12.6,11.2))
    fig.subplots_adjust(left=.078,bottom=.114,right=.965,top=.796,hspace=.036,wspace=.045)
    sub='Three orthogonal sections, shared contrast range. '
    sub+=('Cutaway at χ = 0.30. Orange marks the χ = 2.95 core.' if core else
        'A common cutaway exposes the internal surface at χ = 0.30.' if cut else 'The isosurface at χ = 0.30 shows all connected and isolated components.')
    header(fig,'VOLUME',LABEL[name],sub,f'{snr} dB    /    24 codes    /    4 fit frequencies')
    for j,(lab,arr,sc) in enumerate(views):
        axes[0,j].set_title(lab,color=TEAL if j==4 else INK,pad=12,weight='bold',fontsize=12)
        for r,axis in enumerate((2,1,0)):
            ax=axes[r,j]
            v=np.take(arr,int(point[axis]*len(arr)//24),axis=axis).T
            ax.imshow(v,cmap=CM,vmin=0.,vmax=5.5,origin='lower',interpolation='nearest')
            if j==0:ax.set_ylabel(('XY','XZ','YZ')[r]+'\n'+'zyx'[r]+f' = {point[axis]}',fontsize=9,color=GRAY,rotation=0,ha='right',va='center',labelpad=7)
            ax.set(xticks=[],yticks=[])
        mesh(axes[3,j],arr,core,cut)
        if j==0:axes[3,j].set_ylabel('3D',fontsize=10,rotation=0,labelpad=17,color=GRAY)
        mid=axes[3,j].get_position().x0+axes[3,j].get_position().width/2
        if sc is not None:
            fig.text(mid,.094,'L2  %.3f     IoU  %.3f'%(float(sc['rel_l2']),float(sc['native_iou'])),fontsize=9.5,color=INK,ha='center')
            fig.text(mid,.075,'H1  %.1fσ     H2  %.1fσ'%(float(sc['h1_sigma']),float(sc['h2_sigma'])),fontsize=9,color=GRAY,ha='center')
        else:fig.text(mid,.086,'24³  •  fine truth',fontsize=10,color=GRAY,ha='center')
    fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),cax=fig.add_axes([.082,.037,.42,.012]),orientation='horizontal')
    fig.text(.53,.038,'χ = εᵣ − 1       /       L2 on 12³ averages, IoU of the displayed material',fontsize=9.2,color=GRAY)
    save(fig,name+'_'+str(snr))
def plot_pareto():
    table=getcsv(E/'summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12.7,6.8))
    fig.subplots_adjust(top=.785,bottom=.206,left=.075,right=.917,wspace=.19)
    header(fig,'COST AND GENERALIZATION','What survives the blind wave test?',
           'Each dot uses one method and stopping point. Color shows the larger normalized holdout error. Lower is better on all three axes.',
           'Six paired objects   •   medians')
    cm=LinearSegmentedColormap.from_list('ratio',['#005352','#00927c','#b5d794','#eab04e','#ce6137','#8f2d31'])
    ratios=[max(float(r['h1_sigma'])/9,float(r['h2_sigma'])/12) for r in table if r['arm'] in ('A','C','INIT','PM','Fisher')]
    norm=LogNorm(min(.5,min(ratios)),max(5,max(ratios)))
    for ax,snr in zip(axes,(70,80)):
        group=[v for v in table if v['snr']==str(snr) and v['arm'] in ('PM','Fisher','C','INIT','A')]
        def coords(r):return [float(r[k]) for k in ('charged_s','rel_l2')]
        axesdata=np.array([coords(v) for v in group])
        ax.set_xscale('log')
        xx=(min(3.,min(axesdata[:,0])*.69),max(axesdata[:,0])*1.52)
        ax.set(xlim=xx,ylim=(0.,max(axesdata[:,1])*1.17))
        ax.add_patch(Rectangle((xx[0],0),80-xx[0],.3,facecolor='#e2f4ec',linewidth=0,zorder=-1))
        ax.axvline(80,ls='--',c='#6f928a',lw=.9)
        ax.axhline(.30,ls='--',c='#6f928a',lw=.9)
        ax.grid(True,lw=.58,alpha=.36,color='#9dafc1')
        ax.set_title(f'{snr} dB',loc='left',fontsize=13,pad=6)
        ax.set_xlabel('Online solve and prediction (seconds, log scale)',labelpad=8)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        for arm in ('PM','Fisher','C','INIT','A'):
            seq=sorted((r for r in group if r['arm']==arm),key=lambda r:coords(r)[0])
            ax.plot(*np.array([coords(r) for r in seq]).T,color=PALETTE.get(arm,'#9088aa'),alpha=.56,lw=1.,zorder=1)
            for r in seq:
                x,v=coords(r)
                c=cm(norm(max(float(r['h1_sigma'])/9.,float(r['h2_sigma'])/12.)))
                shape={'C':'s','A':'o','INIT':'^','PM':'D','Fisher':'X'}[arm]
                ax.scatter([x],[v],s=102,marker=shape,c=[c],edgecolors='white',lw=.9,zorder=3)
        ax.text(.025,.04,'80 s  ·  0.30',fontsize=8.5,color=TEAL,transform=ax.transAxes)
    axes[0].set_ylabel('Relative material error on 12³',labelpad=10)
    cb=fig.colorbar(ScalarMappable(norm,cm),cax=fig.add_axes([.934,.207,.013,.555]),ticks=[.5,1,2,4,8,16])
    cb.ax.yaxis.set_major_formatter(ScalarFormatter())
    cb.ax.set_title('H / limit',fontsize=8,color=GRAY,pad=9)
    cb.outline.set_visible(False)
    fig.legend([Line2D([],[],linestyle='-',color=c,marker=m,lw=1.) for c,m in zip(['#03816c','#ab6539','#3f7cb0','#6d8197','#9088aa'],'o^sDX')],
        ['A   Learned steps','INIT   Learned start','C   Physics only','PM   Historical','Fisher   Historical'],ncol=5,loc='lower center',bbox_to_anchor=(.49,.061),frameon=False)
    fig.text(.075,.026,'H / limit = max(median H1 / 9σ, median H2 / 12σ).   The shaded area sets only the time and material targets.   Connected points share a method.',color=GRAY,fontsize=9)
    save(fig,'pareto')
def plot_front():
    rows=[r for r in getcsv(E/'front.csv') if r['stage']=='fine']
    fig,axs=plt.subplots(1,2,figsize=(12.3,6.3))
    fig.subplots_adjust(top=.755,bottom=.20,left=.08,right=.96,wspace=.25)
    header(fig,'CALIBRATION','Does a new feed change the reconstructed object?',
        'Each line or marker corresponds to one object and SNR. Ideal and de-embedded cases run independently with the same stored weights.',
        '5 + target OFF   /   −20 dB coupling')
    a,b=axs
    data=[r for r in rows if r['arm']=='CAL']
    x=np.arange(len(data))
    for i,(k,lab,c) in enumerate([('margin','Half-bin margin',TEAL),('max_abs','Largest complex error',GOLD)]):
        a.semilogy(x,[float(r[k]) for r in data],marker='o' if i else 's',linestyle='none',ms=6,color=c,label=lab)
    a.set_title('a    Input before rounding',loc='left')
    a.set_xticks(x,[str(i+1) for i in x])
    a.set(xlabel='Paired measurement',ylabel='Absolute wave scale')
    a.legend(frameon=False,loc='center left',bbox_to_anchor=(.003,.245),fontsize=9)
    keys=sorted(k for k in rows[0] if k.startswith('t') and k[1:].isdigit())[1:]
    for arm in ('RAW','CAL'):
        for j,r in enumerate(t for t in rows if t['arm']==arm):
            vals=[float(r[k]) for k in keys]
            b.semilogy(np.arange(1,len(keys)+1),np.maximum(vals,1.e-17),color=PALETTE[arm],lw=1.1 if arm=='RAW' else 2,
                       alpha=.56,marker='.' if arm=='CAL' else '',label=(('Untreated feed' if arm=='RAW' else 'After 5+1') if j==0 else None))
    b.set_title('b    Distance from the ideal trajectory',loc='left')
    b.set(xlabel='Accepted state or retained iterate',ylabel='Relative material difference',ylim=(2e-18,1e3))
    b.legend(loc='center right',frameon=False)
    for ax in axs:
        ax.grid(True,axis='y',lw=.6,color='#dfebee')
        ax.xaxis.labelpad=9
    fig.text(.08,.064,'Margin to the nearest rounding boundary for each component. A zero difference is drawn at the display floor of 10⁻¹⁷.',color=GRAY,fontsize=9.5)
    save(fig,'calibration')
if __name__=='__main__':
    check()
    table={(r['target'],int(r['snr']),r['arm'],r['stage']):r for r in getcsv(E/'scores.csv')}
    for n in TARGETS:
        for s in (70,80):photo(n,s,table)
    plot_pareto();plot_front()
