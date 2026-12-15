"""English vector graphics for blind estimates and initialization controls."""
from plots import *
from matplotlib.backends.backend_pdf import PdfPages
from evaluate import locked
from matplotlib.cm import ScalarMappable
from matplotlib import ticker
def bands(ax,idx,rule,env,methods,metric='rel'):
    axes(ax,True)
    for p,(s,c,key) in enumerate(methods):
        for j,n in enumerate(idx):
            row=one('summary',layout=n,strategy=s,condition=env)
            center,lo,hi=[float(row[metric+t]) for t in ('','_lo','_hi')]
            line=j+.205*(p-(len(methods)-1)*.5)
            ax.plot([lo,hi],[line,line],c=c,lw=1.13,alpha=.9)
            ax.scatter(center,line,color=c,s=21,marker=key,linewidth=.35,edgecolor='white',zorder=4)
    ax.set_yticks(range(len(idx)),idx);ax.set_ylim(len(idx)-.55,-.55)
    ax.set_xlabel(rule);ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
def marks(fig,items,top):
    fig.legend(handles=[Line2D([],[],c=c,lw=1.3,ms=4,marker=m,label=t) for t,c,m in items],
          loc='lower center',ncol=len(items),bbox_to_anchor=(.50,top),columnspacing=1.7)
def blind():
    fig,axs=plt.subplots(2,4,figsize=(9.55,5.3),sharey=True)
    fig.subplots_adjust(wspace=.155,hspace=.48,top=.89,bottom=.09,left=.092,right=.985)
    methods=[('zero',N,'o'),('switched',T,'s')]
    for k,(field,lbl) in enumerate([('rel','Relative L² error'),('IoU','Intersection over union'),('H','H wave error'),('O','O wave error')]):
        for i,env in enumerate(['nominal','offset']):
            ax=axs[i,k];tag(ax,'abcdefgh'[i*4+k],['Nominal','Offsets'][i]+'  /  '+['material','support','3 GHz','3.6 GHz'][k])
            bands(ax,ARMS,lbl,env,methods,field)
    marks(fig,[('Direct from zero',N,'o'),('Residual switch',T,'s')],.944)
    save(fig,'paired')
def init():
    fig=plt.figure(figsize=(8.1,5.15));g=fig.add_gridspec(2,2,width_ratios=[1.,1.16],height_ratios=[1,1])
    fig.subplots_adjust(left=.09,right=.98,wspace=.285,hspace=.5,top=.89,bottom=.096)
    ax=fig.add_subplot(g[:,0]);tag(ax,'a','Nominal  /  ten targets')
    methods=[('zero',V,'^'),('sphere',N,'o'),('continuation',T,'s')]
    bands(ax,LAYOUTS,'Relative L² error', 'nominal',methods)
    marks(fig,[('Zero',V,'^'),('Sphere',N,'o'),('Frequency continuation',T,'s')],.945)
    ax=fig.add_subplot(g[0,1]);tag(ax,'b','Sphere rank and final error');axes(ax)
    for p,(s,c,m) in enumerate(methods):
        for n in LAYOUTS:
            r=one('metrics',solver='RWG',layout=n,schedule='plan',background='sphere',assembly='known')
            y=one('summary',layout=n,strategy=s,condition='nominal')
            ax.scatter(float(r['rank'])+.36*(p-1),float(y['rel']),s=21,c=c,marker=m,linewidth=.4,edgecolor='white',zorder=3)
    ax.set_xlabel('Detectable directions');ax.set_ylabel('Relative L² error')
    ax=fig.add_subplot(g[1,1]);tag(ax,'c','Spearman correlation across eight layouts');axes(ax,True)
    for i,feat in enumerate(('rank','odd','D','E27')):
        for p,(s,c,m) in enumerate(methods):
            row=one('correlation',strategy=s,feature=feat,layouts=8)
            line=i+.20*(p-1)
            ax.plot([float(row['lo']),float(row['hi'])],[line]*2,c=c,lw=1.)
            ax.scatter(float(row['rho']),line,s=20,c=c,marker=m,zorder=4)
    ax.set_yticks(range(4),['Rank','Odd','D','E₂₇']);ax.set_ylim(3.5,-.5)
    ax.axvline(0,c=gray,lw=.8,ls='--');ax.set_xlim(-1.05,1.05);ax.set_xlabel('Correlation with relative L² error')
    save(fig,'initialization')
def vpd():
    fig,axs=plt.subplots(2,2,figsize=(7.85,4.7),sharex=True,sharey='row')
    fig.subplots_adjust(wspace=.14,hspace=.26,top=.885,bottom=.11,left=.10,right=.99)
    for j,n in enumerate(['R3','G3']):
        ax=axs[0,j];tag(ax,'ab'[j],n+'  /  material error');axes(ax)
        for k,(s,c,m) in enumerate([('zero',V,'^'),('sphere',N,'o'),('restart',O,'D'),('VPD',T,'s')]):
            a=sorted(subset('per_target',condition='nominal',layout=n,strategy=s),key=lambda r:int(r['target']))
            ax.scatter(np.arange(1,11)+.13*(k-1.5),[float(t['rel']) for t in a],s=20,c=c,marker=m,linewidth=.25,edgecolor='white',zorder=4)
        if j==0:ax.set_ylabel('Relative L² error')
        ax=axs[1,j];tag(ax,'cd'[j],n+'  /  first-order direction');axes(ax)
        for k,(dd,c) in enumerate([(0.,V),(4.,T)]):
            a=sorted(subset('directions',layout=n,delta=dd),key=lambda r:int(r['target']))
            ax.bar(np.arange(1,11)+.17*(2*k-1),[float(t['cosine']) for t in a],width=.33,color=c)
        if j==0:ax.set_ylabel('Directional cosine')
        ax.axhline(0,c=D,lw=.62);ax.set_xlabel('Target');ax.set_xticks(np.arange(1,11))
    marks(fig,[('Zero',V,'^'),('Sphere',N,'o'),('Restart',O,'D'),('Damping from zero',T,'s')],.944)
    save(fig,'damping')
cmap=LinearSegmentedColormap.from_list('paper',['#F2F6F9','#BBDDD5',T,N,O,V])
norm=Normalize(0,4)
def volume(ax,a):
    v=np.deg2rad([34,27]);t,p=v
    U=np.array([[np.cos(t),-np.sin(t),0],[np.sin(t)*np.sin(p),np.cos(t)*np.sin(p),np.cos(p)]])
    near=np.cross(*U);data=[];h=a.shape[0]
    q=a>=.30
    for x in np.argwhere(q):
        for k in range(3):
            l=int(near[k]>0);sgn=2*l-1
            y=x.copy();y[k]+=sgn
            if 0<=y[k]<h and q[tuple(y)]:continue
            b=np.delete(np.eye(3),k,0);z=x+np.eye(3)[k]*l
            side=np.array([z,z+b[0],z+b[0]+b[1],z+b[1]])/h-.5
            col=np.array(cmap(norm(a[tuple(x)])))[:3]*(.74+.26*abs(near[k]))
            data.append((side.mean(0)@near,side@U.T,col))
    data.sort(key=lambda z:z[0])
    if data:ax.add_collection(PolyCollection([d[1] for d in data],facecolors=[d[2] for d in data],edgecolors='face',lw=.14))
    ax.set(xlim=(-.67,.67),ylim=(-.67,.67),aspect='equal');ax.axis('off')
def materials():
    locked()
    t=np.load(WORK/'truth/inputs.npz')['x']
    ref=np.load(WORK/'held/reference.npz')['projection']
    with PdfPages(FIG/'materials.pdf',metadata={'Title':'Ten dielectric targets | common views'}) as doc:
        for j,x in enumerate(t):
            fig,axs=plt.subplots(4,8,figsize=(8.5,4.97))
            fig.subplots_adjust(left=.063,right=.997,wspace=.095,hspace=.09,bottom=.15,top=.832)
            q=[('Truth',x,None),('Projection',ref[j],float(one('targets',target=j+1)['floor']))]
            for n,s,tit in [('S1','zero','S1'),('R1','zero','R1'),('S2','zero','S2'),('S2*','zero','S2*'),('G3','zero','G3 · zero'),('G3','sphere','G3 · sphere')]:
                row=one('results',layout=n,assembly=0,target=j+1,strategy=s)
                q.append((tit,np.load(WORK/row['path'])['x'].reshape((8,)*3),float(row['rel'])))
            for k,(title,a,metric) in enumerate(q):
                axs[0,k].set_title(title+'\n'+(f'{metric:.3f}' if metric is not None else '—'),color=N,pad=4,fontsize=8.2)
                for i,axis in enumerate([2,1,0]):
                    ax=axs[i,k];h=a.shape[0]
                    ax.pcolormesh(np.take(a,h//2,axis=axis).T,cmap=cmap,norm=norm,rasterized=False)
                    ax.set(xlim=(0,h),ylim=(0,h),aspect='equal');ax.axis('off')
                volume(axs[3,k],a)
            for i,name in enumerate(['XY','XZ','YZ','3D']):
                axs[i,0].text(-.14,.50,name,transform=axs[i,0].transAxes,va='center',ha='right',color=gray,weight='bold')
            fig.text(.03,.96,f'Target {j+1:02}   /   '+one('targets',target=j+1)['shape'].capitalize(),color=N,weight='bold',fontsize=11)
            fig.text(.98,.96,'Nominal hardware    •    Relative L² error',color=gray,ha='right')
            bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.09,.07,.28,.022]),orientation='horizontal',ticks=range(5))
            bar.solids.set_rasterized(False)
            fig.text(.39,.074,'Contrast χ',ha='left');fig.text(.985,.074,'Central sections    •    Volume shown for χ ≥ 0.30',ha='right',color=gray)
            doc.savefig(fig)
            if j==0:fig.savefig(FIG/'sections.svg')
            plt.close(fig)
if __name__=='__main__':
    for name in sys.argv[1:] or ['blind','init','vpd','materials']:globals()[name]()
