"""Publication plots. Calls require completed timing, forecasts and offline scores."""
from invert import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.titleweight':'bold',
                     'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#87919b','text.color':'#11233d',
                     'axes.labelcolor':'#11233d','xtick.color':'#35475a','ytick.color':'#35475a',
                     'savefig.facecolor':'white','pdf.fonttype':42,'font.family':'DejaVu Sans'})
TITLES = ('Four cubes','Eccentric core–shell','Hollow cube','Two cubes','Crossed bars','Graded shell',
          'Core–shell  ·  high contrast','Hollow cube  ·  high contrast')
SLICE = [(17,17,17),(13,11,13),(12,11,12),(7,9,13),(10,10,15),(13,11,12),(13,11,13),(12,11,12)]
COLORS = ['#283A50','#4383c6','#b34328','#39a997','#92327b']
STYLES = ['-','--','-','--','-']
MARKERS = ['o','s','^','D','v']
CM = LinearSegmentedColormap.from_list('contrast',['#f1f3f4','#accecf','#529ca8','#176888','#183963','#37204d'])
DIVERGING = LinearSegmentedColormap.from_list('change',['#8a2747','#e8a79c','#faf9f7','#a2d4c3','#11635e'])

def rows(source,name):
    with (source/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def save(fig,path,pdf=False):
    fig.savefig(path.with_suffix('.png'),dpi=190,bbox_inches='tight',pad_inches=.08)
    if pdf:
        fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def volume(ax,x):
    support = x>=.30
    n = x.shape[0]
    faces,colors=[],[]
    for i in range(3):
        for k in (-1,1):
            adj=np.roll(support,-k,axis=i)
            ix=[slice(None)]*3
            ix[i]=0 if k<0 else -1
            adj[tuple(ix)]=False
            base=np.argwhere(support&~adj).astype(float)
            base[:,i]+=int(k>0)
            u,v=np.delete(np.eye(3),i,0)
            faces.extend(np.stack((base,base+u,base+u+v,base+v),axis=1))
            colors.extend([['#2f6278','#5296a0','#91c9c5'][i]]*len(base))
    if faces:
        poly=Poly3DCollection(faces,facecolors=colors,edgecolors='#eef2f3',linewidths=.13)
        ax.add_collection3d(poly)
    else:
        ax.text2D(.5,.52,'Empty',ha='center',transform=ax.transAxes,color='#657388')
    for i in range(3):
        for a in (0,n):
            for b in (0,n):
                p=np.insert([a,b],i,0)
                q=np.insert([a,b],i,n)
                ax.plot(*np.array([p,q]).T,color='#b7c1cb',lw=.45,zorder=0)
    ax.set(xlim=(0,n),ylim=(0,n),zlim=(0,n))
    ax.set_box_aspect((1,1,1),zoom=1.14)
    ax.view_init(elev=23,azim=-55)
    ax.set_proj_type('ortho')
    ax.set_axis_off()

def sections(path,index,vols,readout,caption):
    fig=plt.figure(figsize=(12.6,8.5))
    grid=fig.add_gridspec(4,6,left=.085,right=.98,top=.866,bottom=.08,hspace=.06,wspace=.068,
                          height_ratios=[1,1,1,1.08])
    sp=SLICE[index]
    maxval=5 if index<6 else 10
    for j,(title,x) in enumerate(zip(['Reference',*METHODS],vols)):
        y=x if j==0 else np.repeat(np.repeat(np.repeat(x,2,axis=0),2,axis=1),2,axis=2)
        for line,axis in enumerate([2,1,0]):
            ax=fig.add_subplot(grid[line,j])
            im=ax.imshow(np.take(y,sp[axis],axis=axis).T,origin='lower',
                         extent=(-.625,.625,-.625,.625),interpolation='nearest',
                         cmap=CM,vmin=0,vmax=maxval)
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if line==0:
                ax.set_title(title,pad=9,fontsize=10)
            if j==0:
                z=(sp[axis]+.5-12)*1.25/24
                ax.set_ylabel(f"{['xy','xz','yz'][line]} plane\n{'xyz'[axis]} = {z:+.3f}",labelpad=8)
        ax=fig.add_subplot(grid[3,j],projection='3d')
        volume(ax,x)
        if j==0:
            ax.text2D(-.12,.5,'Volume',va='center',rotation=90,transform=ax.transAxes)
        ax.text2D(.5,-.075,('IoU at 0.30' if not j else f"IoU {float(readout[j-1]['iou_30']):.3f}"),
                  ha='center',transform=ax.transAxes,fontsize=9)
    fig.text(.09,.958,TITLES[index],fontsize=15,weight='bold',ha='left')
    fig.text(.09,.922,caption+'   |   Side length 1.25 wavelengths at 3 GHz',fontsize=9,ha='left')
    cax=fig.add_axes([.765,.945,.197,.014])
    cb=fig.colorbar(im,cax=cax,orientation='horizontal',extend='max' if maxval==5 else 'neither')
    cb.ax.set_title('Real contrast',fontsize=9,loc='left',pad=4)
    save(fig,path)

def effects(output):
    source=rows(output,'comparisons')
    fig,axes=plt.subplots(2,3,figsize=(11.5,7.45),constrained_layout=False)
    fig.subplots_adjust(left=.215,right=.98,top=.858,bottom=.13,wspace=.135,hspace=.39)
    for i,base in enumerate(('CIE-I','Cayley')):
        for j,p in enumerate(('wall','cpu5','step4')):
            ax=axes[i,j]
            table={r['target']:r for r in source if r['panel']==p and r['base']==base}
            keys=['d_rel_l2','d_iou_30','d_h1_contrast_relative','d_h2_contrast_relative']
            v=np.array([[float(table[t][k]) for k in keys] for t in CASES])
            v*=np.array([-100,100,-100,-100])
            im=ax.imshow(v,cmap=DIVERGING,vmin=-4,vmax=4,aspect='auto')
            for a,b in np.ndindex(v.shape):
                s=v[a,b]
                label=f'{s:+.2f}' if abs(s)>.005 else '0.00'
                ax.text(b,a,label,ha='center',va='center',fontsize=8.2,
                        color='white' if abs(s)>3 else '#17293b')
            ax.axhline(5.5,lw=1.3,color='#2a4059')
            ax.set_xticks(range(4),['Material','IoU','H1','H2'])
            ax.set_yticks(range(8),TITLES if j==0 else ['']*8)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(('PS-CIE' if i==0 else 'Port-Cayley')+'  ·  '+['12 s wall','5 s CPU','step 4'][j])
    fig.text(.018,.944,'Gain from the matched reference',fontsize=15,weight='bold')
    fig.text(.018,.905,'Against the same open-circuit algorithm. Positive values improve the metric. The last two rows are paired stress conditions.')
    cb=fig.colorbar(im,cax=fig.add_axes([.364,.062,.45,.017]),orientation='horizontal',extend='both')
    cb.set_label('Percentage points')
    save(fig,output/'figures'/'gains',True)

def convergence(output):
    data=rows(output,'cpu_trajectory')
    fig,axes=plt.subplots(2,4,figsize=(13.1,6.4))
    fig.subplots_adjust(top=.82,left=.058,right=.99,bottom=.128,wspace=.26,hspace=.38)
    for i,(t,ax) in enumerate(zip(CASES,axes.ravel())):
        for l,m in enumerate(METHODS):
            line=[r for r in data if r['target']==t and r['method']==m]
            a=np.array([float(r['k']) for r in line])
            b=np.array([float(r['rel_l2']) for r in line])
            sel=next(k for k,r in enumerate(line) if r['selected']=='1')
            ax.plot(a,b,color=COLORS[l],linestyle=STYLES[l],marker=MARKERS[l],
                    markersize=3.5,linewidth=1.35,markerfacecolor='white')
            ax.scatter(a[sel],b[sel],color=COLORS[l],marker=MARKERS[l],s=32,zorder=5,edgecolor='white',linewidth=.5)
        ax.set_title(TITLES[i],fontsize=9.8)
        ax.grid(color='#d0d9dd',alpha=.6,lw=.55)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5,integer=True))
        if i%4==0:
            ax.set_ylabel('Relative material error')
        if i>=4:
            ax.set_xlabel('Proposal number')
    fig.text(.04,.945,'Material error by inverse iteration',fontsize=15,weight='bold')
    fig.text(.04,.891,'Filled marks show the eligible 5 s CPU selections. Open marks include rejected or late proposals.',fontsize=9)
    handles=[Line2D([0],[0],color=c,ls=ls,marker=m,label=name,markersize=4)
             for name,c,ls,m in zip(METHODS,COLORS,STYLES,MARKERS)]
    fig.legend(handles=handles,ncol=5,loc='upper right',frameon=False,bbox_to_anchor=(.99,.937))
    save(fig,output/'figures'/'convergence',True)


def accepted(output):
    data=rows(output,'trajectory')
    fig,axes=plt.subplots(2,4,figsize=(13.1,6.5))
    fig.subplots_adjust(top=.815,left=.066,right=.99,bottom=.12,wspace=.28,hspace=.47)
    for i,(t,ax) in enumerate(zip(CASES,axes.ravel())):
        ax.axvspan(12,1000.,color='#edf1f4',lw=0)
        ax.axvline(12,ls=':',lw=1.1,color='#6c7381')
        xmax=14.
        for l,m in enumerate(METHODS):
            a=[r for r in data if r['target']==t and r['method']==m and r.get('audit_objective')]
            valid=[r for r in a if r['audit_eligible']=='True']
            tv=np.array([float(r['audit_seconds']) for r in valid])
            obj=np.array([float(r['audit_objective']) for r in valid])
            best=np.minimum.accumulate(obj/obj[0])
            ax.step(np.r_[tv,12],np.r_[best,best[-1]],where='post',color=COLORS[l],
                    linestyle=STYLES[l],lw=1.45)
            ax.scatter(tv,best,color=COLORS[l],s=22,marker=MARKERS[l],zorder=5)
            for r in a:
                if r['audit_eligible']!='True':
                    seconds=float(r['audit_seconds'])
                    val=float(r['audit_objective'])/obj[0]
                    xmax=max(xmax,seconds+.6)
                    ax.scatter([seconds],[val],s=20,marker=MARKERS[l],zorder=4,
                               facecolor='none',edgecolor=COLORS[l],linewidth=1.2)
        ax.set_yscale('log')
        ax.set_xlim(0,xmax)
        ax.set_xticks([0,4,8,12]+([16] if xmax>16.5 else []))
        ax.set_title(TITLES[i],fontsize=9.8)
        ax.grid(color='#d0d9dd',alpha=.6,lw=.55)
        if i%4==0:
            ax.set_ylabel('Relative training objective')
        if i>=4:
            ax.set_xlabel('Elapsed time (s)')
    fig.text(.04,.945,'Full-wave training checks under the 12 s limit',fontsize=15,weight='bold')
    fig.text(.04,.893,'Lines show the best eligible objective. Open marks show late trials, excluded from selection.',fontsize=9)
    handles=[Line2D([0],[0],color=c,ls=ls,marker=m,label=name,markersize=4)
             for name,c,ls,m in zip(METHODS,COLORS,STYLES,MARKERS)]
    fig.legend(handles=handles,ncol=5,loc='upper right',frameon=False,bbox_to_anchor=(.99,.945))
    save(fig,output/'figures'/'training_wall',True)

def main(root,output):
    out=root/'synthetic'
    for name in ['sealed','sealed_cpu5','sealed_step4']:
        assert json.loads((out/(name+'.json')).read_text())['complete']
    folder=output/'figures'
    folder.mkdir(exist_ok=True)
    effects(output)
    accepted(output)
    convergence(output)
    for label,store,filename,caption in [('wall','predictions','scores','12 s wall budget'),
                                         ('cpu5','cpu5','cpu5','5 s CPU budget'),
                                         ('step4','step4','step4','Fourth proposal before selection')]:
        table=rows(output,filename)
        for i,t in enumerate(CASES):
            if label=='step4' and i<6:
                continue
            with np.load(root/'acquisition'/'vault'/(t+'.npz')) as truth:
                vols=[truth['x_fine']]
            stats=[]
            for m in METHODS:
                with np.load(out/store/(t+'_'+m+'.npz')) as pred:
                    vols.append(pred['x'])
                stats.append(next(r for r in table if r['target']==t and r['method']==m))
            sections(folder/f'{label}_{t}',i,vols,stats,caption)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    main(a.root,a.output)
