"""All graphics use small released evidence arrays. No online packets or physical labels."""
from pathlib import Path
import sys,json,csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import plots as p
from plots import plt,np,INK,BLUE,RUST,TEAL,VIOLET,GREY,CLOUD,GOLD,read,data,sub,save,title
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
p.FIG=HERE/'figures'
p.FIG.mkdir(exist_ok=True)
E=HERE/'evidence'
cmap=LinearSegmentedColormap.from_list('contrast',['#f9fbfd','#bedaed','#488eac','#0a5866','#012d36'])
colors=dict(Bare='#737c89',DBIM=RUST,Fisher='#e49a63',CIE=VIOLET,Port=BLUE,Soft='#8d6a19',
    SoftPort=TEAL,PortLM='#3692ba',Sweep='#827478',SweepPort='#665881',Wide='#528193',WidePort='#0c5160',Linear=VIOLET,Direct=INK)
order=['DBIM','Fisher','CIE','Sweep','Bare','Port','Soft','SoftPort','PortLM','SweepPort']
def null():
    u,v=[np.array(json.loads(r['profile'])) for r in read(E/'null_certificate.csv')]
    f=plt.figure(figsize=(9.2,5.8))
    gs=f.add_gridspec(2,3,height_ratios=[1,.87],width_ratios=[1,1,1.17],hspace=.6,wspace=.39)
    axs=[f.add_subplot(gs[0,j]) for j in range(3)]
    for j,s in enumerate([1,-1]):
        a=axs[j];z=11*np.maximum(s*np.outer(v,u),0.)
        im=a.imshow(z,origin='lower',aspect='auto',interpolation='none',extent=[-.5,.5,-.5,.5],cmap=cmap,vmin=0,vmax=11)
        a.set_xticks([-.5,0,.5]);a.set_yticks([-.5,0,.5])
        a.set_xlabel('x / box length')
        if not j:a.set_ylabel('z / box length')
        title(a,['a    Material A','b    Material B'][j]+r'   ·   $y=0$')
    c=axs[1].inset_axes([1.05,0,.06,1])
    cb=f.colorbar(im,cax=c,ticks=[0,5,8,11]);cb.ax.set_title(r"$\chi'$",pad=5)
    a=axs[2]
    vals=np.array([float(r['joint_lower']) for r in sub(read(E/'null_replay.csv'),modes=114)])
    title(a,'c    Worst-case error floor')
    a.bar([0,1,2],vals,width=.62,color=[BLUE,TEAL,INK])
    a.axhline(.5,color=RUST,ls='--',lw=1)
    for x,y in enumerate(vals):a.text(x,y+.03,f'{y:.3f}',ha='center',fontsize=8)
    a.text(1,.46,'0.50',ha='center',va='top',color=RUST,fontsize=8,bbox=dict(fc='white',ec='none',pad=1.5))
    a.set_ylim(0,.84);a.set_xticks(range(3),['24³','32³','Exact']);a.set_yticks([0,.25,.5,.75]);a.grid(axis='y')
    a= f.add_subplot(gs[1,:2]);title(a,'d    First two harmonics outside the measured subspace')
    for w,L,m,k,lab,c in [(u,1.,10,11,'x profile',BLUE),(v,.94,8,9,'z profile',RUST)]:
        i=np.arange(1,16,2);n=len(w)
        q=.5+.7/L*((np.arange(n)+.5)/n-.5)
        en=abs(np.cos(np.outer(np.pi*i,q))@w*np.sinc(i*.7/(2*L*n))/n)
        a.plot(i,en,'o-' if k==11 else 's--',color=c,label=lab,ms=4)
        a.axvline(k,ls=':',lw=.9,color=c)
    a.set_xticks(i);a.set_xlabel('Odd spatial order');a.set_ylabel('Absolute moment')
    a.grid(axis='y');a.set_ylim(-.02,max(.4,a.get_ylim()[1]+.035))
    a.legend(loc='upper left',ncols=1,handlelength=2)
    a=f.add_subplot(gs[1,2])
    title(a,'e    Classifier error at 16 ports')
    t=sub(read(E/'parity.csv'),dimension=576,sector='2_7',band='train')[0]
    val=[.5,.5,float(t['probability'])]
    a.bar([0,1,2],val,color=[GREY,BLUE,TEAL],width=.62)
    a.set_xticks(range(3),['114','563','576'])
    a.set_ylim(0,.62);a.set_yticks([0,.25,.5]);a.set_xlabel('Number of modes')
    a.grid(axis='y')
    for x,y in enumerate(val):a.text(x,y+.025,f'{y:.1%}',ha='center',fontsize=8)
    save(f,'invisible')
ROOT=HERE.parents[2]/'.artifacts'/HERE.parent.name/'resonance'

def iso(a,x):
    from skimage.measure import marching_cubes
    from matplotlib.collections import PolyCollection
    n=len(x)
    a.set_axis_off()
    a.set_aspect('equal')
    a.set_xlim(-.78,.78);a.set_ylim(-.77,.77)
    e=np.array([.38,-.77,.51])
    e=e/np.linalg.norm(e)
    u=np.cross([0,0,1.],e);u/=np.linalg.norm(u)
    w=np.cross(e,u)
    table=np.stack((u,w,e)).T
    for i in range(3):
        for j,k in ((0,0),(0,1),(1,0),(1,1)):
            p=(np.roll(np.array([[0.,j,k],[1.,j,k]]),i,axis=1)-.5)@table
            a.plot(p[:,0],p[:,1],color='#a3b6c4',lw=.5,zorder=-2)
    if np.max(x)<.30:return
    v,f,_,_=marching_cubes(np.pad(x.astype(np.float32),1),level=.30,allow_degenerate=False)
    q=((v-.5)/n-.5)@table
    tri=q[f]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-9)
    normal*=np.where(normal[:,2]>0,1.,-1.)[:,None]
    shade=np.clip(normal@np.array([-.48,.75,.52]),0.,1.)
    col=np.array([.055,.22,.30])+shade[:,None]*[.58,.61,.51]+normal[:,2:3]*[.05,.06,.03]
    ix=np.argsort(tri[:,:,2].mean(axis=1))
    surface=PolyCollection(tri[ix,:,:2],facecolors=col[ix],edgecolors='none',linewidths=0,
                        rasterized=True,antialiased=False)
    a.add_collection(surface)
def example(tgt,rep=False):
    batch,cohort=('confirm','challenge') if rep else ('blind','fresh')
    sys.path.insert(0,str(ROOT.parent/'synthetic/deps'))
    scores=sub(read(E/(batch+'.csv')),target=tgt,reference=32)
    with np.load(ROOT/cohort/'offline'/(tgt+'.npz')) as z:
        truth=z['xs32'].reshape(32,32,32)
    names=['Reference','CIE','Port','Soft','SoftPort'] if rep else ['Reference','DBIM','CIE','Port','SoftPort']
    f=plt.figure(figsize=(9.7,8.26))
    gs=f.add_gridspec(5,5,width_ratios=[1]*5,height_ratios=[1,1,1,1.13,.045],wspace=.1,hspace=.12)
    for j,m in enumerate(names):
        if j==0:vol=truth
        else:
            r=sub(scores,method=m)[0]
            with np.load(ROOT/batch/'fits'/(tgt+'_'+m+'.npz')) as z:
                vol=z['x'].reshape((int(r['mesh']),)*3)
        n=len(vol)
        for i,label in enumerate(['yz','xz','xy']):
            a=f.add_subplot(gs[i,j])
            im=a.imshow(np.take(vol,n//2,axis=i).T,origin='lower',interpolation='none',vmin=0,vmax=12,cmap=cmap)
            a.set_xticks([]);a.set_yticks([])
            for spine in a.spines.values():
                spine.set_visible(True);spine.set_edgecolor('#cddde5')
            if i==0:
                a.set_title(m+'   ·   '+str(n)+'³',fontsize=9.5,color=INK if j==0 else colors[m],pad=8,loc='center')
            if j==0:a.set_ylabel(label+' plane',fontsize=9)
        a=f.add_subplot(gs[3,j]);iso(a,vol)
        if j==0:cap='Rel. error   /   IoU'
        else:cap=f"{float(r['fine_rel']):.3f}   /   {float(r['fine_iou']):.3f}"
        a.text(.5,-.06,cap,transform=a.transAxes,ha='center',fontsize=8.8)
    c=f.add_subplot(gs[4,1:4])
    pos=c.get_position();c.set_position([pos.x0,pos.y0-.03,pos.width,pos.height])
    cb=f.colorbar(im,cax=c,orientation='horizontal',ticks=[0,3,6,9,12])
    cb.set_label(r"Real contrast $\chi'$     ·     surface level 0.30")
    save(f,('confirm_' if rep else 'planes_')+tgt)
def challenge():
    example('t08',True)
def paired():
    rows=sub(read(E/'blind.csv'),reference=32)
    keys=['fine_rel','fine_iou','H1','H2']
    f=plt.figure(figsize=(10.7,5.8))
    gs=f.add_gridspec(2,3,width_ratios=[1.26,1,1],wspace=.34,hspace=.54)
    a=f.add_subplot(gs[:,0])
    y=np.arange(10)
    m=np.array([[int(r['pass_fine']) for r in sub(rows,method=method)] for method in order])
    a.imshow(m,interpolation='none',aspect='auto',cmap=mpl.colors.ListedColormap(['#f3dbcc','#007562']),vmin=0,vmax=1)
    a.set_xticks(np.arange(12),[str(j) for j in range(1,13)])
    a.set_yticks(y,order)
    a.set_xticks(np.arange(-.5,12,1),minor=True)
    a.set_yticks(np.arange(-.5,10,1),minor=True)
    a.grid(which='minor',color='white',lw=1.6);a.tick_params(which='both',length=0)
    for i in y:
        a.text(11.85,i,str(m[i].sum()),va='center',ha='left',color=colors[order[i]],fontweight='bold')
    for i in y:a.get_yticklabels()[i].set_color(colors[order[i]])
    title(a,'a    Joint gate on unseen shapes')
    a.set_xlabel('Specimen number   ·   32³ reference',labelpad=8)
    for i,(k,name) in enumerate(zip(keys,['b    Relative material error','c    Volume IoU','d    H1    ·    unseen probes','e    H2    ·    held frequency'])):
        a=f.add_subplot(gs[i//2,i%2+1])
        chosen=['DBIM','CIE','Bare','SoftPort']
        points=np.stack([data(sub(rows,method=q),k) for q in chosen])
        for j in range(points.shape[1]):a.plot(np.arange(4),points[:,j],color='#adbbc6',lw=.63,alpha=.85,zorder=1)
        for j,q in enumerate(chosen):
            a.scatter([j]*12,points[j],s=18,color=colors[q],edgecolor='white',lw=.36,zorder=3)
            a.hlines(np.median(points[j]),j-.19,j+.19,color=INK,lw=1.8,zorder=4)
        a.axhline(.5 if i<2 else .3,lw=1.,ls='--',color=RUST)
        a.set_xticks(range(4),chosen,fontsize=7.8)
        a.set_xlim(-.4,3.48)
        if i>=2:a.set_yscale('log');a.set_ylim(9e-5,3)
        else:a.set_ylim(-.03,1.32 if i==0 else 1.01)
        a.grid(axis='y')
        title(a,name)
    save(f,'paired')
def paths():
    colors2=['DBIM','CIE','Bare','Port','Soft','SoftPort']
    cells=['t07','t05','t01']
    labels=['a    Eccentric shell','b    Vented cube','c    Coupled spheres']
    rs=read(E/'blind_trace.csv')
    f,axes=plt.subplots(2,3,figsize=(10,5.24),gridspec_kw={'hspace':.39,'wspace':.18})
    for j,t in enumerate(cells):
        for k,method in enumerate(colors2):
            t0=sub(rs,target=t,method=method);best=data(t0,'best')
            for i,x in enumerate([data(t0,'index')+1,data(t0,'sec')]):
                a=axes[i,j];c=colors[method]
                style=['-','-','--','-','-.','-'][k]
                a.step(x,best,where='post',lw=1.45,color=c,label=method,ls=style)
                a.scatter(x[-1],best[-1],s=11,marker='o',facecolor='white',edgecolor=c,zorder=6)
                a.set_yscale('log');a.set_ylim(.0025,1.7)
                a.set_xlim(0,470 if not i else 12);a.grid(axis='y')
                a.set_xlabel('Physical audits' if not i else 'Elapsed time (s)')
                if not j:a.set_ylabel('Best data residual')
                else:a.set_yticklabels([])
        title(axes[0,j],labels[j]+'   /   '+t)
    handles,names=axes[0,0].get_legend_handles_labels()
    f.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,1.05),ncol=6)
    save(f,'trajectory')
if __name__=='__main__':
    cmds=sys.argv[1:] or ['null','paired','paths','t05','t03','challenge']
    for k in cmds:example(k) if k.startswith('t0') else globals()[k]()

