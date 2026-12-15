"""Scientific plots from the saved arrays. No target-dependent selection of designs."""
from common_b import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon,Rectangle
from scipy.spatial import ConvexHull
ink='#142f45';teal='#007c72';blue='#3269a6';rust='#bc501d';muted='#597083';gold='#a57309';gray='#c8d1d9';purple='#765490'
mpl.rcParams.update({'font.size':11.5,'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'path',
    'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bccbd1',
    'axes.axisbelow':True,'grid.color':'#dce5eb','grid.linewidth':.7,'legend.frameon':False,'legend.fontsize':10.2,'lines.solid_capstyle':'round'})
FIG=Path(os.environ.get('PB_FIG',HERE/'figures'));FIG.mkdir(exist_ok=True,parents=True)
def finish(fig,key,title,note=''):
    fig.text(.065,.957,title,fontsize=18,weight='bold',va='top')
    if note:fig.text(.065,.033,note,fontsize=10,color=muted)
    fig.savefig(FIG/(key+'.svg'),facecolor='white',metadata={'Date':None})
    fig.savefig(FIG/(key+'.pdf'),facecolor='white')
    if os.getenv('PB_PREVIEW'):
        fig.savefig(SCR/(key+'.png'),dpi=87)
    plt.close(fig)
def fig2(w=13.6,ht=6.2):
    fig,ax=plt.subplots(1,2,figsize=(w,ht));fig.subplots_adjust(left=.085,right=.968,top=.763,bottom=.181,wspace=.266)
    return fig,ax
def panel(a,label,grid='both'):
    a.set_title(label,loc='left',fontsize=13,weight='bold',pad=16,color=ink)
    a.grid(True,axis=grid)
def pareto(vals):
    return [i for i,(x,y) in enumerate(vals) if not any(a>=x and b>=y and (a>x or b>y) for a,b in vals)]
def design():
    fig,axes=fig2()
    stats=[]
    for j,(a,rows) in enumerate(zip(axes,[csvread(OUT/'pool.csv'),csvread(OUT/'balanced.csv')])):
        panel(a,['a   876 edges   /   128 draws + 3 references','b   1,968 edges   /   17 matched designs'][j])
        a.set_xlabel('Material log det (I + M)',labelpad=9);a.set_ylabel('Smallest singular value on 27 modes',labelpad=7)
        ok=[r for r in rows if j or float(r['margin'])>0]
        vals=np.asarray([(float(r['D']),float(r['E'])) for r in ok])
        q=sorted(pareto(vals),key=lambda i:vals[i,0])
        if not j:
            fail=[r for r in rows if float(r['margin'])<=0]
            a.scatter([float(r['D']) for r in fail],[float(r['E']) for r in fail],color=gray,marker='x',s=25,linewidth=1,zorder=2)
        xy=vals[q]
        a.plot(xy[:,0],xy[:,1],c=teal,ls='--',lw=1.5,zorder=2)
        for k,(r,v0) in enumerate(zip(ok,vals)):
            name=r['id'];c={'G':blue,'R':gold,'M':purple,'L':purple}.get(name[0],ink)
            a.scatter(*v0,color=c,marker='o' if name not in ('S2','S1','Flat') else 's',s=(62 if j else 36),
                edgecolor='white',lw=.6,zorder=4)
            if k in q:
                a.scatter(*v0,edgecolor=teal,facecolor='none',s=135 if j else 99,lw=1.45,zorder=3)
                stats.append(dict(stage=('balanced' if j else 'coarse'),id=name,D=v0[0],E=v0[1]))
        if not j:
            a.set(xlim=(135,501),ylim=(-.52,max(float(r['E']) for r in rows)+1.1))
            a.legend(handles=[Line2D([],[],color=c,marker=m,linestyle='',label=l) for c,m,l in
                [(ink,'s','S1, S2, flat S2'),(gold,'o','Tilt and height'),(blue,'o','Independent shifts'),(purple,'o','Uses S2 geometry'),('#9badbb','x','Outside coarse hull')]],loc='upper left',ncol=1)
            a.text(177,.12,'S1',weight='bold',va='center')
        else:
            a.set(xlim=(145,480),ylim=(-.6,9))
            offsets={'S1':(7,5),'R003':(-53,-2),'G024':(-95,12),'G013':(12,-18),'S2':(-58,15),'G031':(12,10),'M030':(-72,15)}
            for row,v0 in zip(ok,vals):
                if row['id'] not in offsets:continue
                label={'G013':'G013','G024':'G024 · E'}.get(row['id'],row['id'])
                a.annotate(label,v0,xytext=offsets[row['id']],textcoords='offset points',fontsize=10.5,weight='bold',arrowprops={'arrowstyle':'-','color':muted,'lw':.9},zorder=6)
            a.text(.04,.93,'G013 leads D and both PL scores',va='top',transform=a.transAxes,fontsize=10.5,color=blue)
    d.table(OUT/'pareto.csv',stats)
    finish(fig,'design','The competing designs share a frontier','Green rings mark non-dominated D / E values within each fidelity. Both panels use the calibration sphere. Only panel b matches the two echo powers.')
def cert():
    pp=Path(os.environ.get('PB_PROJ_DATA',HERE/'projection/data'))
    fig,(a,b)=fig2()
    data=csvread(OUT/'joint'/'witness.csv')
    r=[read(pp/f'sphere_S{j}.json') for j in (1,2)]
    panel(a,'a   Original codebooks on the 8³ sphere','y')
    x=np.arange(3);u=np.array([int(row['cap']) for row in data])
    for k,o in enumerate(r):
        z=[o[v+'_rank'] for v in ['E','H','S']]
        offset=[-.175,.175][k];p=a.bar(x+offset,z,width=.31,color=[muted,teal][k],label=['S1','S2'][k])
        a.bar_label(p,padding=3,weight='bold',fontsize=11)
    for j,num in enumerate(u):
        a.plot([j-.36,j+.36],[num]*2,color=rust,lw=2,ls='--',label='S1 all-code ceiling' if not j else None)
        a.text(j-.34,num+1.7,str(num),va='bottom',fontsize=11,color=rust,weight='bold')
    a.set_xticks(x,['Known','Projected','Variance weighted']);a.set_ylim(0,98);a.set_ylabel('Detectable material directions')
    a.legend(loc='upper center',ncol=3,handlelength=1.45)
    panel(b,'b   Both kinds of odd perturbation enter S2')
    for j,color in enumerate([muted,teal],1):
        w=np.load(pp/f'sphere_S{j}.npz')
        M=w['matrix'];n=la.norm(M[:,:48],axis=0).reshape(12,4)
        for i in (2,3):
            b.scatter(np.arange(1,13)+(.09 if i==3 else -.09),np.maximum(n[:,i],1.e-12),color=color,edgecolor='white',lw=.6,
                     s=48,marker='o' if i==2 else '^',label='S%d '%j+('height' if i==2 else 'tilt'),zorder=4)
    b.set_yscale('log');b.set(ylim=(1e-11,1e6),xlim=(.4,12.6));b.set_xticks(np.arange(1,13))
    b.set_ylabel('Whitened response per tolerance unit');b.set_xlabel('Strip number (one-based)',labelpad=9)
    b.legend(loc='upper center',ncol=2)
    finish(fig,'certificate','An all-code limit with 120 shared assembly parameters','Nominal, unregularized and variance-weighted information share the same background. A tolerance unit is 0.30 mm or 1°. The right panel is a local derivative.')
def layouts():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import itertools
    f=plt.figure(figsize=(15,5.25));f.subplots_adjust(left=.015,right=.997,bottom=.15,top=.82,wspace=.035)
    rows={r['id']:r for r in csvread(OUT/'balanced.csv')};rows['B031']=read(OUT/'literal/metrics.json')
    for k,(name,title) in enumerate(zip(['S1','R003','S2','G013','B031'],['S1','R003','Original S2','G013','B031'])):
        a=f.add_subplot(1,5,k+1,projection='3d');a.set_axis_off()
        g=geom(name);c,v,w=d.stations(g)
        for j in range(12):
            edges=[c[j]+s*v[j]*.15+t*w[j]*.012 for s,t in ((1,1),(1,-1),(-1,-1),(-1,1))]
            color=rust if j in d.active else teal
            a.add_collection3d(Poly3DCollection([edges],facecolor=color,edgecolor=color,lw=.5,alpha=.95))
            a.scatter(*c[j],c=ink,s=7,depthshade=False)
        for dim,cc in [(d.DIMS/2,muted),(np.ones(3)*.12,'#a2b9c4')]:
            for axis in range(3):
                for i,j in itertools.product([-1,1],repeat=2):
                    e0=np.roll(np.array([-1,i,j]),axis);e1=np.roll(np.array([1,i,j]),axis)
                    a.plot(*np.stack([e0*dim,e1*dim]).T,c=cc,lw=.65,alpha=.64)
        if g.get('roof'):
            for i,j in itertools.product([-1,1],repeat=2):
                a.plot([0,.38*i],[0,.33*j],[.28+g['roof'],.28],c=muted,lw=.75)
        a.set(xlim=(-.35,.35),ylim=(-.33,.33),zlim=(-.28,.28));a.set_box_aspect(d.DIMS.copy());a.view_init(elev=20,azim=-53);a.set_proj_type('ortho')
        a.set_title(title,fontsize=13,pad=7,weight='bold')
        m=rows[name]
        a.text2D(.5,-.03,f"{m['empty']} total   /   {m['empty_odd']} odd",transform=a.transAxes,ha='center',weight='bold',fontsize=11,color=ink)
    finish(f,'hardware','Static hardware under one double-echo target','Orange strips are driven. Green strips are passive. The inner cube spans 0.24 wavelengths. Counts use the empty cavity, common code selection and 20 dwell units per tone.')
def separation():
    rows=csvread(OUT/'balanced.csv')
    fig,(a,b)=fig2()
    panel(a,'a   Before the common 20-code selection')
    hist=csvread(OUT/'legacy.csv')[1:]
    for r in hist:
        x,y=(float(r[l]) for l in ('code4','paper3'))
        col=rust if r['id']=='B031' else (teal if r['id']=='B010' else muted)
        a.plot([0,1],[x,y],c=col,lw=1.8,marker='o',ms=5)
    for k,key in enumerate(('code4','paper3')):
        s=[]
        for r in sorted(hist,key=lambda q:float(q[key])):
            value=float(r[key]);z=max(s[-1]+8 if s else 590,value);s.append(z)
            col=rust if r['id']=='B031' else (teal if r['id']=='B010' else muted)
            a.text(k+(.055 if k else -.055),z,r['id'],fontsize=10,ha='left' if k else 'right',va='center',color=col)
    a.set(xlim=(-.29,1.29),ylim=(600,758),ylabel='Composite score');a.set_xticks([0,1],['Four-tone H','3 GHz H']);a.grid(False,axis='x')
    panel(b,'b   Cavity ranks after echo matching','y')
    z=np.arange(4);c=[ink,gold,teal,rust]
    r={row['id']:row for row in rows};r['B031']=read(OUT/'literal/metrics.json')
    for i,(key,lab) in enumerate([('empty','Empty'),('rank','Sphere')]):
        p=b.bar(z+(i-.5)*.34,[int(r[name][key]) for name in ('S1','R003','S2','B031')],width=.32,color=c,alpha=.52 if i==0 else 1)
        b.bar_label(p,fontsize=11,padding=3)
    b.set_xticks(z,['S1','R003','B010 / S2','B031']);b.set_ylim(0,97);b.set_ylabel('Detectable directions')
    finish(fig,'legacy','The hidden-port frequency changes the historical winner','Left, the same six final candidates scored with two definitions of H. Right, light bars show the empty cavity and solid bars the sphere. The plans were rebuilt.')
if __name__=='__main__':
    design();cert();layouts();separation()
