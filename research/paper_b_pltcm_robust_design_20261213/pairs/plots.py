"""Vector illustrations from complete rows, with fixed labels and color scales."""
from pair_core import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
figdir=Path(os.environ.get('PAIR_FIG',ROOT/'figures')).resolve()
figdir.mkdir(parents=True,exist_ok=True)
BLUE='#155988';TEAL='#007a72';ORANGE='#c94e16';DARK='#172f45';GRAY='#5c6d79'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.right':False,'axes.spines.top':False,
       'text.color':DARK,'axes.labelcolor':DARK,'axes.edgecolor':'#9aaabb','xtick.color':DARK,'ytick.color':DARK,
       'axes.titleweight':'bold','axes.titlesize':12,'axes.titlelocation':'left','svg.fonttype':'path','svg.hashsalt':'PB3',
       'figure.facecolor':'white','axes.facecolor':'white','grid.color':'#d8e3ea','grid.linewidth':.7})
def read(s):
    with (D/s).open() as fp:return list(csv.DictReader(fp))
def save(fig,name):
    fig.savefig(figdir/(name+'.svg'),metadata={'Date':None},bbox_inches='tight',pad_inches=.12)
    if '--preview' in sys.argv:fig.savefig(A/(name+'.png'),dpi=120,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def label(arm):return dict(Rm='R003',S1c='S1c',S1='S1',S2='S2',R='R')[arm]
def pairplot():
    cc=read('cross.csv')
    def match(src,dim,received,n):
        return next(r for r in cc if r['source']==src and int(r['dim'])==dim and r['receiver']==received and int(r['n'])==n)
    rr=read('rays.csv')
    ray=[r for r in rr if r['arm']=='S1' and r['start']=='odd' and int(r['dim'])==8]
    X=np.array([float(r['rms']) for r in ray])
    fig=plt.figure(figsize=(11.2,8.55))
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.08],hspace=.49,wspace=.27,left=.09,top=.94,right=.99,bottom=.12)
    a=fig.add_subplot(gs[0,0])
    a.set_title('(a)  Symmetric receiver, one-sided step',pad=10)
    a.loglog(X,[float(r['d_exact']) for r in ray],color=BLUE,lw=2.4,marker='o',markersize=6,label='Full wave')
    a.plot(X,[float(r['d_12']) for r in ray],color=ORANGE,ls='--',lw=1.7,marker='+',markersize=7,label='Through second order')
    a.axhline(1,color=GRAY,ls=':',lw=1.2)
    a.grid(axis='y');a.set_xlabel('Contrast RMS over the full ROI');a.set_ylabel('Whitened distance')
    a.set_xticks(X,[str(round(x,5)) for x in X]);a.minorticks_off()
    a.set_ylim(.22,350);a.set_xlim(X[0]/1.25,X[-1]*1.25)
    a.text(.975,.045,'Linear term < 2 × 10⁻⁷',ha='right',va='bottom',transform=a.transAxes,color=GRAY,fontsize=10)
    a.legend(frameon=False,loc='upper left',handlelength=2.8,fontsize=10)
    b=fig.add_subplot(gs[0,1])
    b.set_title('(b)  Same material pair on a finer grid',pad=10)
    for j,arm in enumerate(('Rm','S2')):
        color=(TEAL,ORANGE)[j]
        for dim,index in [(8,0),(64,1)]:
            for k,n in enumerate((8,16)):
                r=match(arm,dim,arm,n)
                x=2*index+j+(-.13 if k==0 else .13)
                y=float(r['d_plan']);u=float(r['d_oracle'])
                b.plot([x,x],[y,u],lw=2,color=color,alpha=.7)
                b.plot(x,y,'o',mec=color,mfc=color if k==0 else 'white',ms=7,mew=1.5)
                b.plot(x,u,'^',mec=color,mfc=color if k==0 else 'white',ms=7,mew=1.5)
    b.set_xlim(-.45,3.45);b.set_yscale('log');b.set_ylim(1.e-4,220)
    b.set_ylabel('Whitened distance');b.set_xticks(range(4),['R003\n8 blocks','S2\n8 blocks','R003\n64 cells','S2\n64 cells'])
    b.axhline(1,color=GRAY,ls=':',lw=1.2);b.grid(axis='y');b.minorticks_off()
    b.text(.025,.35,'●  Fixed plan     ▲  All codes\nFilled  8³        Open  16³',transform=b.transAxes,fontsize=9.7,color=GRAY,va='top',bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
    # Grid-transfer matrix in a common nonlinear scale; all five adversaries.
    order=['S1c','R','S1','Rm','S2']
    cmap=mcolors.LinearSegmentedColormap.from_list('dist',['#203867','#4785ae','#d8e7ed','#ffedc4','#d87e49','#9f351d'])
    for col,dim in enumerate([8,64]):
        p=fig.add_subplot(gs[1,col])
        p.set_title(f'({"cd"[col]})  {dim} material blocks, 16³ replay',pad=10)
        v=np.array([[float(match(src,dim,rx,16)['d_plan']) for src in order] for rx in order])
        p.pcolormesh(np.log10(np.maximum(1.e-4,v)),cmap=cmap,vmin=-4,vmax=2.5,edgecolors='white',linewidths=1)
        p.invert_yaxis();p.set_xticks(np.arange(5)+.5,list(map(label,order)));p.set_yticks(np.arange(5)+.5,list(map(label,order)))
        p.set_xlabel('Device used to search');p.set_ylabel('Device used to measure')
        for i,row in enumerate(v):
            for j,y in enumerate(row):
                lab='<10⁻⁴' if y<1.e-4 else (f'{y:.4f}' if y<.01 else f'{y:.3g}')
                val=cmap((np.log10(max(y,1e-4))+4)/6.5)
                text='white' if np.dot(val[:3],[.299,.587,.114])<.55 else DARK
                p.text(j+.5,i+.5,lab,ha='center',va='center',color=text,fontweight='bold' if i==j else 'normal')
        for spine in p.spines.values():spine.set_visible(False)
    fig.text(.53,.024,'Equal echo: S1, R003, S2.     Common S2 schedule: S1c, R, S2.     Blue to red: lower to higher distance.',ha='center',color=GRAY,fontsize=10)
    save(fig,'secants')
def witnesses():
    cc=read('cross.csv');U=np.load(D/'cross.npz')['u']
    fig=plt.figure(figsize=(11.2,7.1))
    gs=fig.add_gridspec(4,5,left=.025,right=.90,bottom=.04,top=.92,wspace=.06,hspace=.11,width_ratios=[1.23,1.05,1,1,1])
    cmap=plt.get_cmap('viridis');norm=mcolors.Normalize(0,4)
    for col,name in enumerate(['S2 pair','Volume','xy • z=+1.50 mm','xz • y=+1.50 mm','yz • x=+1.50 mm']):
        a=fig.add_subplot(gs[0,col]);a.axis('off');a.set_title(name,loc='center',fontsize=10.5,pad=10)
    for i,(dim,sgn) in enumerate([(8,1),(8,-1),(64,1),(64,-1)]):
        r=next(r for r in cc if r['source']==r['receiver']=='S2' and int(r['dim'])==dim and int(r['n'])==16)
        t=U[int(r['pair_id'])]
        X=np.zeros((8,8,8));X[2:6,2:6,2:6]=(CENTER+sgn*.5*R*t).reshape((4,)*3)
        txt=fig.add_subplot(gs[i,0]);txt.axis('off')
        txt.text(.5,.63,f'{dim} blocks   '+('χ+' if sgn>0 else 'χ−'),transform=txt.transAxes,ha='center',fontsize=13,fontweight='bold',color=DARK)
        txt.text(.5,.35,f'16³   d = {float(r["d_plan"]):.4g}',transform=txt.transAxes,ha='center',fontsize=10.5,color=GRAY)
        ax=fig.add_subplot(gs[i,1],projection='3d')
        ax.voxels(X>0,facecolors=cmap(norm(X)),edgecolor=(1,1,1,.42),linewidth=.42,shade=False)
        ax.set_proj_type('ortho');ax.set(xlim=(1.6,6.4),ylim=(1.6,6.4),zlim=(1.6,6.4));ax.set_box_aspect([1,1,1]);ax.set_axis_off()
        for j,sl in enumerate([X[:,:,4],X[:,4,:],X[4,:,:]]):
            a=fig.add_subplot(gs[i,j+2]);a.pcolormesh(sl.T,norm=norm,cmap=cmap,edgecolors=(1,1,1,.14),linewidth=.24)
            a.set_aspect('equal');a.set_axis_off()
    cax=fig.add_axes([.928,.15,.014,.69])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm,cmap),cax=cax,ticks=np.arange(5))
    cb.solids.set_rasterized(False)
    cb.set_label('Contrast χ',rotation=90)
    save(fig,'witnesses')
def decomposition():
    from matplotlib.patches import Circle
    fig,axs=plt.subplots(2,3,figsize=(10.2,7.4))
    fig.subplots_adjust(wspace=.015,hspace=.15,top=.895,left=.025,right=.982,bottom=.15)
    rows=read('decomposition.csv')
    for j,arm in enumerate(('S1','Rm','S2')):
        for i,key in enumerate(('odd','dark')):
            a=axs[i,j]
            r=next(t for t in rows if t['arm']==arm and t['direction']==key)
            x=np.array([0,float(r['d_plus']),float(r['x_minus'])]);y=np.array([0,0,float(r['y_minus'])])
            ds=float(r['d_sign'])
            if i==0:
                a.set_title(dict(S1='S1   •   symmetric',Rm='R003   •   random tilt',S2='S2   •   PL-TCM')[arm],loc='center',fontsize=12)
                a.set(xlim=(-18,38),ylim=(-7,45))
                a.text(.38 if j==2 else .018,.905,'Half-space sign flip',transform=a.transAxes,fontsize=9.2,ha='left',color=GRAY)
            else:
                a.set(xlim=(-4,32),ylim=(-13,20))
                a.text(.018,.905,'Weakest local direction',transform=a.transAxes,fontsize=9.2,color=GRAY)
            a.set_aspect('equal')
            a.set_facecolor('#f5f8fa')
            a.set_xticks([]);a.set_yticks([])
            for sp in a.spines.values():sp.set_visible(False)
            a.plot(x[[1,0,2]],y[[1,0,2]],color='#8293a1',lw=1.35,ls='-')
            a.plot(x[[1,2]],y[[1,2]],color=ORANGE,lw=1.7)
            for k,co in enumerate([DARK,TEAL,ORANGE]):
                a.add_patch(Circle((x[k],y[k]),radius=1,fill=False,edgecolor=co,lw=1.2))
                a.plot(x[k],y[k],'o',ms=2.9,color=co)
            if ds<.1:
                a.plot(x[1],y[1],marker='o',ms=5,markerfacecolor=TEAL,markerfacecoloralt=ORANGE,markeredgecolor='none',fillstyle='left')
                a.annotate('±',(x[1],y[1]),xytext=(0,-14),textcoords='offset points',ha='center',color=DARK,fontsize=12)
            else:
                for k,tag,col in [(1,'+',TEAL),(2,'−',ORANGE)]:
                    a.annotate(tag,(x[k],y[k]),xytext=(0,-14) if k==1 else (9,-2),textcoords='offset points',ha='center',color=col,fontsize=12)
            a.annotate('0',(0,0),xytext=(0,-14),textcoords='offset points',ha='center',fontsize=10)
            if ds<.1:
                a.text(.5,.682,f'From center    {x[1]:.2f}  /  {float(r["d_minus"]):.2f}',transform=a.transAxes,ha='center',color=DARK,fontsize=10)
                lab='< 10⁻⁶' if ds<1.e-6 else f'{ds:.4f}'
                a.text(.5,.566,'Sign distance    '+lab,transform=a.transAxes,ha='center',color=ORANGE,fontweight='bold',fontsize=10)
            else:
                a.text(.095 if j==1 else .45,.55 if j==1 else .255,f'{ds:.2f}',transform=a.transAxes,ha='left',color=ORANGE,fontweight='bold',fontsize=11)
            # Scale bar in the coordinates of the panel.
            y0,x0=(9,-16) if i==0 else (-9,1)
            if i==0 and j==2:x0=26
            a.plot([x0,x0+5],[y0,y0],color=GRAY,lw=1.7)
            a.text(x0+2.5,y0+1.1,'5',ha='center',fontsize=9,color=GRAY)
    fig.text(.5,.075,'Each panel preserves all three distances in whitened measurement space.  Circles have radius 1.',ha='center',fontsize=10,color=DARK)
    fig.text(.5,.036,'0  Center       +  Positive step       −  Negative step       ±  Unresolved pair       Step RMS  0.15',ha='center',fontsize=10,color=GRAY)
    save(fig,'decomposition')
def finalists():
    arms=['S1','Rm','S2','G013','G024','G031']
    records=read('cross.csv')+read('additional.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.6))
    fig.subplots_adjust(left=.08,right=.98,top=.87,bottom=.235,wspace=.21)
    for dim,ax,x0 in zip((8,64),axes,(.7,.003)):
        rec=[next(r for r in records if r['receiver']==r['source']==a and int(r['n'])==16 and int(r['dim'])==dim) for a in arms]
        ax.set_xscale('log')
        top=max(float(r['d_oracle']) for r in rec)
        ax.set_xlim(x0,top*(2.3 if dim==8 else 2.5))
        ax.set_yticks(range(len(arms)),[dict(Rm="R003").get(a,a) for a in arms]);ax.set_ylim(5.5,-.55)
        ax.set_title('(a)  8 blocks, 16³ replay' if dim==8 else '(b)  64 blocks, 16³ replay',pad=12)
        ax.set_axisbelow(True);ax.grid(axis='x');ax.grid(axis='y',linestyle=':')
        ax.set_xlabel('Whitened distance');ax.minorticks_off()
        for i,r in enumerate(rec):
            p=float(r['d_plan']);q=float(r['d_oracle'])
            if p<x0 and q<x0:
                ax.text(x0*1.04,i,'←  both below 10⁻⁶',fontsize=10,color=GRAY,va='center')
            else:
                ax.plot([p,q],[i,i],lw=2,color='#91a4b1')
                ax.plot(p,i,'o',ms=7.5,color=TEAL)
                ax.plot(q,i,'^',ms=8,color=ORANGE)
                text=f'{q:.3g}' if dim==8 else f'{np.ceil(float(r["correct_oracle"])*10000)/100:.2f}%'
                ax.annotate(text,(q,i),xytext=(8,0),textcoords='offset points',va='center',fontsize=10,color=ORANGE)
    fig.text(.52,.036,'●  Original plan        ▲  Best known-pair code by frequency        Panel (b) gives upper bounds on binary accuracy.',ha='center',color=GRAY,fontsize=10)
    save(fig,'finalists')
if __name__=='__main__':
    pairplot();witnesses();decomposition();finalists()

