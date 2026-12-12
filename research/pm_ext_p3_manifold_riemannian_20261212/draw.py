"""Vector plots from the frozen arrays. The material panels contain vector cells and faces."""
from common import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from score_imaging import verify
from seal_imaging import path
from stages import _sign_candidates
from numpy.linalg import norm
from matplotlib.ticker import MaxNLocator
F=D/'figures'
F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#96acbb','text.color':'#112e45',
    'axes.labelcolor':'#163346','xtick.color':'#365469','ytick.color':'#365469',
    'xtick.major.size':2,'ytick.major.size':2,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.titleweight':'bold','axes.titlesize':10,'axes.titlepad':10})
navy='#203d61';teal='#00867e';orange='#c54a25';violet='#7253a7'
colors={'cayley':orange,'cayley_cross':violet,'siegel_cross':teal,'pm':navy}
names={'cayley':'Cayley','cayley_cross':'Cayley + sign','siegel_cross':'Siegel + check','pm':'One-stage'}
labels={'hollow_cube':'Hollow cube','two_cubes':'Two cubes','four_cubes':'Four cubes',
     'eccentric_core_shell':'Eccentric core–shell','graded_shell':'Graded shell','crossed_bars':'Crossed bars'}
def save(fig,name):
    for ext in ['svg','pdf']:
        fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',pad_inches=.11,facecolor='white')
    raw=F/f'{name}.svg'
    raw.write_text('\n'.join(line.rstrip() for line in raw.read_text().splitlines())+'\n')
    plt.close(fig)
def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',linewidth=.55,color='#d7e1ea')
def read(file):
    with (E/file).open() as f:return list(csv.DictReader(f))
def joint():
    R=read('joint_long.csv');S=read('joint_schur.csv')
    keys=list(dict.fromkeys(x['id'] for x in R))
    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for i,(key,title,unit) in enumerate([('material','a   Material error','Relative L2  (%)'),
            ('held_sigma','b   Unseen codes','RMS  /  σ'),('fraction_at_weight1_if_fixed',
            'c   Weakest information retained','Joint / fixed  (%)')]):
        ax=axes[i]
        for ix,(data,arm,name,col,mark) in enumerate([(R,'fixed','Fixed GLS',navy,'o'),
              (R,'anchored','Alternating, λ = 1',teal,'D'),(S,'weak','Schur, λ = 0.01',orange,'^')]):
            if i==2 and arm=='fixed':continue
            y=np.array([float(q[key]) for q in data if q['arm']==arm])*(1 if i==1 else 100)
            ax.plot(np.arange(8)+.09*(ix-1),y,linestyle='none',color=col,marker=mark,
                    label=name,markersize=5.2)
        ax.set_xticks(range(8),['6','6*','12','12*']*2)
        ax.axvline(3.5,color='#bbccd3',lw=.9,ls='--')
        ax.set_xlabel('J0                       J1')
        ax.set_yscale('log')
        ax.set_title(title,loc='left')
        ax.set_ylabel(unit)
        ax.set_xlim(-.45,7.45);grid(ax)
        ax.margins(y=.17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.04))
    fig.subplots_adjust(bottom=.21,wspace=.39,top=.79)
    fig.text(.5,.005,'Reference grid size per axis   •   * phase drift at the target   •   inverse grid 6³',ha='center',color='#45627b')
    save(fig,'joint')
def boundary():
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.05))
    r=read('boundary.csv')
    for k,ax in enumerate(axes):
        for key,col,lbl in ([('1',navy,'s → +1'),('-1',orange,'s → −1')] if k==0 else
              [('metric',navy,'Metric coefficient'),('natural_grad_unit_covector',teal,'Natural step per unit covector')]):
            selected=[x for x in r if np.sign(float(x['s']))==(int(key) if k==0 else 1)]
            ax.loglog([float(x['defect']) for x in selected],
                   [float(x['cayley_jac' if k==0 else key]) for x in selected],'.-',color=col,label=lbl)
        ax.set_xlabel('Distance to boundary   1 − |s|')
        ax.set_title(['a   Cayley derivative magnitude','b   Disk geometry'][k],loc='left')
        ax.invert_xaxis();grid(ax)
        ax.legend(loc='upper center',frameon=False,fontsize=7.5,ncol=2,bbox_to_anchor=(.5,-.25),columnspacing=1.)
    fig.subplots_adjust(wspace=.27)
    save(fig,'boundary')
def plot_volume(ax,x):
    # Front-facing exposed faces, orthographic projection along (1,1,1).
    vox=x>=.30
    faces=[];cols=[]
    axes=np.eye(3)
    colors=np.array([[.26,.50,.65],[.04,.31,.43],[.53,.76,.79]])
    for coord in np.argwhere(vox):
        for i in range(3):
            a=coord+axes[i].astype(int)
            if a[i]<len(x) and vox[tuple(a)]:continue
            u=axes[(i+1)%3];v=axes[(i+2)%3]
            face=np.array([a,a+u,a+u+v,a+v])
            faces.append(face)
            cols.append(colors[i])
    if faces:
        pts=np.array(faces)
        order=np.argsort(pts.mean(axis=1).sum(axis=1))
        R=np.array([[.707,-.707,0],[-.408,-.408,.816]])
        pp=((pts[order]/len(x)-.5)@R.T)
        ax.add_collection(PolyCollection(pp,facecolor=np.array(cols)[order],edgecolor='#f6fafb',linewidth=.16))
    ax.set(xlim=(-.835,.835),ylim=(-.835,.835),aspect='equal')
    ax.set_axis_off()
def volumes(t,k,rows):
    x=load(H/'vault'/f'{t}.npz')['x_fine']
    meth=['cayley','siegel_cross','pm']
    if k==80:meth.insert(1,'cayley_cross')
    data=[x]+[load(path(m,t,k))['x'][-1] for m in meth]
    n=len(data)
    projection=load(H/'vault'/f'{t}.npz')['x_projected']
    central=t in ('hollow_cube','graded_shell','eccentric_core_shell')
    cuts=[6 if central else int(np.argmax(np.sum(projection**2,axis=tuple(b for b in range(3) if b!=a)))) for a in range(3)]

    fig,axs=plt.subplots(4,n,figsize=(1.93*n,8.6))
    fig.subplots_adjust(left=.072,right=.992,top=.856,bottom=.083,wspace=.06,hspace=.048)
    cmap=matplotlib.colormaps['magma']
    for i,a in enumerate(data):
        for j in range(3):
            ax=axs[j,i];p=np.take(a,cuts[2-j]*(len(a)//12),axis=2-j).T
            ax.pcolormesh(p,cmap=cmap,vmin=0,vmax=5.5,edgecolor='face',linewidth=.38)
            ax.set(xticks=[],yticks=[],aspect='equal')
            for s in ax.spines.values():s.set_visible(False)
        plot_volume(axs[3,i],a)
        if i==0:label='Reference';val='24³  ·  fine mesh'
        else:
            rr=next(z for z in rows if z['target']==t and int(z['snr_db'])==k and z['method']==meth[i-1])
            label=names[meth[i-1]];val=f"L2 {float(rr['rel_l2']):.3f}   IoU {float(rr['iou_30']):.3f}"
        axs[0,i].set_title(label,pad=20,color=(colors[meth[i-1]] if i else navy))
        axs[0,i].text(.5,1.04,val,fontsize=8.0,transform=axs[0,i].transAxes,ha='center')
    for j,tag in enumerate(('XY','XZ','YZ','χ ≥ 0.30')):
        axs[j,0].text(-.09,.5,tag,rotation=90,ha='center',va='center',transform=axs[j,0].transAxes,weight='bold')
    cb=fig.add_axes([.24,.045,.56,.017])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0,5.5),cmap=cmap),cax=cb,
                 orientation='horizontal',label='Real susceptibility   Re χ',ticks=[0,1,2,3,4,5.5])
    fig.suptitle(f'{labels[t]}    /    {k} dB',x=.07,y=.978,ha='left',fontsize=15,weight='bold')
    fig.text(.07,.927,f'Plane indices (x, y, z) = {tuple(cuts)}    •    12³ estimates    •    voxel faces at fixed contrast threshold',fontsize=9)
    save(fig,f'{t}_{k}')
def sign_and_error(rows):
    t,k=CASES[0]
    stage=original(t,k)
    s=stage['scattering'][3];b=inputs(t,k)[0][3]
    p=load(O/'pilot'/f'{t}_{k}.npz')['pred'][1];p=np.triu(p)+np.triu(p,1).T
    truth=load(H/'vault'/f'{t}.npz')['fine_s'][3,:16,:16]
    Fig,ax=plt.subplots(1,3,figsize=(11,3.15),gridspec_kw={'width_ratios':[1.5,1,1]})
    x=np.setdiff1d(np.arange(16),c.ACTIVE)
    for shift,(mat,label,col,mark) in enumerate([(b,'Blank',orange,'o'),(p,'Low-band prediction',teal,'D'),(truth,'Offline only',navy,'^')]):
        vals=[]
        for i in x:
            d=np.ones(16);d[i]=-1
            vals.append(1e3*(norm(apply(s,d)-mat)**2-norm(s-mat)**2))
        ax[0].scatter(np.arange(len(x))+(shift-1)*.19,vals,s=18,marker=mark,color=col,label=label,zorder=4)
    ax[0].axhline(0.,lw=.8,color=navy)
    ax[0].axvspan(9.57,10.43,color='#ffebce')
    ax[0].set_xticks(np.arange(len(x)),x)
    ax[0].set(xlabel='Hidden port (zero-based)',ylabel='Δ squared distance  × 10³')
    ax[0].set_title('a   Single-port flips at 4.2 GHz',loc='left')
    grid(ax[0])
    ax[0].legend(loc='upper left',frameon=False,fontsize=7.8,ncol=2,columnspacing=.6,handletextpad=.22)
    lo,hi=ax[0].get_ylim();ax[0].set_ylim(lo,hi+.38*(hi-lo))
    for j,(key,lbl) in enumerate((('rel_l2','b   Relative material L2'),('h1_sigma','c   Unseen probes  /  σ')),1):
        ar=ax[j]
        methods=list(colors)
        for i,m in enumerate(methods):
            row=next(q for q in rows if q['snr_db']=='80' and q['method']==m)
            y=float(row[key])
            ar.bar(i,y,color=colors[m],width=.66)
            ar.text(i,y*1.025,format(y,'.3f' if j==1 else '.1f'),ha='center',va='bottom',fontsize=8)
        ar.set_xticks(range(4),['Cayley','+ sign','Siegel','Direct'],rotation=22)
        ar.set_ylim(0,ar.get_ylim()[1]*1.1);grid(ar)
        ar.set_title(lbl,loc='left')
    Fig.subplots_adjust(wspace=.31,bottom=.23)
    save(Fig,'branch')
def paired(rows):
    fig,axs=plt.subplots(1,3,figsize=(10,3.2),sharey=True)
    for a,(key,title) in enumerate([('rel_l2','Material L2'),('h1_sigma','Unseen probes / σ'),('h2_sigma','Unseen frequency / σ')]):
        ax=axs[a]
        for y,t in enumerate(c.TARGETS):
            vals={q['method']:float(q[key]) for q in rows if q['target']==t and q['snr_db']=='70'}
            for z,m in enumerate(['siegel_cross','pm']):
                x=vals[m]-vals['cayley'];yy=y+.11*(z*2-1)
                ax.plot([0,x],[yy,yy],color=colors[m],lw=1.2)
                ax.scatter([x],[yy],s=22,marker=('D' if z==0 else 'o'),color=colors[m])
        ax.axvline(0,color='#95acb7',lw=.9,ls='--')
        ax.set_title(title,loc='left')
        ax.set_yticks(range(6),[labels[t] for t in c.TARGETS])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel('Difference from Cayley')
        grid(ax);ax.margins(x=.15,y=.10)
    axs[0].invert_yaxis()
    fig.subplots_adjust(wspace=.22,bottom=.2,top=.77)
    fig.legend(handles=[Line2D([0],[0],color=colors[m],marker=mk,label=names[m]) for m,mk in [('siegel_cross','D'),('pm','o')]],
               loc='upper center',ncol=2,frameon=False)
    save(fig,'paired70')
if __name__=='__main__':
    joint();boundary()
    if '--pre' not in sys.argv:
        verify()
        q=[r for r in read('imaging.csv') if r['budget']=='full']
        for t,k in CASES:volumes(t,k,q)
        paired(q);sign_and_error(q)
