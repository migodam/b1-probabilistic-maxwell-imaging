"""Journal vector plates. No shape smoothing or pooling over frequencies as specimens."""
from field import *
from contract import *
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Circle,Polygon,FancyArrowPatch
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':9.5,'axes.titlesize':11,'axes.titleweight':'bold','axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':'#233b50','axes.edgecolor':'#9fb1bb','axes.linewidth':.7,
    'xtick.color':'#41566a','ytick.color':'#41566a','xtick.labelsize':8.5,'ytick.labelsize':8.5,
    'lines.linewidth':1.8,'text.color':'#122e44','font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
    'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
figdir=HERE/'figures';figdir.mkdir(exist_ok=True)
navy='#153752';blue='#3478b6';teal='#007c73';gold='#cf7a00';red='#bb482d';gray='#8696a1'
colors=[navy,'#838180',red,'#a976b1',blue,'#dba01b','#694093',teal]
palette=dict(zip(ARMS,colors))
names=dict(zip(ARMS,['DBIM','Hop','CIE-I','CSI','Port','Soft','Both','Split']))
def read(k):
    with (ROOT/(k+'.csv')).open() as h:return list(csv.DictReader(h))
def pick(rows,**kw):
    return [r for r in rows if all(str(v)==str(r[k]) for k,v in kw.items())]
def arr(rows,k):return np.array([float(r[k]) for r in rows])
def med(rows,k):return np.median(arr(rows,k))
def txt(fig,heading,subtitle):
    fig.text(.015,.982,heading,ha='left',va='top',fontsize=17,weight=700)
    fig.text(.015,.932,subtitle,ha='left',va='top',color='#405f76',fontsize=10)
def tag(ax,s):
    ax.set_title(s,loc='left',pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#deeaeb',linewidth=.65)
def save(fig,name):
    for ext in ('svg','pdf'):fig.savefig(figdir/f'{name}.{ext}',facecolor='white',bbox_inches='tight',pad_inches=.11)
    if os.environ.get('PREVIEW'):fig.savefig(ROOT/(name+'.png'),dpi=95,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)
def mechanism():
    w=read('physical/width');rho=read('physical/radius')
    fig,axes=plt.subplots(2,2,figsize=(11.2,7.9))
    fig.subplots_adjust(left=.075,right=.982,top=.837,bottom=.079,hspace=.51,wspace=.25)
    txt(fig,'Where frequency continuation can start','PEC cavity  /  finite electric ports  /  empty Q = 300     •     Feed propagation, cavity poles and iterative stability are distinct.')
    ax=axes[0,0];tag(ax,'a   Feed cutoff and forced fields')
    f=np.linspace(.55,1.33,801)
    L0=.20
    a=.995
    val=-8.6858896*L0*2*np.pi*fc*1.e9/299792458*np.sqrt(np.maximum(a*a-f*f,0))
    ax.axvspan(.55,a,color='#fff3e5')
    ax.plot(f,val,color=red)
    ax.vlines([.997,1.022,1.067,1.10,1.185,1.246],-51,-47,color=teal,lw=2.4)
    ax.scatter([.6,.82],[-49,-49],s=28,marker='D',c=gold)
    ax.axvline(1,color=navy,ls='--',lw=1)
    ax.text(.565,-9,'Evanescent feed',color=red,weight='bold')
    ax.text(.565,-15,'Local excitation still allowed',fontsize=8.4)
    ax.text(1.015,-9,'Cavity TM$_{110}$',color=navy)
    ax.text(1.015,-39,'Six in-band tones',color=teal,fontsize=8.4)
    ax.text(.74,-56,'Lower tones',color='#a1630a',fontsize=8.5)
    ax.set(xlim=(.55,1.33),ylim=(-59,4),xlabel='Frequency  $f/f_{110}$',ylabel='Illustrative feed  (dB, one way)')
    ax=axes[0,1];tag(ax,'b   Effective denominator of the first mode')
    for h,c,l in [(0.,gray,'Open'),(.1,navy,'Matched'),(12.1,teal,r'Virtual  $\Delta=12$')]:
        z=pick(w,h=h,q=300)
        ax.semilogy(arr(z,'ratio'),arr(z,'line'),'o-',ms=4,color=c,label=l)
    ax.set(xlim=(.59,1.26),xlabel='Frequency  $f/f_{110}$',ylabel='First-mode term  (Frobenius)')
    ax.legend(loc='upper left',fontsize=8,handlelength=1.5)
    ax=axes[1,0];tag(ax,'c   Net damping from the actual electrodes')
    for q,c in zip([30,100,300,1000],[gold,blue,navy,teal]):
        z=[v for v in pick(w,q=q,ratio=1.) if float(v['h'])<21]
        ax.plot(arr(z,'h'),arr(z,'half'),'o-',color=c,ms=3.5,label=f'Q {q}')
    ax.set(xlabel='Total coupling  $h_0 + \\Delta$',ylabel='$d_{\\mathrm{eff}}(f_{110})$')
    ax.legend(ncol=2,loc='upper left',fontsize=8)
    ax=axes[1,1];tag(ax,'d   Exact spectrum on the 3³ test grid')
    for beta,c in [(0,red),(1,blue),(6,teal)]:
        z=[v for v in pick(rho,q=300,ratio=1.,chi=8,beta=beta) if float(v['h'])<21]
        ax.semilogy(arr(z,'h'),arr(z,'rho'),'o-',ms=4,color=c,label='Born' if not beta else 'CIE  '+r'$\beta=$'+str(beta))
    ax.axhline(1,ls='--',lw=1,color=navy)
    ax.set(xlabel='Total coupling  $h_0 + \\Delta$',ylabel=r'Spectral radius  $\rho(T_\beta)$',ylim=(.69,380))
    ax.legend(ncol=1,loc='upper right',fontsize=8)
    save(fig,'mechanism')
def above():
    a=read('flip/angle');curves=read('physical/transient')
    fig,axes=plt.subplots(1,2,figsize=(11.4,3.55))
    fig.subplots_adjust(left=.065,right=.977,bottom=.17,top=.85,wspace=.30)
    ax=axes[0];tag(ax,'a   Development set  /  material direction')
    for h,c,lab in [(0,navy,'Matched'),(12,teal,'Virtual')]:
        rows=pick(a,h=h);f=sorted(set(arr(rows,'ratio')))
        vals=np.array([arr(pick(rows,ratio=x),'gradient') for x in f])
        ax.fill_between(f,np.min(vals,1),np.max(vals,1),color=c,alpha=.12,lw=0)
        ax.plot(f,np.median(vals,1),'o-',color=c,label=lab,ms=3)
    ax.axhline(0,color=gray,ls='--',lw=1)
    ax.set(xlabel='Frequency  $f/f_{110}$',ylabel='Cosine of negative gradient',ylim=(-1.05,1.05))
    ax.legend(fontsize=8,loc='lower left')
    ax=axes[1];tag(ax,'b   Four-mode witness  /  transient growth')
    for y,c,lab in [(str(4/9),red,'Minimum radius on real axis'),(str(.6+.5j),teal,'Smaller finite-step peak')]:
        vals=pick(curves,y=y)
        ax.semilogy(arr(vals,'k'),arr(vals,'norm'),color=c,label=lab)
    ax.axhline(1,color=gray,ls='--',lw=1)
    ax.set(xlabel='Iteration  $k$',ylabel=r'$\|T^k\|_2$')
    ax.legend(loc='lower left',fontsize=8)
    save(fig,'transient')


material=LinearSegmentedColormap.from_list('chi',['#f5f7f8','#b6dcd7','#4aa2ad','#18668e','#34366c','#8f2545','#ee9434'],N=256)
def surface(ax,z):
    # True boundary of {piecewise constant chi >= .30}; painter sort along the ray.
    cells=np.argwhere(z>=.30)
    n=len(z)
    polys=[];tints=[];depth=[]
    w=np.array([[.82,-.58,0],[.29,.41,-.866]])
    view=np.cross(*w);view/=norm(view)
    for i,u in enumerate(np.eye(3,dtype=int)):
        k,l=np.roll(u,1),np.roll(u,2)
        shifted=cells+u
        keep=shifted[:,i]>=n
        keep[~keep]=z[tuple(shifted[~keep].T)]<.30
        face=shifted[keep]
        points=(face[:,None]+np.array([0*k,k,k+l,l])[None])/n-.5
        col=material(z[tuple(cells[keep].T)]/12)
        col[:,:3]*=[.88,.71,1][i]
        polys.extend(points@w.T);tints.extend(col);depth.extend(points.mean(1)@view)
    if len(polys):
        s=np.argsort(depth)
        ax.add_collection(PolyCollection(np.array(polys)[s],fc=np.array(tints)[s],edgecolors='face',lw=.16))
    else:
        ax.text(.5,.5,'empty',fontsize=7,color=gray,ha='center',va='center',transform=ax.transAxes)
    ax.set(xlim=(-.77,.77),ylim=(1.15,-.86),aspect='equal')
    ax.set_axis_off()
def volumes(e):
    rows=read('grade_primary/results')
    fig=plt.figure(figsize=(13.5,17.0))
    b=[6,9,12].index(e)
    ix=range(b*4+1,b*4+5)
    gs=fig.add_gridspec(16,9,top=.917,bottom=.058,left=.075,right=.996,hspace=.055,wspace=.04,height_ratios=[1,1,1,1.64]*4)
    fig.text(.014,.991,'Free-voxel reconstructions    /    '+r'$\mathrm{Re}\,\varepsilon_{r,\max}$ = '+str(e),fontsize=17,weight=700,va='top')
    fig.text(.015,.965,'Each block shows native central slices and the support boundary. Numbers below each estimate give relative error and IoU.',fontsize=10)
    fam=['L shape','Twin voids','Offset core','Crossed']
    for k,i in enumerate(ix):
        v=np.load(ROOT/'primary'/f'i{i}_q300_e{e}.npz')['x']
        for m,name in enumerate(['Truth']+ARMS):
            if name=='Truth':z=v;desc=f'#{i:02d}   '+fam[k]
            else:
                z=np.load(ROOT/'fit_primary'/(stem(b,name,'F16')+'.npz'))['x'][k].reshape(8,8,8)
                data=pick(rows,method=name,obj=i)[0];desc='%.2f   /   %.2f'%(float(data['fine_rel']),float(data['fine_iou']))
            for j in range(4):
                ax=fig.add_subplot(gs[4*k+j,m])
                if j<3:
                    im=np.take(z,len(z)//2,axis=2-j).T
                    ax.pcolormesh(im,cmap=material,vmin=0,vmax=12,shading='flat',edgecolors='face',linewidth=.08)
                    ax.set(xticks=[],yticks=[],aspect='equal');ax.set_frame_on(False)
                else:
                    surface(ax,z)
                    ax.text(.5,.083,desc,ha='center',va='center',fontsize=8.0,weight='bold' if not m else 'normal',
                           color=teal if m and int(data['passed']) else navy,transform=ax.transAxes)
                if k==j==0:ax.set_title('Truth  16³' if not m else names[name],color=(navy if not m else palette[name]),fontsize=11,pad=8)
                if not m:ax.text(-.17,.53,['XY','XZ','YZ','3D'][j],fontsize=9,weight='bold',ha='right',va='center',transform=ax.transAxes)
    bar=fig.add_axes([.17,.027,.69,.009])
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,12),cmap=material),cax=bar,orientation='horizontal')
    cb.set_label(r'Contrast $x=\mathrm{Re}(\varepsilon_r)-1$'+'      /      boundary at 0.30      /      teal score = four gates passed')
    save(fig,'volume_'+str(e))
def trajectories():
    pre=read('grade_primary/prefix')
    fig,axes=plt.subplots(2,2,figsize=(11.5,8.0))
    fig.subplots_adjust(top=.81,bottom=.08,wspace=.24,hspace=.43,left=.075,right=.98)
    txt(fig,'Physical audits throughout the inversion','Each point uses the lowest training error available by that time. The other three panels were scored only after sealing.')
    for ax,k,lab in zip(axes.ravel(),['train','fine_rel','H1','H2'],['a   Raw training waves','b   Contrast error','c   H1  /  two unseen receivers','d   H2  /  withheld high frequency']):
        tag(ax,lab)
        for m in ARMS:
            sub=pick(pre,method=m)
            budgets=sorted(set(arr(sub,'budget')))
            x=[];y=[]
            for s in budgets:
                rows=pick(sub,budget=s)
                if len(rows)==12:x.append(s);y.append(med(rows,k))
            ax.plot(x,y,lw=2.45 if m=='Split' else 1.5,marker='o' if m in ('Both','Split') else 's',ms=3 if m!='Split' else 4,
                 color=palette[m],ls='--' if m in ('Soft','Hop','Port') else '-',label=names[m])
        ax.set(xscale='log',yscale='log',ylabel='Median relative error',xlabel='Available seconds per batch of four')
        ax.set_xticks([.5,1,2,5,10,20,45],labels=['0.5','1','2','5','10','20','45'])
        if k!='train':ax.axhline(.5 if k=='fine_rel' else .3,lw=1,ls=':',color='#2c343d')
        if k=='fine_rel':
            ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'));ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_yticks([.4,.5,.7,1.,1.5],labels=['0.4','0.5','0.7','1','1.5'])
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=8,loc='upper center',bbox_to_anchor=(.51,.91))
    save(fig,'paths')
def direction():
    rows=pick(read('grade_primary/angles'),noisy=1)
    fig,axes=plt.subplots(1,3,figsize=(11.9,4.55))
    fig.subplots_adjust(left=.055,right=.977,wspace=.25,bottom=.15,top=.74)
    fig.text(.014,.975,'Which initial directions are reversed?',fontsize=16,weight=700,va='top')
    fig.text(.015,.893,'One curve per object, before any update. Single tone at 1.022 times the first cavity resonance.',fontsize=10)
    for ax,(fi,key,title) in zip(axes,[(1,'tangent','a   Single tone  /  data tangent'),(1,'gradient','b   Single tone  /  gradient'),(-1,'gradient','c   All six tones  /  gradient')]):
        tag(ax,title)
        data=pick(rows,fi=fi)
        ax.axhspan(-1,0,color='#fdf1eb');ax.axhline(0,lw=.85,color=red)
        for i in range(1,13):
            p=pick(data,obj=i)
            a=arr(p,'h');c=[blue,gold,teal][(i-1)//4]
            ax.plot(a,arr(p,key),color=c,ms=3,marker='o',alpha=.7,lw=1.3)
        ax.set(xlim=(-.2,22),ylim=(-1.01,1.01),xticks=[0,3,6,12,20],xlabel=r'Virtual increment  $\Delta$')
        ax.axvline(12,color=gray,ls=':',lw=1)
    axes[0].set_ylabel('Cosine with true change')
    fig.legend(handles=[Line2D([],[],color=c,label=f'Peak {e}') for c,e in zip([blue,gold,teal],[6,9,12])],loc='upper right',ncol=3,bbox_to_anchor=(1,.997))
    save(fig,'angles')


def phase():
    # Small multiples display the exact lattice; no interpolation of four Bernoulli observations.
    r=read('grade_phase/results')
    methods=['DBIM','Hop','CIE','Port','Split']
    scales=[40,50,60,70,np.inf];qv=[30,100,300,1000]
    cm=LinearSegmentedColormap.from_list('pct',['#f3f5f6','#aadbd1','#228b84','#173555'],N=5)
    for k,name,title in [('passed','phase','Joint recovery'),('waves','wavephase','Two withheld-wave gates')]:
        fig,axes=plt.subplots(5,5,figsize=(11.1,10.6))
        fig.subplots_adjust(left=.132,right=.99,bottom=.083,top=.868,hspace=.18,wspace=.12)
        txt(fig,title+'    /    Q, peak permittivity and noise','Numbers count independent shapes out of four. Each column is one noise level. Darker cells indicate more passes.')
        for row,m in enumerate(methods):
            for col,s in enumerate(scales):
                ax=axes[row,col]
                z=pick(r,method=m,snr=s)
                a=np.array([[sum(arr(pick(z,q=q,eps=e),k)) for e in [4,6,9,12]] for q in qv])
                assert len(z)==64,(m,s,len(z))
                ax.pcolormesh(a,vmin=0,vmax=4,cmap=cm,edgecolors='white',linewidth=1)
                for (i,j),v in np.ndenumerate(a):
                    ax.text(j+.5,i+.5,'%d'%v,va='center',ha='center',color='white' if v>=3 else navy,weight='bold',fontsize=10)
                ax.set_frame_on(False);ax.tick_params(length=0)
                ax.set_yticks(np.arange(4)+.5,labels=qv if not col else ['']*4)
                ax.set_xticks(np.arange(4)+.5,labels=[4,6,9,12] if row==4 else ['']*4)
                if not row:ax.set_title('Noiseless' if np.isinf(s) else f'{s} dB',pad=7)
                if not col:ax.set_ylabel(names[m],color=palette[m],weight=700,fontsize=11)
        fig.text(.54,.034,'Peak relative permittivity',ha='center')
        fig.text(.019,.47,'Empty-cavity Q',rotation=90,va='center')
        save(fig,name)
def coverage():
    rows=pick(read('grade_primary/results'),method='Split')+read('grade_hardware/results')
    labels=['F4','A10','A12','A20','Join','F16']
    x=np.arange(len(labels))
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.44))
    fig.subplots_adjust(left=.065,right=.98,bottom=.18,wspace=.225,top=.755)
    fig.text(.01,.973,'Same inverse method, different accessible port blocks',va='top',fontsize=16,weight=700)
    fig.text(.01,.89,'Measured off-diagonal pairs     6 / 120       •       60 / 120       •       72 / 120       •       120 / 120 for the last three layouts',fontsize=9.5)
    ax=axes[0];tag(ax,'a   Coverage and joint success')
    for d,key,l,c in [(-.19,'waves','Both waves',blue),(.19,'passed','All four gates',teal)]:
        h=[sum(arr(pick(rows,layout=s),key)) for s in labels]
        bars=ax.bar(x+d,h,width=.36,color=c,label=l)
        ax.bar_label(bars,fmt='%d',fontsize=8.3,padding=1)
    ax.set(ylim=(0,15.8),yticks=[0,3,6,9,12],ylabel='Objects out of 12')
    ax.legend(fontsize=8,ncol=2,loc='upper left')
    ax=axes[1];tag(ax,'b   Hidden waves and fine-grid contrast')
    for key,l,c in [('H1','H1',blue),('H2','H2',gold),('fine_rel','Contrast',navy)]:
        y=[med(pick(rows,layout=s),key) for s in labels]
        ax.semilogy(x,y,'o-',label=l,color=c)
    ax.set(ylabel='Median relative error');ax.legend(ncol=3,fontsize=8,loc='best')
    for a in axes:a.set_xticks(x,labels=['Fixed 4','10 slots','12 slots','20 slots','Joined','Full 16'],rotation=18)
    save(fig,'coverage')


def phase3d():
    r=read('grade_phase/results')
    fig=plt.figure(figsize=(13,5.9))
    fig.text(.015,.975,'Success across the measurement volume',fontsize=17,weight='bold',va='top')
    fig.text(.015,.893,'Each site represents four shapes. A larger, darker marker means more joint passes.',fontsize=10)
    cmap=['#fff','#aadbd1','#63bbb6','#197e7c','#153752']
    for j,m in enumerate(['DBIM','CIE','Split']):
        ax=fig.add_subplot(1,3,j+1,projection='3d',computed_zorder=False)
        ax.view_init(elev=23,azim=-55)
        ax.set_box_aspect((1.1,1,1.4))
        for k,s in enumerate([40,50,60,70,np.inf]):
            for b,q in enumerate([30,100,300,1000]):
                ax.plot([0,3],[b,b],[k,k],color='#bdccd1',lw=.55,zorder=0)
                for i,e in enumerate([4,6,9,12]):
                    count=int(sum(arr(pick(r,q=q,snr=s,eps=e,method=m),'passed')))
                    ax.scatter(i,b,k,s=[12,25,38,60,86][count],fc=cmap[count],
                               ec='#99b1bc' if not count else navy,lw=.6,depthshade=False,zorder=2)
        ax.set_xticks(range(4),labels=['4','6','9','12']);ax.set_yticks(range(4),labels=['30','100','300','1k'])
        ax.set_zticks(range(5),labels=['40','50','60','70',r'$\infty$'])
        ax.tick_params(pad=0);ax.set_xlabel('Peak permittivity',labelpad=0);ax.set_ylabel('Q',labelpad=1)
        ax.set_zlabel('SNR  (dB)',labelpad=0)
        ax.set_title(names[m],pad=0,color=palette[m]);ax.grid(False)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.pane.fill=False
    fig.subplots_adjust(left=0,right=.976,top=.818,bottom=.16,wspace=.05)
    fig.legend(handles=[Line2D([],[],marker='o',markersize=[4,5,6,8,10][i],lw=0,
            markeredgecolor=gray,markerfacecolor=c,label=str(i)+' / 4') for i,c in enumerate(cmap)],loc='lower center',ncol=5)
    save(fig,'lattice')

if __name__=='__main__':
    mechanism();above();direction();trajectories();coverage();phase();phase3d()
    for p in (6,9,12):volumes(p)
