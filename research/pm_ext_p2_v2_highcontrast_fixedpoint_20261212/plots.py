"""Publication figures. All curves are measured, except explicitly analytic surfaces."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FixedLocator
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
ART=D.parents[1]/'.artifacts'/D.name
FIG=D/'figures'
FIG.mkdir(exist_ok=True)
R=D/'results'
TEAL='#007561'; BLUE='#225c95'; RUST='#bc4f21'; GOLD='#bd810c'; INK='#152c41'; VIOLET='#744b92'
GREY='#637482'; CLOUD='#dde5e8'
def style():
    mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#728492',
        'axes.linewidth':.7,'axes.titleweight':'bold','axes.titlelocation':'left',
        'font.size':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.titlesize':10,
        'axes.labelsize':9,'axes.labelpad':4,'legend.frameon':False,'legend.fontsize':8,
        'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.labelcolor':INK,
        'axes.titlecolor':INK,'figure.facecolor':'white','lines.linewidth':1.65,'lines.markersize':4,
        'axes.grid':False,'grid.color':CLOUD,'grid.linewidth':.55,'axes.axisbelow':True,
        'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
style()
def save(f,name):
    for ext in ('pdf','png'):
        f.savefig(FIG/(name+'.'+ext),bbox_inches='tight',pad_inches=.09,dpi=270)
    plt.close(f)
def read(path):return list(csv.DictReader(Path(path).open()))
def data(rows,k):return np.array([float(r[k]) for r in rows])
def sub(rows,**kw):return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
def title(ax,t):ax.set_title(t,pad=10)
def phase():
    f=plt.figure(figsize=(9.2,5.85))
    gs=f.add_gridspec(2,3,width_ratios=[1,1,1.05],wspace=.33,hspace=.52)
    q,x=np.meshgrid(np.geomspace(5,2000,230),np.linspace(1,11,160))
    r=x/(1+.6*x)
    cmap=LinearSegmentedColormap.from_list('phase',[(0.,TEAL),(.36,'#a5d4c4'),(.5,'#f8f8ef'),(.62,'#f9ca95'),(.79,'#c85a29'),(1.,'#782238')])
    cm=TwoSlopeNorm(vmin=-.21,vcenter=0,vmax=2.5)
    top=[]
    for j,(w,t) in enumerate([(0.,'(a)  Dark or open'),(.4,'(b)  Bright,  $y=4$')]):
        ax=f.add_subplot(gs[0,j]);top.append(ax)
        rho=r*np.hypot(.60,.05/(.5/q+2*w*w))
        im=ax.pcolormesh(q,x,np.log10(rho),shading='auto',norm=cm,cmap=cmap,rasterized=True)
        if (rho>1).any():ax.contour(q,x,rho,levels=[1.],colors=[INK],linewidths=1.2)
        ax.set_xscale('log');ax.set(xlabel='Unloaded $Q$',ylim=(1,11),yticks=[1,3,5,7,9,11])
        ax.set_xticks([5,20,100,500,2000],labels=['5','20','100','500','2k'])
        if not j:ax.set_ylabel(r'Contrast $\chi$')
        title(ax,t)
        ax.scatter(500,10,s=39,facecolor='white',edgecolor=INK,linewidth=1.2)
        ax.annotate('71.434' if not j else '0.8856',(500,10),xytext=(-10,-18),ha='right',
                 textcoords='offset points',fontsize=9,weight='bold',color='white' if not j else INK)
    ax=f.add_subplot(gs[0,2]);title(ax,'(c)  Coupling threshold')
    for chi,col in [(1,BLUE),(5,GOLD),(10,TEAL)]:
        g=q[0];crit=np.sqrt(np.maximum(0,(.05/np.sqrt(1/chi**2+1.2/chi)-.5/g)/2))
        ax.plot(g,crit,color=col,label=rf'$\chi={chi}$')
    ax.set_xscale('log');ax.set(xlabel='Unloaded $Q$',ylabel='Required $|w|$',ylim=(0,.32),xlim=(5,2000))
    ax.grid(axis='y');ax.legend(loc='lower right',ncols=1,fontsize=7,handlelength=1.6,borderpad=.2)
    ax.set_xticks([5,20,100,500,2000],labels=['5','20','100','500','2k'])
    bottom=f.add_subplot(gs[1,0])
    title(bottom,'(d)  Two coupled modes')
    y=np.r_[np.linspace(0,4/9,250),np.linspace(4/9,1.12,250)]
    a=y/(1+y/4);d=.001;b=.2;s=.05
    u=np.sqrt(np.maximum(0,b*b-(a/2)**2))
    v=d+a/2-np.sqrt(np.maximum(0,(a/2)**2-b*b))
    rho=10/7*np.where(a<=.4,np.sqrt(.6**2+(s*s+1.2*s*u)/(b*b+d*d+d*a)),np.hypot(.6,s/v))
    bottom.plot(y,rho,color=BLUE)
    bottom.axhline(1,c=INK,lw=.8,ls='--')
    bottom.scatter([4/9],[.927889],s=25,c=RUST,zorder=5)
    bottom.annotate(r'$y=4/9$',(4/9,.928),xytext=(46,14),textcoords='offset points',
            arrowprops=dict(arrowstyle='-',color=INK,lw=.7))
    bottom.set(xlabel='Real reference admittance',ylabel=r'$\rho(T)$',ylim=(.84,1.75),xlim=(0,1.12));bottom.grid(axis='y')
    ax=f.add_subplot(gs[1,1:])
    title(ax,r'(e)  Finite-step gain  ·  $Q=500$, $\chi=10$')
    powers=read(R/'power.csv')
    for label,name,col in [('critical',r'$y=4/9$    ·    minimum radius',RUST),
                              ('joint',r'$y=0.6+0.5i$    ·    joint criterion',TEAL)]:
        p=sub(powers,q=500,chi=10,design=label)
        a=data(p,'amp');k=data(p,'k')
        ax.semilogy(k,a,c=col,label=name)
        i=a.argmax();ax.scatter(k[i],a[i],s=24,c=col,zorder=5)
        ax.annotate(f'{a[i]:.2f}',(k[i],a[i]),xytext=((-7,11) if i<5 else (5,5)),textcoords='offset points',color=col,weight='bold')
    ax.axhline(1,c=INK,lw=.65,ls='--');ax.set(xlim=(0,48),ylim=(.02,7),xlabel='Iteration $k$',ylabel=r'$\|T^k\|_2$')
    ax.grid(axis='y');ax.legend(loc='lower left',borderpad=.15)
    pos0=top[0].get_position();pos1=top[1].get_position()
    cax=f.add_axes([pos0.x0,pos0.y1+.10,pos1.x1-pos0.x0,.019])
    cb=f.colorbar(im,cax=cax,orientation='horizontal',ticks=np.log10([.7,.9,1,3,10,30,100,300]))
    cb.set_ticklabels(['0.7','0.9','1','3','10','30','100','300'])
    cb.ax.tick_params(length=2,pad=2)
    cb.ax.set_title(r'CIE spectral radius $\rho$     ·     boundary at 1',fontsize=8.5,loc='left',pad=5)
    save(f,'phase')
def forward():
    base=read(R/'l4.csv')
    aa=read(R/'aa.csv');long=read(R/'aa24.csv')
    f,axs=plt.subplots(2,2,figsize=(9.15,5.85),gridspec_kw={'hspace':.49,'wspace':.23})
    groups=[(base,'DR','DR',GREY,'-'),(base,'scalar-DR','Global GCR(12)',GOLD,'-'),
            (aa,'Z','AA(6), variable $Z$',VIOLET,':'),(long,'Z','AA(24), variable $Z$',VIOLET,'-'),
            (base,'block-Z','Block GCR, variable $Z$',TEAL,'-'),
            (base,'block-I','Block GCR, identity',RUST,'--')]
    labels=['Eccentric core–shell','Hollow cube']
    cases=['eccentric_core_shell_high','hollow_cube_high']
    for j,case in enumerate(cases):
        ax=axs[0,j]
        title(ax,'('+chr(97+j)+')  '+labels[j]+'   ·   matched ports')
        for group,arm,label,col,ls in groups:
            t=sub(group,case=case,matched=1,**({'method':arm} if group is base else {'shift':arm}))
            y=data(t,'physical');k=data(t,'step')
            ax.plot(k[1:],y[1:],c=col,ls=ls,label=label)
            ax.scatter(k[-1],y[-1],s=15,facecolor=col if int(t[-1]['passed']) else 'white',edgecolor=col,zorder=4)
        ax.axhline(1e-8,ls=':',lw=.9,c=INK)
        ax.set(xscale='log',yscale='log',xlabel='16-column steps',xlim=(1,2700),ylim=(3e-10,3))
        ax.set_xticks([1,10,100,1000],labels=['1','10','100','1000'])
        ax.set_yticks(10.**np.arange(-8,1,2));ax.grid(axis='y')
        if not j:ax.set_ylabel('Restored VIE residual')
    axs[0,0].legend(loc='lower left',bbox_to_anchor=(-.09,1.18),ncols=3,handlelength=2.5,columnspacing=2.4)
    ax=axs[1,0];title(ax,'(c)  Time to the joint residual threshold')
    ids=['block-I','block-Z','AA','DR']
    for j,case in enumerate(cases):
        for i,arm in enumerate(ids):
            row=(sub(long,case=case,matched=1) if arm=='AA' else sub(base,case=case,matched=1,method=arm))[-1]
            run=float(row['solve_s']) if arm=='AA' else float(row['iter_s'])+float(row['audit_s'])
            setup=float(row['setup_s']);y=i+(j-.5)*.33
            col=[BLUE,TEAL][j]
            ax.barh(y,run,.29,color=col);ax.barh(y,setup,.29,left=run,color=col,alpha=.34)
            ax.text(run+setup+.07,y,f'{run+setup:.2f}',va='center',fontsize=7.1)
    ax.set_yticks(range(4),labels=['Block I','Block Z','AA(24)','DR'])
    ax.set(xlim=(0,8.35),ylim=(3.45,-.56),xlabel='L4 wall time incl. setup and audit (s)')
    ax.grid(axis='x')
    ax.legend([Line2D([],[],color=c,lw=4) for c in [BLUE,TEAL]],['Core–shell','Hollow'],loc='upper right',borderpad=0)
    ax=axs[1,1];title(ax,'(d)  Wave contraction margin')
    rows=sub(aa,step=0)
    for n,case in enumerate(cases):
        for m in [0,1]:
            i=n*2+m
            u=[float(sub(rows,case=case,matched=m,shift=z)[0]['gap']) for z in ('unit','Z')]
            ax.plot([i,i],u,c=GREY,lw=1.2)
            for k in (0,1):ax.scatter(i,u[k],c=[BLUE,TEAL][k],s=36,zorder=5,marker=['o','D'][k])
    ax.set_xticks(range(4),labels=['Shell\nopen','Shell\nmatched','Hollow\nopen','Hollow\nmatched'])
    ax.set(ylabel=r'$1-\|T_{\rm DR}\|_2^2$',ylim=(0,.034),xlim=(-.45,3.45))
    ax.legend([Line2D([],[],marker=m,ls='none',color=c,ms=5) for m,c in [('o',BLUE),('D',TEAL)]],
              ['$Z=iI$','Variable $Z$'],loc='upper center',ncols=2,borderpad=0)
    ax.grid(axis='y')
    save(f,'forward')
if __name__=='__main__':phase();forward()
