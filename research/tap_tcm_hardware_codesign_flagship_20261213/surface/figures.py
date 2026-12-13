"""True vector art. Every marker is one of the same six independent shapes."""
from common import *
from fit import ARMS
from score import sealed
from fft_vie import occupied
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter,FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap,Normalize
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':8.5,
 'axes.titleweight':'bold','axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,
 'axes.labelsize':7.25,'xtick.labelsize':6.6,'ytick.labelsize':6.6,'xtick.major.width':.55,
 'ytick.major.width':.55,'xtick.major.size':2.4,'ytick.major.size':2.4,'lines.linewidth':1.1,
 'pdf.fonttype':42,'svg.fonttype':'none','axes.labelcolor':'#192737','text.color':'#192737',
 'axes.edgecolor':'#72818e','xtick.color':'#405260','ytick.color':'#405260','mathtext.fontset':'stixsans'})
ink='#152b40';blue='#12628d';red='#be4d24';teal='#00776a';violet='#734b8f';grey='#76808a'
colors=dict(S6=blue,V16=red,P6=grey,C6=violet,T6=teal)
names=('S1','S2')
def read(file):
    return list(csv.DictReader((DATA/(file+'.csv')).open()))
def vec(rows,k,**filters):
    return np.array([float(r[k]) for r in rows if all(r[t]==v for t,v in filters.items())])
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'))
    fig.savefig(FIG/(name+'.png'),dpi=218)
    plt.close(fig)
def polish(ax):
    ax.grid(axis='y',color='#d8e2e7',linewidth=.5,zorder=-10)
    ax.set_axisbelow(True)
def logpct(ax):
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:('%g'%y) if y>=.001 else r'$10^{%d}$'%round(np.log10(y))))
    ax.yaxis.set_minor_formatter(NullFormatter())
    polish(ax)
def marker(c,label,m='o',ls='-'):
    return Line2D([],[],color=c,label=label,marker=m,lw=1.05,ms=4,mec='white',mew=.3,linestyle=ls)
def pencil(ax,x,y,color,m='o',ls='-',fill=True):
    ax.plot(x,y,ls,color=color,lw=1.1,marker=m,ms=3.8,mew=.5,mec=color if not fill else 'white',
            mfc=color if fill else 'white')
def invariant():
    fig,grid=plt.subplots(2,3,figsize=(7.1,4.55),gridspec_kw={'width_ratios':[1.0,.97,1.05]})
    fig.subplots_adjust(left=.084,right=.987,top=.895,bottom=.129,hspace=.53,wspace=.39)
    for i,name in enumerate(names):
        a,b,c=grid[i]
        ar=load(DATA/(name+'_invariants.npz')); vals=read(name+'_invariants'); rows=read(name+'_forward')
        a.set_title(f'({"ad"[i]})   {name}    ·    Object 01',loc='left')
        for kind,col,m in [('strip',blue,'o'),('point',red,'s')]:
            sig=la.svdvals(ar[IDS[0]+'_'+kind])
            pencil(a,np.arange(1,13),sig,col,m,ls='-' if kind=='strip' else '--')
        a.set_yscale('log')
        a.set_xticks([1,3,6,9,12]);a.set_ylabel(r'$s_i(C)$');a.set_xlabel('Singular value index')
        a.yaxis.set_major_locator(LogLocator(numticks=5))
        a.set_ylim(1.8e-5,1.8)
        polish(a)
        b.set_title(f'({"be"[i]})   {name}    ·    Lossless bound',loc='left')
        delta=vec(vals,'relative',reference='PMCHWT8')
        physical=vec(vals,'full_rel',reference='PMCHWT8')
        for v,col,m in [(delta,teal,'o'),(physical,violet,'s')]:
            b.scatter(np.arange(6),100*v,s=15,color=col,marker=m,zorder=3,linewidth=.45,edgecolor='white')
        b.set_xticks(np.arange(6),[f'{j:02d}' for j in range(1,7)]); b.set_xlabel('Object');b.set_ylabel('Relative floor (%)')
        logpct(b)
        b.set_ylim(.12,70)
        c.set_title(f'({"cf"[i]})   {name}    ·    Point model',loc='left')
        for j,kind in enumerate(('P8','C8','T8')):
            v,t=100*vec(rows,'total',kind=kind),100*vec(rows,'all',kind=kind)
            c.plot([j-.14,j+.14],[v,t],color='#b9c4cd',lw=.75)
            c.scatter(j-.14+np.linspace(-.035,.035,6),v,color=blue,s=11,edgecolor='white',linewidth=.35,zorder=3)
            c.scatter(j+.14+np.linspace(-.035,.035,6),t,color=red,s=11,marker='s',edgecolor='white',linewidth=.35,zorder=3)
        c.set_xticks([0,1,2],['Raw','Offset','Passive']); c.set_xlabel('Empty matching rule')
        c.set_ylabel('Full-port error (%)');c.set_xlim(-.45,2.45)
        c.set_ylim(.8,1200)
        logpct(c)
    for x,handles in [(.188,[marker(blue,'Strip'),marker(red,'Point','s','--')]),
                      (.51,[marker(teal,'Canonical','o',''),marker(violet,'50 Ω','s','')]),
                      (.848,[marker(blue,r'Total $S$','o',''),marker(red,r'Target $\Delta S$','s','')])]:
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(x,.996),ncol=2,fontsize=7,frameon=False,
                   columnspacing=.9,handlelength=1.5,handletextpad=.35)
    save(fig,'lossless')
def surface():
    fig,grid=plt.subplots(2,3,figsize=(7.1,4.45),gridspec_kw={'width_ratios':[1.1,1.,1.]})
    fig.subplots_adjust(left=.082,right=.987,top=.895,bottom=.124,hspace=.56,wspace=.42)
    for i,name in enumerate(names):
        rows=read(name+'_forward')
        inv=read(name+'_scores')
        a,b,c=grid[i]
        a.set_title(f'({"ad"[i]})   {name}   ·   Forward',loc='left')
        labs=['S4','S6','V12','V16','V16_fill']
        for j,kind in enumerate(labs):
            v=100*vec(rows,'train',kind=kind)
            col=blue if j<2 else red
            a.scatter(j+np.linspace(-.22,.22,len(v)),v,color=col,s=12.5,marker='o' if j<2 else 's',zorder=3,edgecolor='white',linewidth=.45)
            a.plot([j-.32,j+.32],[np.median(v)]*2,'-',color=ink,lw=1.45,zorder=3)
        a.set_xticks(np.arange(5),['S4','S6','V12','V16','Fill']);a.set_ylabel(r'Active $\Delta S$ error (%)')
        a.set_xlabel('Dielectric model')
        a.set_ylim(.00007,16)
        logpct(a)
        for j,(ax,k,label,title) in enumerate([(b,'chi',r'Material $L^2$ error','Reconstruction'),(c,'held_rel',r'Hidden $\Delta S$ error (%)','Prediction')]):
            ax.set_title(f'({"becf"[2*j+i]})   {name}   ·   {title}',loc='left')
            for t,arm in enumerate(('S6','V16','C6','T6')):
                v=vec(inv,k,arm=arm)*(100 if j else 1)
                ax.scatter(t+np.linspace(-.18,.18,6),v,color=colors[arm],s=14,
                         edgecolor='white',linewidth=.4,marker=['o','s','^','D'][t],zorder=3)
                ax.plot([t-.28,t+.28],[np.median(v)]*2,'-',lw=1.4,color=ink,zorder=3)
            ax.set_xticks(range(4),['S6','V16','C6','T6']);ax.set_ylabel(label);ax.set_xlim(-.45,3.45)
            ax.set_xlabel('Inverse model')
            if j:
                ax.set_ylim(.13,1500)
                logpct(ax)
            else:
                ax.set_ylim(0,4.45)
                polish(ax)
    handles=[marker(blue,'Finite strips · PMCHWT','o',''),marker(red,'Finite strips · FFT-VIE','s',''),
             marker(violet,'Point · offset','^',''),marker(teal,'Point · passive','D',''),
             Line2D([],[],color=ink,label='Median',lw=1.45)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.994),ncol=5,frameon=False,
               fontsize=7,columnspacing=1.,handlelength=1.2,handletextpad=.35)
    save(fig,'surface_vs_vie')
def atlas(name,pdf):
    cmap=LinearSegmentedColormap.from_list('solid',['#eff4f5','#a5d8d4','#37a29d','#156886','#172f55'])
    norm=Normalize(1,5)
    banks=sealed(name)
    x=np.linspace(-.12,.12,155)
    y,z=np.meshgrid(x,x)
    grid=np.stack((y,z),axis=-1).reshape(-1,2)
    panels=['Truth','S6','V16','Steps','C6','T6']
    for i,key in enumerate(IDS):
        t=load(OFFLINE/(name+'_'+key+'.npz'))
        truth=t['p']
        fig,axes=plt.subplots(3,len(panels),figsize=(7.1,4.14))
        fig.subplots_adjust(left=.059,right=.992,bottom=.142,top=.85,wspace=.035,hspace=.035)
        fig.text(.059,.949,f'{name}   /   Star {i+1:02d}',fontsize=10,weight='bold')
        fig.text(.989,.949,'Common planes through the true center   •   3 GHz',fontsize=7.4,ha='right')
        for a,(u,v) in enumerate([(0,1),(0,2),(1,2)]):
            q=np.repeat(truth[None,2:5],len(grid),axis=0)
            q[:,[u,v]]=grid
            def signed(p):
                d=q-p[2:5]
                r=la.norm(d,axis=1)
                g,_=shape(d/np.maximum(1e-14,r[:,None]),p)
                return (p[1]*g-r).reshape(y.shape)
            ideal=signed(truth)
            for j,arm in enumerate(panels):
                ax=axes[a,j]
                if not a:
                    ax.set_title(arm,fontsize=7.5,pad=4)
                if not j: ax.set_ylabel(['XY','XZ','YZ'][a],labelpad=4)
                if arm=='Truth':p,e=truth,t['eps']
                else:
                    b=banks['V16' if arm=='Steps' else arm]
                    p,e=b['geometry'][i],b['eps'][i]
                col=cmap(norm(e.real))
                ax.set_facecolor(cmap(0))
                if arm=='Steps':
                    n=16;h=.24/n
                    axis=3-u-v
                    ss=np.take(occupied(n,p),int((truth[2+axis]+.12)/h),axis=axis)
                    for uu,vv in np.argwhere(ss):
                        ax.add_patch(mpl.patches.Rectangle((-.12+h*uu,-.12+h*vv),h,h,facecolor=col,edgecolor=col,lw=.13))
                else:
                    mask=signed(p)
                    ax.contourf(y,z,mask.astype(float),levels=(0.,1.),colors=[col],antialiased=False)
                ax.contour(y,z,ideal,levels=(0.,),colors=['white'],linewidths=1.05)
                ax.contour(y,z,ideal,levels=(0.,),colors=['#132732'],linewidths=.55)
                ax.set_aspect('equal')
                ax.set_xlim(-.12,.12);ax.set_ylim(-.12,.12);ax.set_xticks([]);ax.set_yticks([])
                for s in ax.spines.values():s.set_visible(False)
        fig.text(.059,.052,'Black line traces the true boundary',fontsize=7.2)
        fig.text(.498,.052,r'Relative permittivity $\epsilon^\prime$',fontsize=7.2)
        cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.702,.059,.284,.024]),orientation='horizontal')
        cb.solids.set_rasterized(False)
        cb.set_ticks(np.arange(1,6))
        pdf.savefig(fig)
        if not i:
            fig.savefig(FIG/(name+'_star.pdf'))
            fig.savefig(FIG/(name+'_star.png'),dpi=218)
        plt.close(fig)
def commonread():
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.75))
    fig.subplots_adjust(left=.083,right=.985,bottom=.19,top=.77,wspace=.18)
    for j,name in enumerate(names):
        ax=axes[j]
        rows=read(name+'_common')
        fitted=read(name+'_scores')
        for k,a in enumerate(['S6','V16']):
            x=np.arange(1,7)+.2*(k-.5)
            y=100*vec(fitted,'held_rel',arm=a)
            z=100*vec(sorted(rows,key=lambda r:r['id']),'held',fitted=name,arm=a)
            col=blue if not k else red
            ax.vlines(x,y,z,color=col,linewidth=1.1,zorder=2)
            ax.scatter(x,y,s=23,facecolors='white',edgecolors=col,marker='o',linewidth=.9,zorder=3)
            ax.scatter(x,z,s=19,color=col,marker='x',linewidth=1.15,zorder=4)
        ax.set_xlim(.6,6.4);ax.set_ylim(0,2.65)
        ax.set_xticks(np.arange(1,7),[f'{n:02d}' for n in range(1,7)])
        ax.set_xlabel('Object')
        ax.set_title(f'({"ab"[j]})   {name}   ·   Unseen eight-port block',loc='left')
        if not j: ax.set_ylabel(r'Hidden $\Delta S$ error (%)')
        polish(ax)
    handles=[Line2D([],[],color=blue,label='S6 estimate',lw=1.8),Line2D([],[],color=red,label='V16 estimate',lw=1.8),
        Line2D([],[],color=ink,mfc='white',ls='',marker='o',ms=4.5,label='Native prediction'),
        Line2D([],[],color=ink,ls='',marker='x',ms=4.5,label='S8 replay')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=4,frameon=False,
               fontsize=7,columnspacing=1.7,handlelength=1.6,handletextpad=.5)
    save(fig,'common_readout')
if __name__=='__main__':
    invariant()
    surface()
    commonread()
    with PdfPages(FIG/'sections.pdf') as pdf:
        for n in names:atlas(n,pdf)

