"""Common-limit orthogonal material sections, occupancies, held waves and information."""
from pathlib import Path
import csv,json,os
from b_model import RUN, HERE, BASE, FREQ, CASES, debye
from fisher import fisher
os.environ.setdefault("MPLCONFIGDIR",str(RUN.parent/'mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

OUT=HERE/'figures'
INK='#172e47'
TEAL='#007e74'
RED='#b94832'
BLUE='#346eac'
GRAY='#56697e'
NAMES=['High-loss core','Air cavity','Two inclusions','Weak dispersion']
METHODS=['const','ind','debye']
LABELS=['Constant','Independent','Debye']
COLORS=[BLUE,RED,TEAL]
W=1.25*299792458e3/(3e9*np.sqrt(BASE))
plt.rcParams.update({'font.size':9,'text.color':INK,'axes.labelcolor':INK,'xtick.color':GRAY,
    'ytick.color':GRAY,'axes.edgecolor':'#96a7b9','axes.titleweight':'bold','axes.titlesize':10,
    'axes.linewidth':.65,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,
    'font.family':'DejaVu Sans','legend.frameon':False,'lines.linewidth':1.55})
def data(file):
    with (HERE/'evidence'/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.075)
    plt.close(fig)
def clean(ax):
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#dae2ea',lw=.6)
def compare():
    rows=data('b_scores')
    fig,axs=plt.subplots(2,2,figsize=(8.35,5.48))
    fig.subplots_adjust(top=.856,wspace=.27,hspace=.45)
    for j,(ax,k,label) in enumerate(zip(axs.ravel(),['h1_sigma','h2_sigma','mat24','vol30'],
                ['Hidden probes, four fitted frequencies','Active ports, unseen 4.6 GHz',
                 r'Complex contrast, $24^3$ reference',r'Volume ratio, 3 GHz'])):
        ax.set_title(f'({chr(97+j)})  {label}',loc='left',pad=9)
        for i,(m,n,c) in enumerate(zip(METHODS,LABELS,COLORS)):
            q=np.array([float(r[k]) for r in rows if r['method']==m])
            ax.bar(np.arange(4)+(i-1)*.233,q,width=.213,color=c,label=n)
        if j<2 or j==3:
            ax.axhline(1,lw=.9,ls='--',color=INK)
        ax.set(ylabel=[r'RMS / $\sigma_c$',r'RMS / $\sigma_c$',r'Relative $L_2$','Estimate / reference'][j],
               xticks=np.arange(4),xticklabels=['d1 · Core','d2 · Cavity','d3 · Pair','d4 · Weak'])
        ax.set_ylim(0,[15,12,1.,2.2][j])
        clean(ax)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.51,1))
    save(fig,'b_waves')

def spectra():
    fig,(a,b)=plt.subplots(1,2,figsize=(8.2,2.98))
    fig.subplots_adjust(wspace=.34)
    f=np.geomspace(.001,2.9,140)
    q=[fisher([3-x/2,3+x/2]) for x in f]
    a.fill_between(f,[e['lower'] for e in q],[e['upper'] for e in q],color='#c7e8de',label='Analytic bounds')
    a.loglog(f,[e['kappa'] for e in q],color=TEAL,label='Two frequencies')
    a.scatter([1.8],[fisher(FREQ[:4])['kappa']],color=RED,s=30,zorder=6,label='Four frequencies in B')
    a.set(xlabel='Frequency separation (GHz)',ylabel='Fisher condition number')
    a.legend(fontsize=7.6)
    a.set_title('(a)  Single voxel, equal weights',loc='left')
    a.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
    with np.load(HERE/'evidence/fisher_spectra.npz') as z:
        for k,lab,c in [('full','3,000 unknowns',BLUE),('dct27','81 cosine coefficients',RED)]:
            sv=z[k]
            b.loglog(np.arange(1,len(sv)+1),sv,color=c,label=lab)
    b.axhline(1,ls='--',color=INK,lw=.9)
    b.text(1.3,.095,'Unit noise',fontsize=7.3)
    b.set(xlabel='Index',ylabel='Whitened singular value',ylim=(1e-9,1e2))
    b.set_title('(b)  Coded array at the empty bath',loc='left')
    b.legend(loc='lower left',fontsize=7.3)
    for ax in (a,b):clean(ax)
    save(fig,'fisher')

def section(arr,axis,index):
    return np.take(arr,index,axis=axis).T

def reference(case):
    with np.load(RUN/'vault'/(case+'.npz')) as z:
        theta=z['theta24']
        idx=np.rint(np.mean(np.argwhere(z['roi24']),axis=0)).astype(int)
    pred={}
    for m in METHODS:
        with np.load(RUN/'predictions'/f'{case}_{m}.npz') as z:
            pred[m]=z['eps'][1]
            if m=='debye':fit=z['theta']
    return theta,fit,[debye(theta,3.),*pred.values()],idx

def sections(case,title):
    theta,fit,eps,idx=reference(case)
    dims=[(2,'xy'),(1,'xz'),(0,'yz')]
    fig,axs=plt.subplots(3,6,figsize=(9.5,5.24))
    fig.subplots_adjust(left=.08,right=.97,bottom=.10,top=.85,wspace=.06,hspace=.055)
    fig.text(.081,.958,f'{case}   /   {title}',fontweight='bold',fontsize=12)
    fig.text(.965,.956,'Fine reference  ·  Debye reconstruction',ha='right',fontsize=9,color=GRAY)
    for j,(name,cmap,norm) in enumerate([(r'$\epsilon_\infty$','viridis',Normalize(1,38)),
               (r'$\Delta\epsilon$','viridis',Normalize(0,53)),(r'$\sigma_s$  (S/m)','magma',Normalize(0,3.45))]):
        for col,vol in enumerate((theta[j],fit[j])):
            for i,(axis,plane) in enumerate(dims):
                a=axs[i,j*2+col]
                im=a.imshow(section(vol,axis,idx[axis]//(1+col)),origin='lower',cmap=cmap,norm=norm,
                            interpolation='nearest',extent=(-W/2,W/2,-W/2,W/2))
                if i==0:a.set_title([r'Ref. $24^3$',r'Fit $12^3$'][col],fontsize=8.8,pad=5)
                if j==0 and col==0:
                    loc=W*((idx[axis]+.5)/24-.5)
                    a.set_ylabel(f'{plane}   /   {"xyz"[axis]} = {loc:+.1f} mm',fontsize=8.1)
                a.set(xticks=[],yticks=[])
                for sp in a.spines.values():sp.set_visible(False)
        l,r=axs[2,j*2].get_position().x0,axs[2,j*2+1].get_position().x1
        cax=fig.add_axes([l+.012,.062,r-l-.024,.018])
        bar=fig.colorbar(im,cax=cax,orientation='horizontal')
        bar.ax.tick_params(labelsize=7.6,pad=1.3,length=2)
        bar.set_label(name,fontsize=10,labelpad=1)
    save(fig,'sections_'+case)
    fig,axs=plt.subplots(3,4,figsize=(6.2,5.16))
    fig.subplots_adjust(left=.085,right=.94,bottom=.1,top=.83,wspace=.045,hspace=.052)
    fig.text(.085,.952,f'{case}   /   {title}',fontsize=11,fontweight='bold')
    fig.text(.937,.952,'Real permittivity at 3 GHz',ha='right',color=GRAY,fontsize=8)
    for j,v in enumerate(eps):
        for i,(axis,plane) in enumerate(dims):
            a=axs[i,j]
            im=a.imshow(section(v.real,axis,idx[axis]//(1+int(j>0))),origin='lower',cmap='RdBu_r',
                        norm=TwoSlopeNorm(16,1,70),interpolation='nearest')
            if not i:a.set_title(['Reference',*LABELS][j],fontsize=8.7)
            if not j:a.set_ylabel(plane)
            a.set(xticks=[],yticks=[])
            for sp in a.spines.values():sp.set_visible(False)
    ca=fig.add_axes([.2,.045,.63,.019])
    fig.colorbar(im,cax=ca,orientation='horizontal',ticks=[1,8,16,26,40,55,70])
    save(fig,'permittivity_'+case)

def volume():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=plt.figure(figsize=(8.6,8.7))
    fig.subplots_adjust(wspace=.0,hspace=.12,top=.92,bottom=.05,left=.12,right=.985)
    rows=data('b_scores')
    for i,case in enumerate(CASES):
        eps=reference(case)[2]
        for j,v in enumerate(eps):
            a=fig.add_subplot(4,4,4*i+j+1,projection='3d',proj_type='ortho')
            n=len(v)
            filled=abs(v-BASE)>=.30*BASE
            # Draw only exterior voxel faces. All volumes use the same physical scale.
            coords=np.linspace(-.5,.5,n+1)
            edges=np.meshgrid(coords,coords,coords,indexing='ij')
            colors=np.where(v.real>BASE,TEAL,BLUE)
            a.voxels(*edges,filled,facecolors=colors,edgecolor=(1,1,1,.35),linewidth=.19,shade=True)
            a.view_init(elev=26,azim=-62)
            a.set_box_aspect((1,1,1),zoom=1.065)
            a.set(xlim=(-.466,.466),ylim=(-.466,.466),zlim=(-.466,.466))
            a.set_axis_off()
            if i==0:a.set_title(['Reference',*LABELS][j],pad=1)
            if not j:a.text2D(-.03,.55,case,transform=a.transAxes,ha='right',fontsize=11,fontweight='bold')
            r=next(r for r in rows if r['case']==case and r['method']==METHODS[j-1])
            val=float(r['est_mm3' if j else 'ref_mm3'])
            a.text2D(.5,-.012,f'{val:.0f} mm³',transform=a.transAxes,ha='center',fontsize=8)
    fig.legend(handles=[Line2D([],[],marker='s',ls='',color=c,label=t) for c,t in [
        (TEAL,r'Re $\epsilon_r$ above bath'),(BLUE,r'Re $\epsilon_r$ below bath')]],
        loc='lower center',bbox_to_anchor=(.55,-.008),ncol=2)
    save(fig,'occupancy')

def bias():
    raw=data('b_check_dispersion')
    fig,axs=plt.subplots(1,3,figsize=(8.4,2.83),sharey=True)
    fig.subplots_adjust(wspace=.20,top=.74)
    for ax,key,title in zip(axs,('coded_sigma','h1_sigma','h2_sigma'),('Training waves','Hidden probes','Unseen 4.6 GHz')):
        for i,(n,sub,c,label) in enumerate([('24','constant',BLUE,'Constant'),('24','ohmic',RED,'Ohmic'),('','grid',TEAL,'Grid change')]):
            q=[float(r[key]) for r in raw if r['substitution']==sub and (not n or r['n']==n)]
            assert len(q)==4
            ax.bar(np.arange(4)+.24*(i-1),q,width=.22,color=c,label=label)
        ax.axhline(1,color=INK,lw=.85,ls='--')
        ax.set(xticks=np.arange(4),xticklabels=CASES,ylim=(0,7.1))
        ax.set_title(title,loc='left',pad=6)
        clean(ax)
    axs[0].set_ylabel(r'Clean change / $\sigma_c$')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.52,.98))
    save(fig,'controls')

if __name__=='__main__':
    assert json.loads((RUN/'sealed.json').read_text())['complete']
    OUT.mkdir(exist_ok=True)
    compare()
    spectra()
    for case,name in zip(CASES,NAMES):sections(case,name)
    bias()
    volume()

