"""All artwork uses PDF vector primitives and embedded text. No rasterized mesh."""
from study import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.patches import Rectangle,Polygon
from matplotlib.collections import PolyCollection
from itertools import product
from functools import lru_cache
N,T,V,O='#163F6B','#0D7A67','#C44536','#C98A2C'
D,gray,grid='#132D43','#526B7F','#DDE6EB'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.1,'axes.titlesize':9,
 'axes.titleweight':'bold','axes.titlecolor':D,'axes.labelcolor':D,'text.color':D,'xtick.color':gray,
 'ytick.color':gray,'axes.edgecolor':'#9AB0BD','axes.spines.right':False,'axes.spines.top':False,
 'axes.linewidth':.65,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'xtick.major.size':2.6,
 'ytick.major.size':2.6,'legend.frameon':False,'legend.fontsize':7.2,'pdf.fonttype':42,
 'svg.fonttype':'none','lines.solid_capstyle':'round','axes.unicode_minus':True,'savefig.facecolor':'white'})
@lru_cache(None)
def rows(filename):return cb.csvread(DATA/(filename+'.csv'))
def subset(k,**labels):
    return [r for r in rows(k) if all(r[col]==str(val) for col,val in labels.items())]
def one(k,**labels):
    lst=subset(k,**labels);assert len(lst)==1,(k,labels,len(lst))
    return lst[0]
def save(fig,name):
    for ext in ('pdf','svg'):
        fig.savefig(FIG/(name+'.'+ext),bbox_inches='tight',pad_inches=.065,metadata={'Creator':'Paper B · Maxwell laboratory'})
    plt.close(fig)
def tag(ax,k,text):
    ax.set_title('('+k+')  '+text,loc='left',pad=8)
def axes(ax,x=False):
    ax.set_axisbelow(True);ax.grid(axis='x' if x else 'y',lw=.48,color=grid)
def legend(fig,entries,y=1.,col=None):
    art=[Line2D([],[],c=c,lw=1.55,ls=ls,label=s) for s,c,ls in entries]
    fig.legend(handles=art,ncol=col or len(entries),loc='lower center',bbox_to_anchor=(.5,y),columnspacing=1.75)
def geometry():
    fig,axs=plt.subplots(2,4,figsize=(8,4.45));fig.subplots_adjust(wspace=.06,hspace=.21,left=.02,right=.98,top=.94,bottom=.08)
    theta,phi=np.deg2rad([35,23]);view=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta)*np.sin(phi),np.cos(theta)*np.sin(phi),np.cos(phi)]])
    depth=np.cross(*view)
    def cube(ext):return np.array(list(product(*[(-a,a) for a in ext])))
    def seg(ax,cc,st,width,color):
        for i,p in enumerate(cc):
            for j in range(i):
                if sum(cc[j]!=p)==1:ax.plot(*(np.stack([p,cc[j]])@view.T).T,ls=st,lw=width,c=color,zorder=1)
    for j,(n,ax) in enumerate(zip(LAYOUTS,axs.ravel())):
        ax.set_aspect('equal');ax.axis('off')
        seg(ax,cube([.38,.33,.28]),'-',.6,'#ADC0CC')
        gg=geo(n);p,u,w=d.stations(gg)
        if gg.get('roof',0):
            for q in cube([.38,.33,.28]):
                if q[2]>0:ax.plot(*(np.stack([[0,0,.28+gg['roof']],q])@view.T).T,c='#9DB6C6',lw=.45)
        seg(ax,cube([.12,.12,.12]),'--',.5,N)
        for i in np.argsort(p@depth):
            poly=np.array([p[i]+s*.15*u[i]+t*.012*w[i] for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]])
            c=O if i in d.active else T
            ax.add_patch(Polygon(poly@view.T,closed=True,color=c,lw=.48,zorder=3))
            ax.plot(*(view@p[i]),'o',ms=2.4,mec='white',mew=.4,c=c,zorder=4)
        ax.set_xlim(-.525,.525);ax.set_ylim(-.47,.515)
        ax.text(.02,.98,n,transform=ax.transAxes,va='top',fontsize=10.5,color=N,weight='bold')
    legend(fig,[('Driven strip',O,'-'),('Loaded strip',T,'-'),('Material region',N,'--')],-.02)
    save(fig,'layouts')
def spectrum():
    from spectra import dataset
    fig,axs=plt.subplots(2,2,figsize=(7.6,4.9))
    fig.subplots_adjust(hspace=.40,wspace=.24,top=.90,bottom=.105,left=.09,right=.985)
    for i,bg in enumerate(['empty','sphere']):
        for k,mode in enumerate(['total','odd']):
            ax=axs[i,k];axes(ax)
            tag(ax,'abcd'[2*i+k],('Empty cavity' if i==0 else 'Calibration sphere')+'  /  '+('full space' if k==0 else 'odd subspace'))
            for solver,style in [('RWG','-'),('L4','--'),('C3',':')]:
                for n,c in [('S1',N),('S2',T)]:
                    if n=='S1' and mode=='odd':continue
                    z=dataset(n,solver,'plan')[bg+'_'+mode][:110]
                    ax.semilogy(np.arange(1,len(z)+1),z,c=c,ls=style,lw=1.4 if solver!='C3' else 1.8)
            ax.axhline(1,c=V,lw=.95,alpha=.9)
            ax.set_ylim(.019,1e4);ax.set_yticks([.1,1,10,100,1000]);ax.set_xlim(1,110)
            if k==0:ax.set_ylabel('Singular value  /  σ')
            if k==1:ax.text(.04,.064,'S1 odd rank = 0',color=N,transform=ax.transAxes,fontsize=7.4)
            if i:ax.set_xlabel('Mode index')
            ax.set_xticks([1,20,40,60,80,100])
    legend(fig,[('S1',N,'-'),('S2',T,'-'),('Integral',gray,'-'),('Enriched FEM',gray,'--'),('FEM + static term',gray,':'),('1σ',V,'-')],.96)
    save(fig,'spectra')
levels=['RWG','L1','L2','L3','L2p','L2r','L4','C1','C2','C2r','C3']
pretty={'RWG':'Integral','L1':'P1','L2':'P2','L3':'P3','L2p':'E2','L2r':'E2r','L4':'E3','C1':'C1','C2':'C2','C2r':'C2r','C3':'C3'}
def bounds():
    fig,axs=plt.subplots(1,3,figsize=(8.15,3.65),sharey=True)
    fig.subplots_adjust(wspace=.15,top=.87,bottom=.135,left=.088,right=.99)
    for j,(bg,rule,title) in enumerate([('empty','known','Empty · known'),('sphere','known','Sphere · known'),('sphere','removed','Sphere · 120 removed')]):
        ax=axs[j];tag(ax,'abc'[j],title);axes(ax,True)
        for i0,i1 in [(0.5,3.5),(6.5,10.5)]:ax.axhspan(i0,i1,color='#F1F5F8',zorder=-1)
        group=subset('comparison',schedule='plan',assembly=rule,background=bg)
        lower=subset('power_lower',assembly=rule,background=bg)
        for i,l in enumerate(levels):
            r=next(q for q in group if q['solver']==l)
            a,b=int(r['S1_cap']),int(r['S2_rank'])
            ax.plot([a,b],[i,i],color='#8399A8',lw=1.12)
            ax.scatter(a,i,c=N,marker='|',s=69,linewidths=1.55)
            ax.scatter(b,i,s=22,c=T if b>a else V,zorder=3)
            ax.text(min(a,b)-2,i,str(min(a,b)),ha='right',va='center',fontsize=6.8,color=N if a<b else V)
            ax.text(max(a,b)+2,i,str(max(a,b)),ha='left',va='center',fontsize=6.8,color=T if a<b else N)
            low=next((q for q in lower if q['solver']==l),None)
            if low and l!='RWG':ax.scatter(int(low['rank']),i+.22,s=13,c=O,marker='^',zorder=4)
        ax.set_yticks(np.arange(len(levels)),[pretty[l] for l in levels])
        ax.set_ylim(len(levels)-.5,-.5);ax.set_xlim(14,90);ax.set_xticks([20,40,60,80]);ax.set_xlabel('Detectable directions')
    fig.legend(handles=[Line2D([],[],marker=m,ms=s,mew=w,c=c,lw=0,label=text) for m,s,w,c,text in
            [('|',8,1.7,N,'S1 upper bound'),('o',4.5,1,T,'S2 above'),('o',4.5,1,V,'S2 unresolved'),('^',4,1,O,'S2 after power reduction')]],
            ncol=4,loc='lower center',bbox_to_anchor=(.5,.94))
    save(fig,'rank_bounds')
def convergence():
    fig,axs=plt.subplots(2,2,figsize=(7.7,5.15))
    fig.subplots_adjust(left=.092,right=.98,hspace=.44,wspace=.28,bottom=.10,top=.89)
    for j,n in enumerate(['S1','S2']):
        ax=axs[0,j];tag(ax,'ab'[j],n+'  /  port 1 reactance at 3 GHz');axes(ax)
        xs=[0,1,2,3];labs=['10 × 1','14 × 2','14 × 2\nfiner air','18 × 3']
        for lv,c,marker in [(['L1','L2',None,'L3'],V,'o'),([None,'L2p','L2r','L4'],O,'^'),(['C1','C2','C2r','C3'],T,'D')]:
            pos=[];y=[];ref=[]
            for i,l in enumerate(lv):
                if not l:continue
                r=one('self_impedance',solver=l,layout=n,GHz=3.,port=0,background='empty')
                pos.append(i);y.append(float(r['X']));ref.append(float(r['X_ref']))
            ax.plot(pos,y,c=c,lw=1.22,marker=marker,ms=4)
        ax.plot(xs,ref,c=N,lw=1.22,marker='s',ms=4,mfc='white')
        ax.set_xticks(xs,labs);ax.set_ylim(-247,-34);ax.set_ylabel('Reactance (Ω)')
        ax=axs[1,j];tag(ax,'cd'[j],n+'  /  sphere discrepancy');axes(ax)
        use=['L3','L4','L2r','C2','C2r','C3'];x=np.arange(len(use))
        for dy,key,c,marker in [(-.17,'S12',N,'o'),(0,'spectrum',T,'s'),(.17,'jacobian',V,'^')]:
            val=[100*float(one('discrepancies',layout=n,solver=l,reference='RWG',schedule='plan',background='sphere',GHz='all')[key]) for l in use]
            ax.vlines(x+dy,2,val,lw=1.1,color=c)
            ax.scatter(x+dy,val,c=c,s=20,marker=marker)
        ax.set_xticks(x,[pretty[l] for l in use]);ax.set_yscale('log');ax.set_ylim(2,1900)
        ax.set_yticks([5,10,30,100,300],[5,10,30,100,300]);ax.set_ylabel('Relative difference (%)')
        ax.text(.035,.94,'●  S',c=N,transform=ax.transAxes,va='top',fontsize=7)
        ax.text(.19,.94,'■  Spectrum',c=T,transform=ax.transAxes,va='top',fontsize=7)
        ax.text(.48,.94,'▲  Jacobian',c=V,transform=ax.transAxes,va='top',fontsize=7)
    legend(fig,[('Integral · same strip mesh',N,'-'),('Edge FEM',V,'-'),('Enriched FEM',O,'-'),('FEM + static term',T,'-')],.955)
    save(fig,'convergence')
if __name__=='__main__':
    for item in sys.argv[1:] or ['geometry','spectrum','bounds','convergence']:
        globals()[item]()
