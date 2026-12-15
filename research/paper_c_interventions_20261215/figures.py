"""Vector panels for the manuscript supplement. Rebuild from the public CSVs."""
from rfcore import *
os.environ.setdefault('MPLCONFIGDIR',str(D/'mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
INK='#17334A';TEAL='#04776F';RUST='#BC4527';BLUE='#3266A2';GOLD='#AC7212';GRAY='#6D7789'
mpl.rcParams.update({'font.size':8.5,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','font.family':'DejaVu Sans',
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#80909E','axes.linewidth':.65,'xtick.color':INK,'ytick.color':INK,
 'text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42,'svg.fonttype':'path','lines.linewidth':1.65,'lines.markersize':4})
def finish(f,name):
    folder=Path(os.environ.get('PAPERC_FIG',V/'figures'));folder.mkdir(exist_ok=True)
    for ext in ['pdf','svg']:f.savefig(folder/(name+'.'+ext),bbox_inches='tight',pad_inches=.12)
    plt.close(f)
def style(a,title):
    a.set_title(title,loc='left',pad=10);a.grid(axis='y',color='#d9e2e8',lw=.6);a.set_axisbelow(True)
def get(data,field='med',**kw):
    return np.array([float(r[field]) for r in data if all(r[x]==str(y) for x,y in kw.items())])
def mechanism():
    f,ax=plt.subplots(1,3,figsize=(10.1,3.0),layout='constrained')
    a,b,c=ax
    style(a,'A   A reciprocal fourth load')
    a.axis('off');a.set(xlim=(0,10),ylim=(0,9))
    a.plot([.4,3.2],[6.8,6.8],color=INK);a.plot([6.8,9.6],[6.8,6.8],color=INK)
    def box(x,y,w,h,txt,color):
        a.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=color,lw=1.5,zorder=3))
        a.text(x+w/2,y+h/2,txt,color=color,ha='center',va='center',weight='bold',zorder=4)
    for x in [1.,2.8,7.2,9.]:
        a.plot([x,x],[6.8,2.4],color=INK,lw=1.1)
        for step in range(3):
            d=.45-.13*step;a.plot([x-d,x+d],[2.4-step*.19]*2,color=INK,lw=1)
    for x,txt,color in zip([1,2.8,7.2,9],['C','R','R','L'],[TEAL,INK,INK,BLUE]):box(x-.57,3.9,1.14,1.6,txt,color)
    box(3.2,6.18,3.6,1.24,'106.4 Ω',RUST)
    a.text(.2,7.62,'Port 1',weight='bold');a.text(9.8,7.62,'Port 2',ha='right',weight='bold')
    a.text(5,.78,'R = 104.2 Ω     •     ω₀² LC = 1',ha='center')
    style(b,'B   Passivity excludes one branch')
    raw=read('cert.csv')
    for m,name,col,mark in [('band','Per-band LC',TEAL,'o'),('fixed','One 1.1 GHz LC',BLUE,'s')]:
        lev=[0,1e-4,2e-4,4e-4,6e-4,1e-3]
        y=[sum(int(r['exclude']) for r in raw if r['label']==m and float(r['radius'])==v) for v in lev]
        b.plot(np.array(lev)*1e4,np.array(y)*100/665,marker=mark,color=col,label=name)
    b.set(ylim=(0,107),xlabel='Error radius  (×10⁻⁴)',ylabel='Frequency coverage  (%)');b.legend(loc='lower left',frameon=False,fontsize=8)
    style(c,'C   Twelve new paired fixtures')
    raw=read('new_audit.csv');x=np.arange(3)
    pts=np.array([get(raw,'issued',atten_dB=j)/81*100 for j in [0,6,15]])
    c.bar(x,pts.mean(1),.56,color=TEAL,alpha=.76)
    for j,p in enumerate(pts):
        c.scatter(j+np.linspace(-.18,.18,12),p,s=9,c=INK,zorder=3,edgecolors='white',lw=.35)
        c.text(j,105,str(int(round(p.sum()*.81)))+'/972',ha='center',fontsize=8.5,weight='bold')
    c.set(ylim=(-3,114),xticks=x,xticklabels=['0','6','15'],xlabel='Added one-way loss  (dB)',ylabel='Four shunts accepted  (%)')
    finish(f,'four_states')
def drift():
    f,ax=plt.subplots(1,3,figsize=(10.6,3.6));f.subplots_adjust(bottom=.30,top=.86,left=.07,right=.987,wspace=.20)
    raw=read('drift.csv');raw+= [dict(r,method='velocity',degree=f"{float(r['degree']):g}") for r in read('speed.csv')]
    lev=[.003,.01,.03,.1,.3,1,3,10]
    for j,(mode,title) in enumerate([('independent','A   Per-channel phase'),('coupled','B   Moving crosstalk'),('locked','C   State-dependent mixing')]):
        a=ax[j];style(a,title)
        for m,col,mk,ls,label in [('single',GRAY,'o','--','One sweep (6)'),('repeat',INK,'s',':','Repeat mean (12)'),('reference',GOLD,'^','-','Reference (12)'),('reverse',BLUE,'D','-','Reverse (12)'),('window',RUST,'v','-','Local interpolation (12)'),('velocity',TEAL,'o','-','Unitary alignment (12)')]:
            yy=[np.median(get(raw,method=m,mode=mode,degree=v)) for v in lev]
            a.loglog(lev,yy,label=label,color=col,marker=mk,ls=ls,markerfacecolor='white' if m!='velocity' else col)
        a.axhline(1.5,color='#937B80',lw=.95,ls='--')
        a.set(ylim=(.09,260),xticks=[.01,.1,1.,10],xticklabels=['0.01','0.1','1','10'],xlabel='One-way change over 5 slots (°)' if j<2 else 'State error amplitude (°)')
        if j==0:a.set_ylabel('Median bare admittance error  (%)')
    f.legend(*ax[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False,bbox_to_anchor=(.5,-.005))
    finish(f,'scan')
def access():
    a=read('projected.csv')+read('dense_monitor.csv')
    f,axs=plt.subplots(1,2,figsize=(9.3,3.55),gridspec_kw={'width_ratios':[1.4,1]},layout='constrained')
    ax,b=axs
    methods=['uncorrected','monitor16','dense','once','dense_once','active5','pooled']
    names=['No correction · 235','Diagonal monitor · 315','Dense monitor · 315','Initial + diagonal · 291','Initial + dense · 291','Five calibrations · 315','Shared origin · 315']
    mo=['ideal','diagonal','static','varying','locked']
    y=np.array([[np.median(get(a,'S_pct',condition=g,method=m)) for g in mo] for m in methods])
    ax.set_title('A   Complete 16-port error (%) and read count',loc='left',pad=10)
    colors=mpl.colors.LinearSegmentedColormap.from_list('RF',['#ccebe6','#e8eff3','#efb890','#8c3126'])
    ax.imshow(np.log10(y),cmap=colors,vmin=.78,vmax=2.62,aspect='auto')
    for (j,i),val in np.ndenumerate(y):
        ax.text(i,j,f'{val:.1f}',va='center',ha='center',fontsize=8.6,color='white' if val>170 else INK)
    ax.set_yticks(range(len(methods)),names);ax.set_xticks(range(5),['Ideal','Phase','Static','Moving','Locked'])
    ax.tick_params(length=0,pad=6);ax.set_xlabel('Front-end perturbation')
    style(b,'B   Slowly moving coupling')
    b.set(xscale='log',yscale='log',xlim=(.15,40),ylim=(3,260),xlabel='Unseen 4-port wave error  (%)',ylabel='16-port matrix error  (%)')
    for m,label,col,mk in [('monitor16','Diagonal monitor',GRAY,'o'),('active5','Five calibrations',RUST,'s'),('dense_once','Initial + dense',BLUE,'^'),('pooled','Shared origin',TEAL,'D')]:
        x=get(a,'wave_pct',method=m,condition='varying');v=get(a,'S_pct',method=m,condition='varying')
        b.scatter(x,v,label=label,s=22,marker=mk,c=col,edgecolor='white',lw=.4,alpha=.9)
    b.legend(frameon=False,loc='lower right',fontsize=7.6)
    finish(f,'access')
if __name__=='__main__':mechanism();drift();access()
