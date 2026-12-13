from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from chord import resonator
from score import DENSE,zeros,data,evaluate,weights
from guide import structure
ink='#132C42';teal='#00796E';blue='#346AA1';scarlet='#BD4835';gold='#C18B2E';gray='#607481'
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelcolor':ink,'axes.edgecolor':gray,'xtick.color':ink,'ytick.color':ink,
   'axes.titleweight':'bold','axes.titlecolor':ink,'text.color':ink,'axes.grid':True,'axes.axisbelow':True,
   'grid.color':'#DCE4E9','grid.linewidth':.55,'axes.spines.right':False,'axes.spines.top':False,
   'axes.linewidth':.7,'legend.frameon':False,'font.family':'DejaVu Sans','legend.fontsize':8,
   'pdf.fonttype':42,'svg.fonttype':'path','lines.linewidth':1.45,'path.simplify':False})
def savefig(fig,name):
    p=Path(os.environ.get('TMTT_FIG',V/'figures'));p.mkdir(exist_ok=True,parents=True)
    for ext in ['pdf','svg']:fig.savefig(p/f'{name}.{ext}',bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
def sub(ax,label):ax.set_title(label,loc='left',pad=8)
def architecture():
    fig,ax=plt.subplots(figsize=(9.2,4.45));ax.axis('off');ax.set(xlim=(0,100),ylim=(0,50))
    def line(x,y,**kw):ax.plot(x,y,color=kw.pop('color',ink),**kw)
    def text(x,y,s,**kw):ax.text(x,y,s,va='center',ha=kw.pop('ha','center'),**kw)
    def block(x,y,w,h,s,fg=ink,bg='#F1F6F8'):
        ax.add_patch(Rectangle((x,y),w,h,fc=bg,ec=fg,lw=1.1));text(x+w/2,y+h/2,s,color=fg,weight='bold')
    def ground(x,y):
        for j in range(3):line([x-1.4+.4*j,x+1.4-.4*j],[y-j*.55]*2,lw=.85)
    text(0,48,'A    Physical reference planes and switch locations',ha='left',weight='bold',size=11)
    for x,name in [(15,'a'),(43,'p'),(80,'q')]:
        line([x,x],[18,42],color=gray,lw=.8,ls='--');text(x,43.8,r'$'+name+'$',color=teal,size=13)
    block(.5,27,11,9,'VNA')
    line([11.5,19],[31.5]*2);block(19,26,18,11,'Coupled feed\n$M(f)$',blue,'#EDF4FC')
    line([37,54],[31.5]*2);line([70,84],[31.5]*2)
    block(84,26,15,11,'DUT\n$U(f)$',teal,'#E4F4EF')
    for x in [43,49,54,70,80]:ax.add_patch(Circle((x,31.5),.35,fc=ink,zorder=5))
    line([43,43],[31.5,27]);block(39.8,22,6.4,5,'$Y_k$',teal,'#E4F4EF');ground(43,22)
    line([49,49],[31.5,27]);block(46,22,6,5,'$P_t$',scarlet,'#FFF1EE');ground(49,22)
    for x in [54,70]:line([x,x],[24,39])
    for y,s in [(39,'A   through'),(31.5,'B   24.9 Ω'),(24,'C   0.5 pF')]:
        line([54,56],[y,y]);line([68,70],[y,y]);block(56,y-2,12,4,s,ink if y!=24 else teal)
    text(62,19,'select one arm',size=8,color=gray)
    text(0,14.5,'B    The sixth reading changes what can be identified',ha='left',weight='bold',size=11)
    for i,(start,end) in enumerate([('5 background shunts   +   target OFF','shared feed      /      differential admittance'),
                                   ('5 DUT shunts   +   known series resistor','fixed feed          /      absolute admittance'),
                                   ('5 DUT shunts   +   A repeat, B, C','shunt jump        /      bare DUT + fault test')]):
        y=10.4-4.2*i;text(1,y,start,ha='left');ax.annotate('',(50,y),(42,y),arrowprops={'arrowstyle':'->','color':teal})
        text(52,y,end,ha='left',color=teal)
    savefig(fig,'reference')
def dense():
    fig,(a,b)=plt.subplots(1,2,figsize=(9.4,3.2),layout='constrained',gridspec_kw=dict(width_ratios=[1.15,1]))
    r=read(OUT/'blind.csv');x=np.arange(12)
    sub(a,'A    Worst of 14,001 frequencies per DUT')
    for k,s,label,c in [('local','o','Local + linear',gray),('band','^','Smooth + linear',gold),('dense','s','Passive mixture',teal)]:
        a.scatter(x,[float(t[k]) for t in r],s=24,marker=s,label=label,c=c,zorder=3)
    a.axhline(1.5,ls='--',color=scarlet,lw=1);a.text(11.5,1.9,'1.5%',color=scarlet,ha='right')
    a.set_xticks(x,[t['object'][1:] for t in r]);a.set(yscale='log',ylabel='Peak normalized error (%)',xlabel='Blind DUT number',ylim=(.085,420))
    a.legend(ncols=2,loc='upper left',columnspacing=.6,handletextpad=.2)
    sub(b,'B    A switch versus a fixed candidate bank')
    xx=np.linspace(.8,1.2,501)
    old,up=read(V/'evidence/old_f05.csv')
    threshold=(float(old['old_sse_N'])-1)/np.sqrt(2/5640)
    b.step(xx,np.where(5*xx<threshold,float(up['dense_pct']),float(old['dense_pct'])),where='post',color=scarlet,label='Old f05 gate at 5 × multiplier')
    for i in r:
        b.axhline(float(i['bound']),color=blue,lw=.8,alpha=.5)
    current=next(row for row in read(OUT/'legacy.csv') if row['object']=='f05')
    b.axhline(float(current['dense']),color=teal,label='New f05, weighted penalty',lw=2.2)
    b.axhline(1.5,color=gray,ls='--',lw=.9)
    b.annotate('12 blind upper bounds',xy=(1.06,.34),xytext=(.816,.99),arrowprops={'arrowstyle':'->','color':blue},color=blue)
    b.set(xlim=(.8,1.2),ylim=(0,2.3),xlabel='Multiplier on the indicated parameter',ylabel='Peak error or upper bound (%)')
    b.legend(loc='upper left')
    savefig(fig,'blind')
def pole():
    fig,axes=plt.subplots(2,2,figsize=(9.4,5.8),layout='constrained')
    a,b,c,d=axes.ravel();z=np.load(O/'external/NPL.npz')
    f=z['f']/1e9;g=z['dense_f'];p=json.loads((O/'external/npl_fit.json').read_text())['x']
    a.plot(g*1000,abs(resonator(g,p)),color=teal,label='Passive one-mode fit')
    a.scatter(f[1::2]*1e3,abs(z['raw'][1::2,0,0]),s=11,marker='o',fc='none',ec=blue,lw=.7,label='100 native holdouts')
    a.plot(g*1e3,abs(cayley(z['physical_dense'])[:,0,0]),color=scarlet,ls='--',label='Shared-pole bank')
    a.set(xlabel='Frequency (MHz)',ylabel=r'$|S_{11}|$');a.legend(loc='lower left',fontsize=7);sub(a,'A    NPL reflection cavity')
    A,B,D,F0,Q,T=p
    for damping,color,s,m in [(F0/Q,scarlet,'Pole','x'),((1-D)*F0/Q,teal,'Zero','o')]:
        root=np.roots([1.,damping,F0**2])[0]
        b.plot(root.real*1000,(root.imag-F0)*1e6,marker=m,ms=8,mew=1.6,mfc='none',color=color,ls='none',label=s)
    b.axvline(0,color=gray,lw=.7)
    b.set(xlim=(-3.4,.3),ylim=(-1.3,0),xlabel='Real part (MHz)',ylabel=r'Imaginary offset from $f_0$ (kHz)')
    b.text(.04,.94,'$Q_L$ = %.2f\n$f_0$ = %.6f GHz'%(Q,F0),transform=b.transAxes,va='top')
    b.legend(loc='lower right');sub(b,'B    Resonant pole and zero')
    z=np.load(O/'external/Murata.npz');f=z['f']*1.e-6;g=z['dense_f']*1.e3
    sub(c,'C    Murata RF1419D, measured and fitted')
    c.plot(f,20*np.log10(abs(z['raw'][:,1,0])),color=ink,label='Native VNA')
    c.scatter(f[z['ids']],20*np.log10(abs(z['raw'][z['ids'],1,0])),s=13,facecolor='none',ec=blue,label='Sample locations')
    c.plot(g,20*np.log10(abs(cayley(z['mapped_dense'])[:,1,0])),color=scarlet,label='Mapped fit')
    c.set(xlim=(389,418),ylim=(-60,3),xlabel='Frequency (MHz)',ylabel=r'$|S_{21}|$ (dB)');c.legend(loc='lower center',fontsize=7)
    sub(d,'D    Coupled blind network T09')
    name,tok,des,v,q,bg,_=next(k for k in data('blind') if k[0]=='T09')
    e=100*norm(evaluate(v,DENSE)-q)/norm(q-bg)
    d.plot(DENSE,e,color=teal,label='Rational, 14,001 bins')
    d.scatter(DENSE[::100],e[::100],s=9,fc='none',ec=ink,lw=.5,label='141 receiver bins')
    d.set(xlabel='Frequency (GHz)',ylabel='Normalized error (%)',ylim=(0,.91),xlim=(.5,4.))
    d.legend(loc='upper left')
    savefig(fig,'poles')
def cayley(a):return cy(a)
def fault():
    f=read(OUT/'fault_dense.csv');r=read(OUT/'fault.csv')
    labels=['jump1','jump2','jump3','jump4','shift','mixed']
    Z=np.array([[float(next(v for v in f if v['condition']==key and v['object']==str(i+1))['q']) for i in range(12)] for key in labels])
    fig,(a,b)=plt.subplots(1,2,figsize=(10,3.15),layout='constrained',gridspec_kw=dict(width_ratios=[2.4,1]))
    sub(a,'A    Maximum normalized error on the dense grid (%)')
    cmap=LinearSegmentedColormap.from_list('t',['#F2F7F7','#9BCFCA','#278984','#125265'])
    a.grid(False);a.pcolormesh(np.arange(13),np.arange(7),Z,vmin=0,vmax=.9,cmap=cmap,edgecolors='white',lw=.6)
    for i,j in np.ndindex(Z.shape):
        a.text(j+.5,i+.5,f'{Z[i,j]:.2f}',ha='center',va='center',color='white' if Z[i,j]>.51 else ink,size=8)
    a.set_yticks(.5+np.arange(6),['1 jump','2 jumps','3 jumps','4 jumps','1 bin','Bin + 2 jumps'])
    a.set_xticks(.5+np.arange(12),['%02d'%j for j in range(1,13)])
    a.set(ylim=(6,0),xlabel='Previously exposed DUT number')
    sub(b,'B    Noise-only efficiency')
    for i in range(4):
        rr=[u for u in r if u['group']=='gauss'+str(i)]
        assert len(rr)==12 and all(v['noedit']=='1' for v in rr)
        b.plot([i-.24,i+.24],[1.,1.],c=teal,lw=2)
        b.scatter([i],[1.],s=28,c=teal);b.text(i,1.004,'1.000',ha='center',size=8)
    b.axhline(.97,color=scarlet,ls='--',lw=1);b.text(1.5,.972,'0.97 reference',color=scarlet,ha='center',va='bottom')
    b.set(ylim=(.96,1.025),xticks=range(4),xticklabels=['A','B','C','D'],ylabel='Risk ratio for Y and held waves',xlabel='Four paired noise draws')
    savefig(fig,'witness')
def array_plot():
    fig,(a,b)=plt.subplots(1,2,figsize=(9.6,3.1),layout='constrained')
    def subset(name):return [r for r in read(Path(os.environ.get('TMTT_ARRAY_TABLES',V/'arrays'))/f'{name}.csv') if r['n']=='64' and r['method']=='bm' and r['k']=='2']
    sub(a,'A    Condition of the fitted 64-port chart')
    for l,c,m in [(4,teal,'o'),(8,blue,'s'),(12,scarlet,'^')]:
        q=sorted((r for r in subset('nominal') if int(r['length_mm'])==l),key=lambda v:float(v['frequency_ghz']))
        a.plot([4,5,6],[float(r['frame_cond_med']) for r in q],marker=m,c=c,label=f'{l} mm')
    a.set(yscale='log',xlabel='Frequency (GHz)',xticks=[4,5,6],ylabel=r'Median $\kappa_2(N)$, 15 arrays')
    a.legend()
    sub(b,'B    Open branches at 6 GHz, 4 mm')
    for design,ref,c,m,lab in [('single','known',blue,'o','Single, known'),('double','known',teal,'s','Parallel, known'),('double','stale',scarlet,'^','Parallel, stale')]:
        q=sorted((r for r in subset('faults') if r['condition']==design and r['report']==ref and int(r['faults'])>0),key=lambda v:int(v['faults']))
        assert len(q)==4
        b.plot(range(1,5),[float(r['u_pct_med']) for r in q],marker=m,c=c,label=lab)
    b.legend(loc='upper left');b.axhline(10,color=gray,ls='--',lw=.9)
    b.set(yscale='log',ylim=(3,1900),xticks=[1,2,3,4],xlabel='Open physical branches',ylabel='Median error in ΔY (%), 5 arrays')
    savefig(fig,'sync64')
def em():
    fig,(a,b)=plt.subplots(1,2,figsize=(9.3,3.15),layout='constrained',gridspec_kw={'width_ratios':[.9,1.4]})
    a.axis('off');a.set(xlim=(-5,130),ylim=(-5,64),aspect='equal')
    sub(a,'A    Maxwell domains (mm)')
    for key,x,title in [('feed',0,'Feed'),('filter',55,'DUT')]:
        active,core=structure(key,1)
        for y in range(active.shape[1]):
            row=active[:,y]*(1+core[:,y])
            for st,en in zip(np.r_[0,1+np.nonzero(np.diff(row))[0]],np.r_[1+np.nonzero(np.diff(row))[0],len(row)]):
                if row[st]>0:a.add_patch(Rectangle((x+st,y+7),en-st,1.03,color=teal if row[st]==1 else gold,lw=.15))
        a.text(x+len(active)/2,52,title,ha='center',weight='bold')
    a.text(0,0,'Air',color=teal);a.text(21,0,'Dielectric',color=gold);a.plot([102,122],[3,3],c=ink);a.text(112,-4,'20 mm',ha='center')
    sub(b,'B    Full-wave DUT, error in recovered S')
    for key,cl in [('EM-line',teal),('EM-bent',scarlet)]:
        z=np.load(O/'external'/(key+'.npz'));v=np.load(O/'chord'/(key+'.npz'))
        for m,ls,label in [('both','-','scaled'),('project','--','Euclidean')]:
            err=norm(v[m]-z['reciprocal'][z['ids']])
            b.semilogy(z['f'][z['ids']]/1e9,err,ls=ls,color=cl,lw=1.05,label=key[3:]+' / '+label)
    b.set(xlabel='Frequency (GHz)',ylabel='Frobenius error at sampled bins',ylim=(1e-4,60),xlim=(.5,4))
    b.legend(ncol=2,fontsize=7,loc='upper left')
    savefig(fig,'em')
if __name__=='__main__':
    for func in [architecture,dense,pole,fault,array_plot,em]:func()
