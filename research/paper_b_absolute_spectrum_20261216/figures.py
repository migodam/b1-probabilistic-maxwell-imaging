"""Vector figures. All spectra are in the original physical scale."""
from core import *
from plots import plt,N,T,V,O,gray,grid,D,Line2D,save,tag,axes
from matplotlib.ticker import MaxNLocator,FixedLocator
from scipy.spatial import ConvexHull
from balance import system
@lru_cache(None)
def table(file):
    return list(csv.DictReader(open(DATA/(file+'.csv'))))
def rows(file,**kw):
    return [r for r in table(file) if all(r[k]==str(v) for k,v in kw.items())]
def entry(file,**kw):
    r=rows(file,**kw);assert len(r)==1,(file,kw,len(r))
    return r[0]
def effect(t,r='RWG',g='sphere'):
    return entry('effects',solver=t,reference=r,layout='S2',background=g,GHz=0)
def panel(count=2,shape=(7.35,2.5),space=.4):
    fig,axs=plt.subplots(1,count,figsize=shape)
    fig.subplots_adjust(left=.08,right=.985,bottom=.225,top=.858,wspace=space)
    for a in axs:axes(a);a.tick_params(pad=3)
    return fig,axs
def fmtaxes(a,x,y):
    a.set_xlabel(x);a.set_ylabel(y)
def full():
    fig,(a,b)=panel(shape=(7.4,2.82),space=.34)
    tag(a,'a','S2  /  Absolute singular values')
    for t,c,lab,style in [('L2r',V,'Earlier FE',':'),('RWG',N,'Surface–volume','-'),('P7',T,'Refined FE','--')]:
        data=rows('spectra',solver=t,layout='S2',background='sphere',mode='total')[:110]
        a.semilogy(np.arange(1,111),[float(r['sigma']) for r in data],label=lab,color=c,lw=1.45,ls=style)
    a.axhline(1,color=gray,lw=.8,ls=(0,(3,3)))
    a.set_xlim(1,110);a.set_ylim(.055,9e3);a.set_xticks([1,25,50,75,100])
    a.legend(loc='upper right',handlelength=2.4)
    fmtaxes(a,'Material direction','Whitened singular value')
    tag(b,'b','S2  /  Error at fixed strip mesh')
    for m,c,s,l in [('J',N,'o','Jacobian'),('total',T,'s','Spectrum'),('port',O,'^','12-port S')]:
        v=[float(effect(t)[m])*100 for t in ['A2','A5','A6','A7']]
        p=[float(effect(t)[m])*100 for t in ['P6','P7']]
        b.semilogy(range(4),v,color=c,marker=s,ms=4,lw=1.3,label=l)
        b.semilogy([2,3],p,color=c,marker=s,ms=4,lw=1.2,ls='--',mfc='white')
        b.text(3.13,p[-1],f'{p[-1]:.2f}',va='center',fontsize=7.1,color=c)
    b.set_yticks([1,3,10,30,100],labels=['1','3','10','30','100'])
    b.set_xlim(-.13,3.84);b.set_ylim(.9,117);b.set_xticks(range(4),['.067','.035','.025','.021'])
    b.legend(loc='upper right',handlelength=2,borderpad=.1)
    fmtaxes(b,'Outer mesh target  /  reference wavelength','Relative error (%)')
    fig.text(.56,.025,'Open symbols include interior potential enrichment.',color=gray,fontsize=7)
    save(fig,'convergence')
def mechanics():
    fig,(a,b,c)=panel(3,(7.6,2.63),.5)
    tag(a,'a','Strip self reaction')
    fam=rows('strip_reaction',layout='S2',level='A7',feed='line')
    for i,(name,col) in enumerate([('raw_error',V),('static_error',O),('dynamic_error',T)]):
        z=np.array([float(r[name]) for r in fam])
        a.vlines(i,min(z),max(z),color=col,lw=2)
        a.scatter(i,np.median(z),s=31,color=col,edgecolors='white',lw=.55,zorder=4)
        text=[f'{np.median(z):.1f}',f'{np.median(z):.1f}',f'{np.median(z):.1e}'][i]
        a.text(i,max(z)*2.3,text,color=col,ha='center',fontsize=7.2)
    a.set_yscale('log');a.set_xticks([0,1,2],['Raw','Static','Dynamic'])
    a.set_xlim(-.54,2.6);a.set_ylim(3e-5,1900);a.set_yticks([1e-4,1e-2,1,1e2])
    a.set_ylabel('Isolated impedance error (Ω)')
    tag(b,'b','Empty cavity')
    x=[.067,.048,.035,.025,.021]
    y=[float(entry('air_modes',layout='S2',background='empty',mode=3,mesh=j)['GHz'])*1e3 for j in [2,4,5,6,7]]
    b.plot(range(5),y,'o-',color=N,lw=1.4,ms=4,label='Bare FE mode')
    v=float(entry('modes',form='IE',layout='S2',level=10,idx=3)['GHz'])*1e3
    b.axhline(v,color=O,lw=1.25,ls='--',label='Wall integral')
    b.set_ylim(3517,3529);b.set_xticks([0,2,4],['.067','.035','.021']);b.yaxis.set_major_locator(MaxNLocator(4))
    b.legend(loc='lower right',fontsize=6.6)
    fmtaxes(b,'Outer mesh target','Frequency (MHz)')
    tag(c,'c','Loaded error')
    x=np.arange(4);v=[float(entry('effects',solver='P7',reference='RWG',layout='S2',background='sphere',GHz=f)['J_square_share'])*100 for f in FOUR]
    c.bar(x,v,color=[N,N,N,V],width=.65)
    for i,z in enumerate(v):c.text(i,z+2.1,f'{z:.1f}',ha='center',fontsize=7.2)
    c.set_ylim(0,72);c.set_xticks(x,[fmt(f) for f in FOUR]);c.tick_params(axis='x',labelsize=6.7)
    fmtaxes(c,'Frequency (GHz)','Squared Jacobian error (%)')
    fig.text(.08,.01,'(a) Median and range across 12 strips and four tones.    (b) Third PEC mode, S2.    (c) S2 sphere, refined FE.',color=gray,fontsize=7)
    save(fig,'mechanism')
def echo():
    fig,(a,b)=panel(shape=(7.45,2.8),space=.38)
    tag(a,'a','Single model  /  3.50 GHz')
    for n,col in zip(ARP,[N,T]):
        z=powers('P7',n,3.5)/cb.target[3.5]
        hull=ConvexHull(z);pp=z[hull.vertices]
        a.fill(*pp.T,alpha=.115,color=col)
        a.plot(*np.vstack([pp,pp[:1]]).T,lw=1.2,color=col,label=n+' attainable')
    a.plot(1,1,'*',color=V,ms=10,label='Target',zorder=5)
    a.set_ylim(0,3.35);a.set_xlim(.05,2.2);a.set_xticks([.25,.75,1.25,1.75,2.1])
    fmtaxes(a,'First return  /  target','Sphere return  /  target')
    a.legend(loc='upper left',fontsize=6.9,handlelength=1.7,facecolor='white',frameon=True,edgecolor='none')
    tag(b,'b','Shared dwell  /  2.70 GHz')
    A,y=system(['RWG','P7'],2.7,'within')
    cert=entry('balance',plan='RWG_P7_within',GHz='2.7')
    v=np.fromstring(cert['direction'],sep=' ')
    p0,p1=np.split(v@A,2);p1=-p1
    xlo=p0.max()*100;xhi=p1.min()*100
    b.axvspan(xlo,xhi,color=O,alpha=.22)
    for j,arr,cl in [(1,p0,N),(0,p1,T)]:
        left,right=arr.min()*100,arr.max()*100
        b.plot([left,right],[j,j],lw=6.5,color=cl,solid_capstyle='butt')
        b.text(left,j+.17,f'{left:.2f}',ha='center',color=cl)
        b.text(right,j+.17,f'{right:.2f}',ha='center',color=cl)
    b.text((xlo+xhi)/2+.38,.5,'Gap  %.3f'%(xhi-xlo),ha='left',va='center',color=V,fontweight='bold')
    b.set_xlim(-2.5,6.3);b.set_ylim(-.32,1.5);b.set_yticks([0,1],['S2','S1']);b.set_xlabel('Projection onto separating direction  (×100)')
    fig.text(.08,.022,'(a) Refined FE, clipped vertical range.    (b) Surface–volume and refined FE, 6,561 states per layout.',color=gray,fontsize=7)
    save(fig,'strict_power')
def rank():
    fig,(a,b)=panel(shape=(7.5,2.8),space=.31)
    tag(a,'a','Known assembly');tag(b,'b','120 assembly directions removed')
    names=['RWG','A6','A7','P6','P7']
    labels=['Integral','FE  .025','FE  .021','FE+  .025','FE+  .021']
    for k,(z,rule) in enumerate(zip((a,b),('known','removed'))):
        for j,t in enumerate(names):
            r=entry('strict',plan='Shared_RWG_A6_A7_'+t,solver=t,assembly=rule,background='sphere')
            x1=int(r['cap']);x2=int(r['rank']);y=4-j
            z.plot([x1,x2],[y,y],color='#BDC8CE',lw=2)
            z.plot(x1,y,marker='s',color=N,ms=5);z.plot(x2,y,marker='o',color=T,ms=6)
            z.text(x1-1.35,y,str(x1),ha='right',va='center',fontsize=7.6,color=N)
            z.text(x2+1.35,y,str(x2),ha='left',va='center',fontsize=7.6,color=T)
        z.set_xlim(43,81);z.set_ylim(-.55,4.55)
        z.set_yticks(range(5),labels[::-1]);z.tick_params(axis='y',length=0)
        z.set_xticks([45,50,55,60,65,70,75,80]);z.set_xlabel('Observable material directions')
        z.grid(False);z.grid(axis='x',color=grid,lw=.55)
    fig.legend([Line2D([],[],marker=m,color=col,ls='') for m,col in [('s',N),('o',T)]],
        ['S1 upper bound, any switching','S2 achieved, equal echoes'],ncol=2,loc='lower center',bbox_to_anchor=(.53,-.045))
    save(fig,'rank')
if __name__=='__main__':full();mechanics();echo();rank()
