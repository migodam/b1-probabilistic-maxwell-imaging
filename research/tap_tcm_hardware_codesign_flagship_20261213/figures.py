"""Paper figures for calibration, hardware, root outcomes, robustness."""
import matplotlib.patches as patches
from matplotlib.collections import PolyCollection
from atlas import *
import hardware as h
R=rows(d.DATA/'summary.csv')
def get(arm,e='main',c='empty',key='new',m='primary'):
    return next(r for r in R if (r['arm'],r['env'],r['cal'],r['cohort'],r['method'])==(arm,e,c,key,m))
def axes(a,title):
    a.set_title(title,loc='left',fontweight='bold',fontsize=10,pad=10)
    a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
def layout():
    fg,ax=plt.subplots(2,2,figsize=(10.5,7.35),layout='constrained',gridspec_kw=dict(height_ratios=[1.32,1]))
    for a,arm in zip(ax[0],['S1','S2']):
        g=acquire.geo(arm)
        # Unroll the opposing faces into columns, height dimension displayed without exaggeration.
        for k,(r,v,w) in enumerate(zip(*d.stations(g))):
            j=k//3;y=1-j%2;xshift=(0.39 if j%2 else -.39)
            zshift=(.33 if j<2 else -.33)
            c=np.array([r[y]+xshift,r[2]+zshift]);u=np.array([v[y],v[2]])*.15;b=np.array([w[y],w[2]])*.012
            color=gold if k in d.active else teal if k in h.SIDE else blue
            if k%3==0:
                a.add_patch(patches.Rectangle((xshift-d.DIMS[y]/2,zshift-.28),d.DIMS[y],.56,edgecolor='#b9ccd1',facecolor='#f0f5f7',lw=.65))
                a.text(xshift-d.DIMS[y]/2+.012,zshift+.22,['+x','+y','−x','−y'][j],fontsize=8)
                a.plot(xshift+np.array([-.29,.29]),[zshift]*2,color='#a8c3c9',lw=.6,ls='--')
            a.add_patch(patches.Polygon(np.array([c+u+b,c-u+b,c-u-b,c+u-b]),fc=color,ec='none'))
            a.plot(*c,'o',ms=3.5,mec=color,mfc='w')
            a.text(*(c+[.035,.0]),str(k),color=ink,ha='left',va='center',fontsize=7.4,weight='bold')
        a.plot([-.7,-.6],[-.648]*2,lw=1.6,color=ink)
        a.text(-.57,-.65,'10 mm',va='center',fontsize=8)
        a.text(.17,-.65,'roof depth   '+('0 mm' if arm=='S1' else '0.90 mm'),fontsize=8)
        a.set(xlim=(-.8,.8),ylim=(-.70,.63),aspect=1)
        a.set_title('(a)   S1    |    parallel strips' if arm=='S1' else '(b)   S2 & S3    |    fixed tilt and offsets',fontsize=11,weight='bold')
        a.axis('off')
    a,b=ax[1]
    axes(a,'(c)   S3   /   four independent source selectors')
    for j in range(4):
        a.plot([0,1],[3-j,3-j],c=ink)
        a.text(-.16,3-j,f'A{j}',ha='right',va='center',weight='bold')
        for k,off in enumerate([.21,-.21]):
            pos=3-j+off
            a.plot([1,1.6],[3-j,pos],color=teal if k else gold,ls='--' if k else '-',lw=1.6)
            a.plot(1.6,pos,'o',ms=6,c=teal if k else gold)
            a.text(1.8,pos,'P'+str([d.active,h.SIDE][k][j]),va='center',fontsize=8)
    for j,f in enumerate(h.FS):
        _,r,w=h.plan('S3',f)
        T=(r[:,None]>>np.arange(4))&1
        for k,value in enumerate(w@T/20):
            a.add_patch(patches.Rectangle((3+j*1.21,3-k-.32),1.14,.64,fc=plt.get_cmap('GnBu')(.10+.85*value)))
            a.text(3.57+j*1.21,3-k,f'{100*value:.0f}%',color='white' if value>.6 else ink,va='center',ha='center',fontsize=8)
        a.text(3.57+j*1.21,3.53,f'{f:g}',ha='center')
    a.text(3,-.79,'Time on alternate port   /   GHz',fontsize=8)
    a.set(xlim=(-.7,7.9),ylim=(-.92,3.86));a.axis('off')
    axes(b,'(d)   Imaging error and residual transfer')
    b.set(xlabel='Common transfer norm  ‖Tτ‖F  (lower is better)',ylabel='Median relative L²',xlim=(.62,.915),ylim=(.467,.642))
    tt=rows(d.ROOT/'modal/data/active.csv')
    last=[]
    for arm in ('S1','S2','S3'):
        u=next(i for i in tt if i['name']==arm and i['case']=='main')
        x=float(u['tau_S1']);y=float(get(arm)['rel'])
        last.append((x,y))
        b.plot([x,x],[y,float(get(arm,key='confirm')['rel'])],lw=1.5,c=COL[arm])
        b.scatter(x,float(get(arm,key='confirm')['rel']),s=40,ec=COL[arm],fc='w',zorder=4)
        b.scatter(x,y,s=int(u['rank'])*1.8,c=COL[arm],zorder=5)
        b.annotate(f"{arm}  r={u['rank']}",(x,y),xytext=({'S1':(11,2),'S2':(-56,1),'S3':(-14,-15)}[arm]),textcoords='offset points',fontsize=8.4,c=COL[arm],weight='bold')
    b.plot(*np.array(last).T,ls='--',lw=.9,color='#9bb1bc',zorder=0)
    b.text(.97,.91,'Solid   first cohort\nRing   confirmation',ha='right',va='top',fontsize=8,transform=b.transAxes)
    save(fg,'hardware')
def robustness():
    fg,ax=plt.subplots(2,3,figsize=(12,6.4),layout='constrained')
    for a,tag,title,kx in [
        (ax[0,0],[('Q30','known'),('main','empty'),('Q80','known')],'(a)   Prescribed branch Q',['30','50','80']),
        (ax[0,1],[('main','empty'),('tol50','empty'),('tol100','empty')],'(b)   Assembly error, blank only',['0','0.5 ×','1 ×']),
        (ax[0,2],[('tol100',k) for k in ['raw','empty','anchor','bench','survey']],'(c)   As-built compensation',['None','Blank','Z₀','Bench','Survey']),
        (ax[1,0],[('coarse','empty'),('main','empty'),('fine','empty')],'(d)   Fixed forward metal mesh',['Coarse','Main','Fine']),
        (ax[1,1],[('pin','empty'),('pin','known'),('split','known')],'(e)   OFF capacitance   0.15 pF',['Ignored','Modeled','Split bank'])]:
        axes(a,title)
        a.set(ylabel='Median relative L²',xticks=range(len(tag)),xticklabels=kx)
        a.tick_params(axis='x',labelsize=8)
        for arm,mar in zip(COL,'os^D'):
            val=[float(get(arm,*t)['rel']) for t in tag];a.plot(val,color=COL[arm],lw=1.4,marker=mar,ms=5,mfc='w',label=arm)
        if a==ax[0,0]:a.legend(frameon=False,ncol=4,fontsize=8,loc='upper center',bbox_to_anchor=(.5,.86))
    a=ax[1,2];axes(a,'(f)   Assembly draws   /   exact Jacobians')
    r=rows(d.DATA/'lots.csv')
    for arm,mar in zip(COL,'os^'):
        val=[int(q['n1']) for q in r if q['arm']==arm]
        a.plot(np.arange(1,len(val)+1),val,color=COL[arm],lw=1.,marker=mar,ms=4,label=arm,mfc='w')
    a.set(ylabel='Detectable directions',xlabel='Paired draw',xticks=[1,3,5,7,9,11],ylim=(40,73))
    save(fg,'tolerances')
def blind():
    fg,ax=plt.subplots(2,3,figsize=(11.65,6.4),layout='constrained')
    for ii,cohort in enumerate(['new','confirm']):
        a,b,c=ax[ii]
        axes(a,('First cohort' if ii==0 else 'Confirmation')+'   /   four-gate test')
        axes(b,'Paired shift from S1 to S3')
        axes(c,'S3   /   common hidden waves')
        a.set(xlabel='Relative L²',ylabel='IoU',xlim=(.30,.96),ylim=(.17,.9))
        a.axhline(.65,c='#83a8a4',lw=.8);a.axvline(.45,c='#83a8a4',lw=.8)
        a.add_patch(patches.Rectangle((.3,.65),.15,.25,color='#ddf2ea'))
        tabs={}
        for arm,mar in zip(COL,'os^D'):
            rr=rows(d.DATA/f'fits/{arm}_main_{cohort}_primary_empty/scores.csv')
            v=np.array([[float(q[k]) for k in ['rel','IoU','H','O','projection','H_own','O_own']] for q in rr])
            tabs[arm]=v
            a.scatter(*v[:,:2].T,marker=mar,c=COL[arm],s=30,alpha=.88,ec='white',lw=.45,label=arm)
        if ii==0:a.legend(frameon=False,fontsize=8,ncol=2,loc='upper right')
        t=tabs['S3']
        for j in range(8):
            q=tabs['S1'][j,0]
            b.plot([q,t[j,0]],[8-j]*2,color='#a7bac3',lw=1.6)
            b.scatter(t[j,4],8-j,marker='|',c=ink,s=66)
            b.scatter(q,8-j,c=blue,s=24);b.scatter(t[j,0],8-j,c=teal,s=28)
        b.set(yticks=np.arange(1,9),yticklabels=[f'{i:02d}' for i in range(8,0,-1)],xlabel='Relative L²    |    black tick = grid floor',xlim=(.22,.85))
        b.axvline(.45,lw=.9,c=gold,ls='--')
        for i,signal in enumerate(['H','O']):
            c.plot(np.arange(1,9),t[:,2+i]*100,marker='so'[i],ms=4,lw=1.1,color=[gold,blue][i],label=['H   3.00 GHz','O   3.60 GHz'][i])
        c.axhline(10,c=ink,ls='--',lw=.9)
        c.set(yscale='log',xlabel='Object',ylabel='Relative ΔS error (%)',xticks=range(1,9),ylim=(.06,15))
        if ii==0:c.legend(frameon=False,fontsize=8,loc='upper right',ncol=2,bbox_to_anchor=(1,.93))
    save(fg,'blind')
if __name__=='__main__':layout();robustness();blind()

