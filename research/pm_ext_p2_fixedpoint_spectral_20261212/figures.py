"""Plot measured spectra, time histories and the historical full-grid diagnostic."""
import csv,json,sys,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter,MaxNLocator
from matplotlib.colors import TwoSlopeNorm
HERE=Path(__file__).resolve().parent
OUT=HERE/'figures'
OUT.mkdir(exist_ok=True)
SRC=HERE/'results'
blue='#235a96';teal='#008475';red='#bd482c';dark='#172c42';gold='#cb8512';purple='#7957a2'
light='#dce4eb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11.5,'axes.labelsize':10,
                     'axes.labelcolor':dark,'axes.edgecolor':'#788797','text.color':dark,
                     'axes.titleweight':'bold','axes.titlepad':9,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.grid':True,'grid.color':light,'grid.linewidth':.6,'axes.axisbelow':True,
                     'legend.frameon':False,'legend.fontsize':8.8,'lines.linewidth':1.9,
                     'lines.markersize':4.1,'xtick.color':dark,'ytick.color':dark,
                     'mathtext.fontset':'dejavusans','pdf.fonttype':42})
def table(name):
    with (SRC/(name+'.csv')).open() as stream:return list(csv.DictReader(stream))
def values(rows,key):return np.array([float(r[key]) for r in rows])
def sel(rows,**kv):
    return [r for r in rows if all(t==r[k] if isinstance(t,str) else abs(float(r[k])-t)<1e-9 for k,t in kv.items())]
def one(rows,**kv):
    t=sel(rows,**kv)
    assert len(t)==1,(kv,len(t))
    return t[0]
def draw(a,r,k,v,*args,**kw):a.plot(values(r,k),values(r,v),*args,**kw)
def group(a,title,x,y,log=True):
    a.set_title(title,loc='left')
    a.set(xlabel=x,ylabel=y)
    if log:a.set_yscale('log')
def threshold(a):
    a.axhline(1,color='#5a666e',ls='--',lw=1.1)
def save(fig,name):
    for fmt in ['png','pdf']:
        fig.savefig(OUT/(name+'.'+fmt),bbox_inches='tight',pad_inches=.13,dpi=240,facecolor='white')
    plt.close(fig)
def modes():
    s=table('modal_spectrum')
    fig,ax=plt.subplots(2,2,figsize=(11,7.2),layout='constrained')
    ax=ax.ravel()
    for i,(key,load,title) in enumerate([('born',0,'a   Open-circuit Born'),('cie',0,'b   Open-circuit CIE'),
                    ('bare_gr',4,'c   Loaded product without the shift'),('cie',4,'d   PS-CIE with the shift')]):
        a=ax[i]
        for q,c,m in zip([5,20,100,500,2000],[teal,blue,gold,red,purple],['o','s','^','D','v']):
            rows=sel(s,kind='bright',q=q,y=load)
            draw(a,rows,'chi',key,marker=m,label=f'Q = {q:,}',color=c,ms=4,mfc='white')
        group(a,title,'Real contrast  χ','Spectral radius',log=i<2)
        threshold(a)
        a.set_xticks(range(1,11));a.set_xlim(.7,10.3)
        if i==0:a.legend(ncol=2,loc='upper left',fontsize=8.2)
        if i==0:a.set_ylim(.33,3e4)
        if i==1:a.set_ylim(.32,500)
        if i==2:a.set_ylim(.04,.26)
        if i==3:a.set_ylim(.31,1.06)
    save(fig,'modal_sweep')
    fig,ax=plt.subplots(2,2,figsize=(11.3,7.6),layout='constrained')
    a,b,c,d=ax.ravel()
    scan=table('load_scan')
    for case,name,clr in [('bright','Bright resonance',teal),('dark','Dark resonance',purple),('mixed','Coupled pair',red)]:
        data=sel(scan,q=500,kind=case)
        draw(a,data,'y','norm_g',color=clr,label=name)
    group(a,'a   Same load, different mode geometry','Normalized conductance  y',r'$\|G_v\|_2$')
    a.legend(loc='center right',bbox_to_anchor=(1,.69));a.set_ylim(.1,90)
    nd=table('near_dark')
    w=np.linspace(0,.40,401)
    for q,col in zip([5,20,500],[blue,teal,red]):
        y=4;g=.05/(.5/q+w**2*y/(1+.25*y))
        b.plot(w,np.hypot(.6,g)*10/7,color=col,label=f'Q = {q}')
        data=sel(nd,q=q,y=y,chi=10)
        draw(b,data,'coupling','cie','o',color=col,mfc='white')
    group(b,'b   Weak coupling limits PS-CIE','Port coupling  w',r'$\rho(T_{0.6})$,  $\chi=10$,  $y=4$')
    threshold(b);b.legend(loc='upper right');b.axvline(.262369,ls=':',lw=1.4,color=red)
    b.annotate('0.2624',(.262369,1.35),xytext=(.285,3.3),arrowprops={'arrowstyle':'->','color':dark},fontsize=9)
    m=table('mixed_exact');p=sel(m,chi=10,q=500)
    draw(c,p,'y','rho',label=r'$\rho(T_{0.6})$',color=teal)
    draw(c,p,'y','sigma',label=r'$\|T_{0.6}\|_2$',color=red)
    c.axvline(4/9,color=dark,ls=':',lw=1.3)
    c.scatter([4/9],[.92789],color=teal,zorder=4)
    c.annotate(r'$y^*=4/9$',(4/9,.92789),xytext=(1.15,.86),fontsize=10,
               arrowprops={'arrowstyle':'->','color':dark})
    group(c,'c   The radius has an interior minimum','Normalized conductance  y','Coupled pair,  χ = 10',False)
    threshold(c);c.set_ylim(.62,3.85);c.legend(loc='upper left',bbox_to_anchor=(.19,1.0))
    h=sel(table('mixed_trace'),q=500,chi=10)
    for y,t,col in [(0,'Open',blue),(1,'Matched',red),(4/9,r'Critical  $y^*=4/9$',teal)]:
        data=sel(h,y=y)
        draw(d,data,'step','sigma',color=col,label=t)
    group(d,'d   Critical loading gives transient growth','Forward steps  k',r'$\|T_{0.6}^k\|_2$,  $\chi=10$')
    d.annotate('3.78 at k = 13',(13,3.78),xytext=(78,8e2),arrowprops={'arrowstyle':'->','color':dark},fontsize=9)
    d.set_xlim(-4,324);d.set_ylim(3e-9,1e8);d.legend(loc='upper right')
    save(fig,'shaping')
def histories():
    f=table('drive_trace');inv=table('inverse_trace')
    fig,ax=plt.subplots(2,2,figsize=(11.3,7.45),layout='constrained')
    a,b,c,d=ax.ravel()
    for arm,name,col in [('CIE','CIE',red),('PS-CIE','PS-CIE',teal),('DR','DR',blue),('P-DR','Port-DR',purple),
                         ('P-PR','Port-PR',gold)]:
        draw(a,sel(f,kind='bright',arm=arm,mode='ports'),'step','error',label=name,color=col)
    group(a,'a   Bright cavity, port excitation','Forward steps','Worst relative VIE residual')
    a.legend(ncol=2,loc='upper right');a.set(xlim=(-1,160),ylim=(2e-9,1e7))
    for arm,mode,name,col,ls in [('PS-CIE','body','PS-CIE, volume',red,'-'),('PS-CIE','ports','PS-CIE, ports',teal,'-'),
                                  ('P-DR','body','Port-DR, volume',purple,'--'),('P-DR','ports','Port-DR, ports',blue,'-')]:
        draw(b,sel(f,kind='dark',arm=arm,mode=mode),'step','error',label=name,color=col,ls=ls)
    group(b,'b   Dark cavity, same reference','Forward steps','Worst relative VIE residual')
    b.legend(ncol=2,loc='upper right',fontsize=8.1);b.set(xlim=(-1,160),ylim=(2e-9,1e7))
    for v in (a,b):v.axhline(1.e-8,color=dark,ls=':',lw=1.)
    for arm,label,col,m in [('DR','DR',blue,'s'),('PS-CIE','PS-CIE',teal,'o'),('P-DR','Port-DR',purple,'D')]:
        data=sel(inv,q=500,truth=10,arm=arm)
        cost=np.r_[0,np.cumsum(values(data,'inner_n')[:-1])]
        c.plot(cost,values(data,'rel_s'),label=label,marker=m,color=col,mfc='white')
    group(c,'c   One-parameter GN inversion','Cumulative inner iterations','Relative scattering error')
    c.legend(loc='center',bbox_to_anchor=(.625,.42));c.set_ylim(1e-9,5)
    r=sel(table('inverse'),q=500)
    for arm,label,col,m in [('DR','DR',blue,'s'),('PS-CIE','PS-CIE',teal,'o'),('P-PR','Port-PR',gold,'^'),('P-DR','Port-DR',purple,'D')]:
        data=sel(r,arm=arm,status='converged')
        draw(d,data,'truth','inner_total',marker=m,color=col,mfc='white',label=label)
    group(d,'d   Inner work across target contrast','True contrast  χ','Inner iterations to GN tolerance',False)
    d.legend(loc='upper center',ncol=2);d.set_xticks(range(1,11))
    save(fig,'histories')
def t4():
    arows=table('t4_certified')
    if len(arows)!=52:return
    fig,axs=plt.subplots(1,3,figsize=(13.3,3.75),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.18]})
    for j,(label,col) in enumerate([('TwoCubes',teal),('CubeSpheres',blue)]):
        a=axs[j]
        for beta,t,ls,m,cl in [(0,'Born','-','o',blue),(6,'CIE, β = 6','--','s',teal)]:
            data=sorted(sel(arows,name=label,beta=beta),key=lambda r:int(r['mhz']))
            a.plot(values(data,'mhz')/1000,values(data,'bound'),color=cl,ls=ls,marker=m,mfc='white',label=t)
            for row in data:
                if row.get('ritz'):
                    a.scatter(float(row['mhz'])/1000,float(row['ritz']),marker='x',color=cl,s=40,zorder=5)
        group(a,('a   ' if j==0 else 'b   ')+label,'Training frequency (GHz)','Upper bound on spectral radius',False)
        threshold(a);a.set_ylim(0,max(1.08,1.06*max(values(sel(arows,name=label),'bound'))))
        a.legend(loc='lower center',ncol=2,fontsize=8)
        d=json.loads((SRC/'t4'/(label+'.json')).read_text())['audit']
        y=1-j
        total=0
        for i,v in enumerate(d):
            this=float(v['audit_seconds'])
            axs[2].barh(y,this,left=total,height=.48,edgecolor='white',color=col if v['completed_in_budget'] else red)
            axs[2].text(total+this/2,y,str(v['step']),ha='center',va='center',fontsize=9,color='white')
            total+=this
        axs[2].text(total,y+.34,f'{total:.1f} s',ha='right',va='center',color=dark)
    a=axs[2];a.set_yticks([1,0],['TwoCubes','CubeSpheres'])
    a.set_ylim(-.5,1.68);a.set_xlim(0,219)
    a.set_title('c   Time spent on physical audits',loc='left')
    a.set_xlabel('Summed audit time (s)')
    a.set_xticks([0,50,100,150,210]);a.axvline(210,color=dark,lw=1.,ls='--')
    save(fig,'t4_checks')
if __name__=='__main__':
    if len(sys.argv)==1 or 'modes' in sys.argv:modes();histories()
    if (SRC/'t4_certified.csv').exists():t4()
