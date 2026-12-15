"""Paired material endpoints, stress curves and independent grid transfer."""
from graphics_b import *
from matplotlib.colors import LinearSegmentedColormap, Normalize
arms=['S1','R003','S2','G013','G024','G019']
colors=[ink,gold,blue,rust,teal,purple]
def cohort():
    rs=csvread(OUT/'samples.csv')
    fig,ax=plt.subplots(1,2,figsize=(13.8,6.7),gridspec_kw=dict(width_ratios=[1,1.15]))
    fig.subplots_adjust(left=.084,right=.97,top=.79,bottom=.185,wspace=.27)
    a,b=ax
    panel(a,'a   16 layouts on eight materials','x')
    m={r['arm']:float(r['rel']) for r in csvread(OUT/'summary.csv') if r['key']=='new'}
    names=sorted(m,key=m.get,reverse=True)
    for j,n in enumerate(names):
        q=[float(r['rel']) for r in rs if r['key']=='new' and r['arm']==n]
        c=colors[arms.index(n)] if n in arms else (teal if n=='B031' else muted)
        a.plot([min(q),max(q)],[j,j],lw=1.3,color=c,alpha=.45)
        a.scatter(q,np.full(8,j),s=15,c=c,alpha=.44,edgecolor='none')
        a.scatter([m[n]],[j],c=c,s=52,marker='D',edgecolor='white',lw=.65,zorder=5)
    a.set_yticks(range(len(names)),names,fontsize=9.6);a.set_xlabel('Relative material error    /    diamond = median',labelpad=8)
    a.set_xscale('log');a.set_xticks([.3,.45,.65,1.,1.5,2.,3.],['.30','.45','.65','1','1.5','2','3'])
    a.minorticks_off();a.axvline(.45,ls='--',lw=1,c=teal);a.set_ylim(-.8,len(names)-.35)
    a.set_xlim(.275,max(float(q['rel']) for q in rs if q['key']=='new')*1.14)
    panel(b,'b   Retest on the same two cohorts','y')
    x=np.array([0,1,2,3,4])
    order=['S1','R003','S2','G013','B031']
    for i,k in enumerate(['new','confirm']):
        pairs=np.array([[float(q['rel']) for q in rs if q['arm']==n and q['key']==k] for n in order])
        z=x+(-.112 if not i else .112)
        c=blue if not i else rust
        a0=np.median(pairs,axis=1);q1,q3=np.quantile(pairs,[.25,.75],axis=1)
        b.vlines(z,q1,q3,color=c,lw=6,alpha=.35)
        b.scatter(z,a0,s=80,c=c,marker='o' if not i else 's',linewidth=.9,edgecolor='white',zorder=3,label='First eight' if not i else 'Second eight')
    b.axhline(.45,c=teal,lw=1,ls='--');b.axhspan(.33,.45,color=teal,alpha=.05)
    b.set_xticks(x,order);b.set_ylim(.365,.775);b.set_ylabel('Relative material error    /    median and IQR')
    b.legend(loc='upper right',ncol=2);b.set_xlim(-.45,4.45)
    finish(fig,'cohorts','A local rank gain does not determine the reconstruction error',
           'Each dot in a is one material. The same noise draws are used across layouts. B031 is a retrospective check. All forward grids are 16³ and reconstructions are 8³.')
def dose():
    rows=csvread(OUT/'summary.csv');fig,(a,b)=fig2(13.8,6.55);fig.subplots_adjust(top=.72,bottom=.205)
    keys=['tilt8','m05','m10','m30','m50']
    for axis,k,lbl in [(a,'rel','a   Relative material error'),(b,'IoU','b   Intersection over union')]:
        panel(axis,lbl,'y')
        x=[0,.05,.10,.30,.50]
        for i,n in enumerate(arms):
            y=[float(next(r for r in rows if r['arm']==n and r['key']==t)[k]) for t in keys]
            axis.plot(x,y,lw=2,marker=['o','^','d','X','s','P'][i],ms=7,color=colors[i],mec='white',mew=.6,label=n)
        axis.set_xticks(x,['0','.05','.10','.30','.50'])
        axis.set_xlabel('Position half-range  /  mm',labelpad=10)
        axis.set_xlim(-.02,.522)
    a.set_ylim(.75,2.71);b.set_ylim(-.022,.389)
    fig.legend(*a.get_legend_handles_labels(),loc='upper left',ncol=6,bbox_to_anchor=(.067,.89),columnspacing=2.1)
    finish(fig,'tolerance','Error under joint electrical, angular and position uncertainty',
           'Eight paired assemblies, 8³ to 8³. The zero-position point still includes tilt, ESR and phase errors. Direct inversion after empty subtraction. No geometry correction.')
def initials():
    rows=csvread(OUT/'starts/diagnosis.csv');tab=csvread(OUT/'starts/summary.csv')
    fig,(a,b)=fig2(13.8,6.5);fig.subplots_adjust(bottom=.2,wspace=.27)
    panel(a,'a   Local prediction vs finite signal')
    cal=csvread(OUT/'starts/calibration.csv')
    for r in cal:
        n=r['id'];x=float(r['alignment'])
        vals=np.array([float(t['cos_data']) for t in rows if t['arm']==n and t['key']=='new'])
        c={'G019':purple,'R007':gold,'M004':rust,'G013':teal}.get(n,muted)
        a.vlines(x,min(vals),max(vals),color=c,lw=1.6)
        a.scatter(np.full(8,x),vals,s=18,c=c,alpha=.53,lw=0)
        if n in ('G019','R007','M004','G013'):
            a.text(x+(.025 if n in ('R007','G019') else (.028 if n=='G013' else -.017)),np.min(vals)-.04,n,color=c,fontsize=11,weight='bold',ha='left' if n in ('R007','G019','G013') else 'right',va='top')
    a.axhline(0,color=ink,lw=.9,ls='--')
    a.set(xlim=(.2,1.035),ylim=(-.68,1.12),xlabel='Calibration sphere cosine at zero',ylabel='Material cosine at zero')
    panel(b,'b   Same data and loss, two starting points','y')
    ns=['G019','R007','M004','G013','G024','S2']
    for j,n in enumerate(ns):
        for k,l,c in [('zero',-.17,ink),('sphere',.17,teal)]:
            q=float(next(r['rel'] for r in tab if r['arm']==n+'_'+k and r['key']=='new'))
            b.bar(j+l,q,.33,color=c,label=({'zero':'Empty','sphere':'Known sphere'}[k] if j==0 else None))
    b.set_xticks(range(len(ns)),ns);b.set_ylim(0,1.79);b.set_ylabel('Median relative material error')
    b.legend(loc='upper right',ncol=2)
    finish(fig,'starts','G019 has a strong local spectrum but fails from the empty cavity',
           'Retrospective test. Panel a uses the known sphere on the horizontal axis. The vertical axis requires the actual material and is offline only. Panel b uses no oracle selection.')
def transfer():
    fig,(a,b)=fig2(13.8,6.5);fig.subplots_adjust(top=.74,bottom=.19)
    for axis,k,p,lbl in [(a,'m30','cross','a   First eight   /   8³ to 8³'),(b,'lot16','transfer','b   Second eight   /   16³ to 8³')]:
        panel(axis,lbl,'y')
        rows=csvread(OUT/p/'summary.csv')
        for j,n in enumerate(arms):
            y=[float(next(q['rel'] for q in rows if q['key']==k and q['arm']==n+'_'+m)) for m in ('E','S')]
            axis.plot([j,j],y,color=gray,lw=3,zorder=1)
            for i,c in enumerate([ink,teal]):
                axis.scatter(j,y[i],s=72,c=c,marker=['o','s'][i],zorder=3,label=(['Direct','Sphere covariance'][i] if j==0 else None))
                if i:axis.text(j,y[i]-.093,'%.2f'%y[i],ha='center',va='top',fontsize=9.8,color=teal)
        axis.set_xticks(range(len(arms)),arms);axis.set_ylim(.06,max(2.89,max(float(q['rel']) for q in rows if q['key']==k)*1.08))
        axis.set_xlim(-.45,len(arms)-.55)
    ylim=max(a.get_ylim()[1],b.get_ylim()[1])
    for axis in (a,b):axis.set_ylim(.06,ylim)
    a.set_ylabel('Median relative material error')
    fig.legend(*a.get_legend_handles_labels(),loc='upper left',ncol=2,bbox_to_anchor=(.067,.89),columnspacing=2.1)
    finish(fig,'transfer','Does a robust layout transfer to a second set of assemblies?',
       'Six matched schedules. Each pairing uses identical raw waves and a zero start. A relative error of 1 can indicate an empty image, as in G019. The two groups are distinct.')
if __name__=='__main__':
    cohort();dose();initials()
    if (OUT/'transfer/summary.csv').exists():transfer()
