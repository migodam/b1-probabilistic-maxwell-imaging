"""Mechanism, conditioning, cross-stage and high-contrast replication panels."""
from plots114 import *
from matplotlib.colors import TwoSlopeNorm
def bright():
    f=plt.figure(figsize=(9.85,5.88))
    gs=f.add_gridspec(2,2,wspace=.32,hspace=.55)
    a=f.add_subplot(gs[0,0])
    rows=read(E/'bright_bound.csv')
    for k in ['Bare','Port','Soft','SoftPort']:
        r=sub(rows,method=k)
        a.plot(data(r,'r'),data(r,'minimum'),label=k,color=colors[k])
    a.axhline(0,color=INK,lw=.9,ls=':');a.set_xlim(5,11);a.set_ylim(-32,4)
    a.set_xlabel('Contrast bound r');a.set_ylabel('Sharp lower bound m')
    a.legend(ncols=2,loc='lower left',handlelength=1.4,columnspacing=1)
    a.grid(axis='y');title(a,'a    Worst-case directional certificate')
    a=f.add_subplot(gs[0,1])
    rs=read(E/'bright_trace.csv')
    t=sub(rs,r=11.,noise=0.,method='SoftPort')
    a.semilogy(data(t,'index')+1,data(t,'material'),color=TEAL,label='SoftPort')
    a.scatter([1],[1],s=52,marker='x',color=RUST,zorder=5)
    a.text(2.,1.,'Three controls stop',va='center',color=RUST,fontsize=8,bbox=dict(fc='white',ec='none',pad=.8))
    a.scatter([1],[float(sub(read(E/'bright_numeric.csv'),method='Direct',r=11.,noise=0.)[0]['material'])],color=INK,s=24)
    a.text(2.,6e-16,'Direct inversion',va='center',fontsize=8)
    a.set_xlabel('Physical trial number');a.set_ylim(4e-17,100);a.set_xlim(0,24)
    a.set_ylabel('Relative material error');a.grid(axis='y')
    title(a,'b    Clean data   ·   r = 11')
    a=f.add_subplot(gs[1,0])
    rows=sub(read(E/'noise.csv'),pilot=0,r=11.)
    for i,k in enumerate(['Direct','SoftPort','WidePort','Wide','Linear']):
        y=data(sub(rows,method=k),'material')
        assert len(y)==32
        a.scatter(i+np.random.default_rng(19).uniform(-.15,.15,len(y)),y,s=11,alpha=.71,color=colors[k])
        a.hlines(np.median(y),i-.26,i+.26,color=INK,lw=1.65)
    a.set_yscale('log');a.axhline(.2,ls='--',color=RUST,lw=.85);a.grid(axis='y')
    a.set_ylabel('Relative material error')
    a.set_xticks(range(5),['Direct','SoftPort','WidePort','Wide','Linear'],fontsize=8)
    title(a,'c    Noisy data   ·   32 seeds   ·   r = 11')
    a=f.add_subplot(gs[1,1])
    rows=sub(read(E/'directions.csv'),version='formal',nf=1,cohort='fresh')
    for j,key in enumerate(['Bare','Port','Soft','SoftPort']):
        r=sub(rows,method=key)
        x=np.zeros(12)+j+np.linspace(-.14,.14,12)
        a.scatter(x,data(r,'direction'),s=16,color=colors[key],zorder=3)
        a.hlines(np.median(data(r,'direction')),j-.26,j+.26,color=INK,lw=1.6,zorder=4)
    a.axhline(0,ls='--',color=RUST,lw=.85)
    a.grid(axis='y');a.set_ylabel(r'Toward truth  $-F^\prime[D]/2$')
    a.set_xticks(range(4),['Bare','Port','Soft','SoftPort'])
    title(a,'d    114 modes   ·   first data step')
    save(f,'bright')
def stages():
    f,axes=plt.subplots(1,3,figsize=(10.7,3.42),gridspec_kw={'wspace':.35,'width_ratios':[1.08,1,1.12]})
    rows=sub(read(E/'prefix.csv'),batch='blind')
    methods=['DBIM','CIE','Bare','Port','Soft','SoftPort']
    a=axes[0]
    for j,m in enumerate(methods):
        rr=sub(rows,method=m)
        x=[1,2,3,4,5,6,8,10,12]
        y=[data(sub(rr,cut=k),'pass_fine').sum() for k in x]
        a.step(x,y,where='post',color=colors[m],ls=['-',':','--','-','--','-.'][j],label=m,lw=1.6)
    a.set_xticks([1,3,5,8,10,12]);a.set_yticks([0,3,6,9,12])
    a.set_ylabel('Joint passes / 12');a.set_xlabel('Time limit (s)');a.set_ylim(-.4,12.6)
    a.grid(axis='y')
    a.legend(loc='upper center',bbox_to_anchor=(1.6,1.35),ncol=6)
    title(a,'a    Same wall-clock limit')
    a=axes[1]
    for j,m in enumerate(methods):
        ys=[]
        for k,cut in enumerate(['warm','end']):
            y=data(sub(rows,method=m,cut=cut),'pass_fine').sum()
            ys.append(y)
            a.scatter(j+(-.08 if k==0 else .08),y,s=34,facecolor=colors[m] if k else 'white',
                 edgecolor=colors[m],lw=1.3,zorder=3)
        a.plot([j-.08,j+.08],ys,color=colors[m],alpha=.7)
    a.set_xticks(range(len(methods)),methods,rotation=34,ha='right')
    a.set_yticks([0,3,6,9,12]);a.set_ylim(-.5,12.6);a.grid(axis='y')
    title(a,'b    Voxel (○) to final (●)')
    a=axes[2]
    r=sub(read(E/'swaps.csv'),reference=32)
    order2=['PortToBare','SoftToBare','SoftPortToBare','BareToSoftPort','DBIMToSoftPort','CIEToSoftPort']
    vals=[data(sub(r,method=m),'pass_fine').sum() for m in order2]
    y=np.arange(len(vals))
    a.barh(y,vals,color=[TEAL]*3+[BLUE]*3,height=.65)
    a.set_yticks(y,[m.replace('To',' → ') for m in order2],fontsize=7.3)
    a.invert_yaxis();a.set_xticks([0,3,6,9,12]);a.set_xlim(0,13.9);a.grid(axis='x')
    a.set_xlabel('Joint passes / 12')
    for i,v in enumerate(vals):a.text(v+.25,i,str(int(v)),va='center',fontsize=8)
    title(a,'c    Swap the refinement')
    pos=a.get_position();a.set_position([pos.x0+.074,pos.y0,pos.width*.79,pos.height])
    save(f,'stages')
if __name__=='__main__':
    bright();stages()

