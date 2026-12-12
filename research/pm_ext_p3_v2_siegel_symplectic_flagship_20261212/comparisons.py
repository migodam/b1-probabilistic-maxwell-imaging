"""Render measured comparisons, block-graph weights and paired endpoint accuracy."""
from figures import *
from cavity import B,B0,freq,ids,groups
from joint import i,j
def network():
    # B04: the largest individual Rel-L2 loss of the original method compared to direct at 80 dB.
    n=read(E/'blind_nodes.csv')
    fig=plt.figure(figsize=(10.7,6.8))
    gs=fig.add_gridspec(2,2,width_ratios=[1.36,1],hspace=.58,wspace=.38)
    ax=fig.add_subplot(gs[0,0])
    case='B04_80.npz'
    q=load(B/'pred/graph_chord'/case)
    z=load(B/'pred/net_chord'/case)
    orient=z['stale'][:,B0];t=orient.ravel();sw=np.r_[1,t]
    M=flip(q['graph'],sw)
    for k in range(4):
        for l in range(8):
            node=1+k*8+l
            if k<3:
                val=M[node,node+8];ax.plot([k,k+1],[l,l],lw=.55+2.4*np.sqrt(abs(val)/np.max(abs(q['couplings']))),
                        color=teal if val>0 else red,alpha=.76,zorder=1)
            if abs(M[0,node])>.00002:
                ax.plot([k-.22,k],[l+.21,l],lw=.4+min(2.8,10*abs(M[0,node])**.5),
                      color=teal if M[0,node]>0 else red,zorder=1)
            for m in range(l+1,8):
                w=M[node,node+m-l]
                if abs(w)<.0015:continue
                ax.add_patch(FancyArrowPatch((k,l),(k,m),connectionstyle='arc3,rad=.18',
                             arrowstyle='-',lw=.3+min(1,abs(w)**.5*4),color=muted,alpha=.5,zorder=0))
        ax.scatter(np.full(8,k),range(8),s=52,c=np.where(q['pol'][k,B0]<0,red,navy),
                   edgecolors='white',linewidths=.8,zorder=2)
    ax.set_xticks(range(4),['2.985','3.000','3.345','3.360'])
    ax.set_yticks(range(8),list(map(str,B0)))
    ax.set(xlim=(-.37,3.7),ylim=(7.48,-.48),ylabel='Hidden port',xlabel='Frequency (GHz)')
    title(ax,'a','B04 at 80 dB, joint signs after a polarity fault')
    ax=fig.add_subplot(gs[0,1])
    for k,arm in enumerate(['orig','chord']):
        sub=subset(n,obj='B04',db=80,arm=arm)
        for m,name in enumerate(['blank','unlinked','joint']):
            u=np.array([[int(str(b) in row['sign_'+name].split(',')) for b in B0] for row in sub])
            for f in range(4):
                x=f+4.65*k;y=2-m
                ax.add_patch(Rectangle((x-.46,y-.39),.92,.78,fc=red if u[f].any() else '#dbeeea',ec='white',lw=.25))
                ax.text(x,y,str(int(u[f].sum())) if u[f].any() else '0',ha='center',va='center',
                        color='white' if u[f].any() else teal,weight='bold',fontsize=9)
        ax.text(1.5+4.65*k,2.7,['Cayley','Disk'][k],ha='center',weight='bold')
    ax.set(xlim=(-.54,8.2),ylim=(-.48,3.1));ax.set_yticks(range(3),['Joint','No links','Blank'])
    ax.set_xticks(np.r_[np.arange(4),np.arange(4)+4.65],['1','2','3','4']*2)
    ax.spines[['bottom','left']].set_visible(False);ax.tick_params(length=0)
    ax.set_xlabel('Fitted band');title(ax,'b','Wrong ports without injected flips')
    ax=fig.add_subplot(gs[1,0]);grid(ax);ax.set_yscale('log')
    for z,arm in enumerate(['orig','cayley','chord','project']):
        sub=subset(n,arm=arm)
        color=[red,gold,teal,navy][z]
        xs=np.arange(4)+(z-1.5)*.175
        for k,x in enumerate(xs):
            a=col(subset(sub,k=k),'orb');p=np.percentile(a,[0,25,50,75,100])
            ax.vlines(x,p[0],p[4],lw=.85,color=color);ax.vlines(x,p[1],p[3],lw=4.5,color=color)
            ax.hlines(p[2],x-.062,x+.062,lw=1.25,color='black')
        ax.plot([],[],lw=3,color=color,label=['LOCO Cayley','Fixed Cayley','Disk','Projection'][z])
    ax.set(xticks=range(4),xticklabels=['2.985','3.000','3.345','3.360'],ylabel='Orbit error',xlabel='Frequency (GHz)')
    ax.legend(ncols=2,loc='upper right');title(ax,'c','Orbit error across the four bands')
    ax=fig.add_subplot(gs[1,1]);grid(ax,'x')
    methods=['orig','cayley','chord','project']
    for k,s in enumerate(['blank','unlinked','joint','x']):
        values=[sum(col(subset(n,arm=q),s)>0) for q in methods]
        ax.plot(values,np.arange(4)+.19*(k-1.5),marker=['o','v','s','D'][k],ls='none',
                color=[red,gold,teal,navy][k],markersize=5.1,label=['Blank','No links','Joint','Rerouted'][k])
    ax.set(xlim=(-.6,12),ylim=(3.6,-.6),xlabel='Frequency blocks in error  /  64')
    ax.set_yticks(range(4),['LOCO Cayley','Fixed Cayley','Disk','Projection'])
    ax.legend(ncols=2,loc='lower right',columnspacing=1.1,handlelength=1.)
    title(ax,'d','Paired direction errors')
    export(fig,'block_graph')
def endpoints():
    data=read(E/'blind_material.csv')
    fig=plt.figure(figsize=(10.6,6.95))
    gs=fig.add_gridspec(2,2,width_ratios=[1.5,1],hspace=.58,wspace=.38)
    ax=fig.add_subplot(gs[0,0])
    names=['orig_pol','orig_blank','chord_joint','direct','exchange']
    for h,obj in enumerate(ids):
        d=subset(data,db=80,obj=obj)
        y=[float(subset(d,method=m)[0]['rel6']) for m in names]
        ax.plot(range(len(y)),y,color='#afbdc6',lw=.85)
        for x,a in enumerate(y):ax.scatter(x,a,c=gcolors[names[x]],marker='o',s=25,edgecolor='white',linewidth=.55,zorder=3)
    ax.set_xticks(range(5),['Polarity\nfault','Cayley','Joint','One-stage','Rerouted'])
    title(ax,'a','Eight paired material estimates, 80 dB')
    ax.set_ylabel('Material error, 6³');grid(ax)
    ax=fig.add_subplot(gs[0,1])
    for l,db in enumerate([65,80]):
        a=subset(data,method='chord_joint',db=db);b=subset(data,method='direct',db=db)
        delta=1e4*(col(a,'rel6')-col(b,'rel6'))
        ax.barh(np.arange(8)+.16*(l-.5),delta,.16,color=[teal,navy][l],label=str(db)+' dB')
    ax.axvline(0,color=muted,lw=.8);ax.legend(loc='upper right')
    title(ax,'b','Joint minus one-stage')
    ax.set_yticks(range(8),ids);ax.set_xlabel(r'Paired material difference  ($10^{-4}$)');ax.invert_yaxis();grid(ax,'x')
    ax=fig.add_subplot(gs[1,0])
    for j,k in enumerate(['h1','h2']):
        for h,m in enumerate(names[1:]):
            v=100*col(subset(data,method=m,db=80),k);x=j+np.linspace(-.31,.31,4)[h]
            ax.scatter(x+np.linspace(-.04,.04,8),v,s=16,color=gcolors[m],alpha=.59,label=titles[m] if not j else None)
            ax.hlines(np.median(v),x-.063,x+.063,lw=1.8,color=gcolors[m])
    ax.set_xticks([0,1],['New receivers (H1)','New frequency (H2)'])
    ax.set_ylabel('Relative wave error (%)');grid(ax)
    ax.legend(ncols=2,loc='upper right',columnspacing=.7)
    title(ax,'c','Unused wave predictions, 80 dB')
    ax=fig.add_subplot(gs[1,1])
    for j,m in enumerate(['orig_blank','chord_joint','project_joint','direct','secant','exchange']):
        u=subset(data,method=m,db=80)
        a=col(u,'total_cpu');b=col(u,'total_wall')
        ax.hlines(j,np.median(a),np.median(b),color='#a2b8c0',lw=1.1)
        ax.scatter(np.median(a),j,s=27,color=navy,label='CPU' if j==0 else None,zorder=3)
        ax.scatter(np.median(b),j,s=27,marker='s',color=teal,label='Wall' if j==0 else None,zorder=3)
    ax.set_yticks(range(6),['Cayley','Joint','Projected','One-stage','Secant','Rerouted'])
    ax.set(xscale='log',xlabel='Median total time (s)',xlim=(.6,17.5),ylim=(5.55,-.5))
    ax.set_xticks([1,2,5,10,15],['1','2','5','10','15']);ax.legend(loc='lower right')
    title(ax,'d','Pricing the first stage and pilot');grid(ax,'x')
    export(fig,'endpoints')
if __name__=='__main__':network();endpoints()
