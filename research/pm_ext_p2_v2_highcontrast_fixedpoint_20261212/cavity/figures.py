"""Render main and falsification figures directly from the public evidence."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from plots import *
E=HERE/'evidence'
NAMES=[f'{g}_e{e:02d}' for g in ('shell','hollow','gap') for e in (6,9,12)]
DISPLAY=['Shell','Hollow','Pair']
TITLES=['Eccentric core–shell','Hollow cube','Coupled pair']
spec=[('DBIM',GREY,'--','DBIM–LM'),('Bare',BLUE,'-.','LM, no damping'),
      ('CIE',RUST,'-','Modal CIE'),('Port',TEAL,'-','Port continuation')]
def traces():
    t=read(E/'trace.csv');s=read(E/'scores.csv')
    f,axs=plt.subplots(2,3,figsize=(9.8,5.6),gridspec_kw={'wspace':.2,'hspace':.27})
    for j,case in enumerate(NAMES[1::3]):
        a,b=axs[:,j]
        title(a,'('+chr(97+j)+')  '+TITLES[j])
        tmax=0.
        for m,col,ls,lab in spec:
            q=sub(t,case=case,method=m)
            target=int(sub(s,case=case,method=m,reference=24)[0]['selected'])
            time=data(q,'sec');tmax=max(tmax,time.max())
            keep=data(q,'improved')>0
            ids=np.maximum.accumulate(np.where(keep,np.arange(len(q)),0))
            good=np.where(data(q,'index')==target)[0][0]
            for ax,key in ((a,'best'),(b,'rel')):
                y=data(q,key)[ids]
                ax.step(time,y,where='post',color=col,ls=ls,lw=1.55,label=lab)
                ax.scatter(time[good],y[good],color=col,edgecolors='white',s=22,zorder=5,linewidth=.5)
        for ax in (a,b):
            ax.set(xlim=(0,tmax*1.04));ax.grid(axis='y')
            if j:ax.tick_params(labelleft=False)
        a.set(yscale='log',ylim=(.008,1.65));a.tick_params(labelbottom=False)
        b.set(xlabel='Training time (s)',ylim=(0,2.06),yticks=[0,.5,1.,1.5,2.])
        b.axhline(.5,c=INK,ls=':',lw=.7)
    axs[0,0].set_ylabel('Best raw training residual')
    axs[1,0].set_ylabel('Relative material error')
    axs[0,0].legend(ncols=4,loc='lower left',bbox_to_anchor=(-.09,1.19),handlelength=2.6)
    save(f,'pec_convergence')
def mechanism():
    rows=read(E/'cone.csv');s=read(E/'scores.csv')
    f,axs=plt.subplots(2,2,figsize=(9.4,6.0),gridspec_kw={'hspace':.5,'wspace':.27})
    markers=['o','s','^'];cols=[BLUE,TEAL,RUST]
    for n,(xkey,heading) in enumerate([('eta','(a)  Relative tangent remainder'),('descent_measure','(b)  Alignment with target displacement')]):
        a=axs[0,n];title(a,heading)
        for j,case in enumerate(NAMES):
            q=sorted(sub(rows,case=case,stage=1),key=lambda r:float(r['h']))
            y=data(q,xkey)
            a.plot([j,j],y,color=GREY,lw=.85)
            for k in [0,1]:
                a.scatter(j,y[k],s=30,marker='o' if k==0 else 'D',color=[BLUE,TEAL][k],zorder=4)
        if not n:
            a.axhline(1,c=INK,lw=.8,ls='--')
            a.set_ylabel(r'$\eta$  at 1.8 GHz');a.set_yscale('log')
        else:
            a.axhline(0,c=INK,lw=.8,ls='--');a.set_ylabel('Cosine in data space')
        for x in (2.5,5.5):a.axvline(x,c=CLOUD,lw=.75)
        a.set_xticks(range(9),labels=['6','9','12']*3)
        a.grid(axis='y');a.set_xlim(-.49,8.49)
        for j,name in enumerate(DISPLAY):a.text(3*j+1,-.21,name,ha='center',transform=a.get_xaxis_transform(),fontsize=8)
    axs[0,0].legend([Line2D([],[],color=c,ls='none',marker=m,ms=5) for m,c in [('o',BLUE),('D',TEAL)]],
        ['Matched physical ports','Virtual damping, $h=2.55$'],loc='lower left',bbox_to_anchor=(-.04,1.16),ncols=2)
    for i,key in enumerate(['rel','H1']):
        a=axs[1,i];r=sub(s,reference=24)
        title(a,['(c)  Continuous contrast','(d)  Hidden probes'][i])
        mlist=['DBIM','Bare','CIE','Port']
        for j,case in enumerate(NAMES):
            vals=[float(sub(r,method=m,case=case)[0][key]) for m in mlist]
            a.plot(np.arange(4)+(j%3-1)*.1,vals,marker=markers[j//3],lw=.75,
                  color=cols[j//3],alpha=.85,markeredgecolor='white',markeredgewidth=.4)
        a.set_xticks(np.arange(4),labels=['DBIM','Bare','CIE','Port'])
        a.set_yscale('log');a.grid(axis='y')
        a.axhline([.5,.3][i],c=INK,ls=':',lw=.9)
        a.set_ylabel(['Relative material error','Scattered-wave relative error'][i])
        a.set_xlim(-.34,3.34)
    axs[1,0].legend([Line2D([],[],color=c,ls='-',lw=.8,marker=m,ms=4) for c,m in zip(cols,markers)],
              DISPLAY,ncols=3,loc='upper right',fontsize=7,labelspacing=.2,borderpad=.05,columnspacing=1.)
    save(f,'pec_mechanism')
def matrix():
    rows=read(E/'scores.csv')
    mlist=['DBIM','Fisher','Bare','Multi','CIE','Joint','Port','Adaptive']
    xlabels=['DBIM','Fisher','Bare','Multi','CIE','Joint','Port','Adaptive']
    cells=['S6','S9','S12','H6','H9','H12','P6','P9','P12']
    cmap=LinearSegmentedColormap.from_list('gap',['#006a60','#8bc5b8','#e9f2ef','#f6e6d7','#e6a077','#ad3920'])
    f,axs=plt.subplots(2,2,figsize=(9.2,7.05),gridspec_kw={'wspace':.23,'hspace':.38})
    for j,(metric,cut,cap,t) in enumerate([('rel',.5,1.5,'Relative material error'),('iou',.5,1,'Volume IoU'),
        ('H1',.30,1.,'Hidden-port error'),('H2',.30,1.,'Out-of-band error')]):
        a=axs.ravel()[j]
        u=np.array([[float(sub(rows,reference=24,case=case,method=m)[0][metric]) for m in mlist] for case in NAMES])
        v=1-u if metric=='iou' else u
        norm=TwoSlopeNorm(vmin=0,vcenter=cut,vmax=cap)
        a.imshow(v,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
        for (i,k),z in np.ndenumerate(u):
            c=min(1,max(0,norm(v[i,k])))
            a.text(k,i,f'{z:.2f}',ha='center',va='center',color='white' if c<.145 or c>.82 else INK,
                    fontsize=7.1,weight='bold' if k==6 else 'normal')
        a.set_xticks(range(len(mlist)),labels=xlabels,rotation=25,ha='right',fontsize=7.5)
        a.set_yticks(range(9),labels=cells)
        a.tick_params(length=0)
        for b in (2.5,5.5):a.axhline(b,c='white',lw=1.4)
        a.axvline(5.5,c='white',lw=1.4)
        for sp in a.spines.values():sp.set_visible(False)
        title(a,'('+chr(97+j)+')  '+t)
    save(f,'pec_scores')

def pair_coverage():
    from matplotlib.colors import ListedColormap
    rows=read(E/'cover_lines.csv')
    blocks=np.array([[int(r[k]) for k in 'ijrs'] for r in rows])
    f=plt.figure(figsize=(9.7,5.55))
    gs=f.add_gridspec(2,3,height_ratios=[1,1.13],wspace=.32,hspace=.53)
    for j,(block,m) in enumerate([(np.tile([0,4,8,12],(24,1)),'Fixed'),
            (np.tile(np.arange(16).reshape(4,4).T,(6,1)),'Cycle'),(blocks,'Cover')]):
        ax=f.add_subplot(gs[0,j])
        A=np.eye(16)[block].sum(axis=1)
        V=A.T@A;np.fill_diagonal(V,-1)
        k=int((V>0).sum()//2)
        ax.imshow(np.select([V<0,V>1,V==1],[1,3,2],0),vmin=0,vmax=3,interpolation='nearest',
                  cmap=ListedColormap(['#e7eef3','#8191a1','#45a790',INK]))
        ax.set(xticks=[0,5,10,15],yticks=[0,5,10,15])
        if j==0:ax.set_ylabel('Port index')
        title(ax,'('+chr(97+j)+f')  {m}   ·   {k}/120 pairs')
    y=np.arange(4)
    for col,label,xlabel in [(0,'rel','Relative material error'),(1,'H1','Hidden probe error'),(2,'H2','Out-of-band error')]:
        ax=f.add_subplot(gs[1,col])
        for j,m in enumerate(['Raw','Local','Decode','Global']):
            d=read(E/'cover_scores.csv')
            vals=data(sub(d,method=m,reference=24),label)
            color=[GREY,BLUE,RUST,TEAL][j]
            ax.scatter(vals,j+np.linspace(-.15,.15,len(vals)),s=15,c=color,lw=0,alpha=.64)
            ax.scatter(np.median(vals),j,marker='D',s=48,color=color,edgecolor='white',lw=.8,zorder=6)
        ax.axvline([.5,.3,.3][col],ls=':',c=INK,lw=1)
        ax.set(xscale='log',yticks=y,ylim=(3.45,-.45),xlabel=xlabel)
        if col==0:
            ax.set_xticks([.1,.2,.5,1.,2.],['0.1','0.2','0.5','1','2'])
            ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_yticklabels(['Raw','Local','Decode','Global'] if col==0 else ['']*4);ax.grid(axis='x')
        title(ax,'('+chr(100+col)+')  '+['Cover  ·  material','Cover  ·  H1','Cover  ·  H2'][col])
    save(f,'pec_cover')
def finer():
    f=plt.figure(figsize=(9.85,5.92))
    gs=f.add_gridspec(2,4,hspace=.55,wspace=.45,height_ratios=[1.25,1])
    t=read(E/'refined_scores.csv')
    labels=['BarePhys','CIEPhys','PortPhys','BareWind','PortWind']
    cols=[GREY,RUST,BLUE,VIOLET,TEAL]
    for j,key in enumerate(['rel_fine','H1']):
        ax=f.add_subplot(gs[0,2*j:2*j+2])
        for i,(m,col) in enumerate(zip(labels,cols)):
            d=np.array([data(sub(t,method=m,point=w,reference=24),key) for w in ['start','end']])
            ax.plot([i-.21,i+.21],d,c=col,lw=.78,alpha=.36)
            median=np.median(d,axis=1)
            ax.plot([i-.21,i+.21],median,c=col,lw=1.9)
            ax.scatter([i-.21,i+.21],median,c=['white',col],edgecolor=col,s=28,zorder=4,lw=1.25)
        ax.set(xticks=range(5),xticklabels=labels)
        ax.grid(axis='y')
        if j:ax.set_yscale('log')
        title(ax,'(a)  Material error on the 24³ reference' if j==0 else '(b)  Prediction error on the hidden probes')
    z=np.load(E/'refined_ambiguity.npz')
    a=f.add_subplot(gs[1,:2])
    for n,c,ls in [(6,BLUE,'-'),(12,TEAL,'--')]:
        d=z[f'sv{n}'];a.semilogy(np.arange(len(d))+1,d/d.max(),ls,c=c,label=f'{n}³')
    a.axvline(73.5,color=RUST,lw=1);a.axhline(1e-12,color=GREY,ls=':',lw=1)
    a.set(xlabel='Singular value index',ylabel='Relative magnitude',yticks=[1.,1e-6,1e-12,1e-18],ylim=(1e-19,10))
    title(a,'(c)  Rank of the material-to-moment map')
    a.legend(ncols=2,loc='center right')
    for j,key in enumerate(('plus12','minus12')):
        a=f.add_subplot(gs[1,j+2])
        a.imshow(z[key].reshape(12,12,12)[:,:,6].T,origin='lower',vmin=0,vmax=11,interpolation='nearest',cmap='cividis')
        title(a,'(d)  Contrast $x_+$' if j==0 else '(e)  Contrast $x_-$')
        a.set(yticks=[],xticks=[],xlabel='0 – 11')
    save(f,'pec_fine')

def spectrum():
    z=read(E/'spectral_summary.csv')
    f,ax=plt.subplots(2,2,figsize=(9.85,6.35),gridspec_kw={'hspace':.56,'wspace':.32})
    for j,role in enumerate(['bright','hidden']):
        a=ax[0,j]
        for m,k,lab,c,ls,mk in [('open','cie60','CIE-6  /  open',GREY,'--','o'),
            ('physical','cie60','CIE-6  /  physical',BLUE,'-.','s'),('damped','cie60','CIE-6  /  damped',RUST,'-','^'),
            ('damped','dr','Wave DR  /  damped',TEAL,'-','D')]:
            y=sub(z,role=role,load=m)
            a.plot(data(y,'Q'),data(y,k),label=lab,c=c,marker=mk,ms=4.5,ls=ls,markeredgecolor='white',markeredgewidth=.5)
        a.set(xscale='log',yscale='log',xlabel='Unloaded wall Q',xticks=[5,20,100,500,2000],ylim=(.47,380))
        a.set_xticklabels(['5','20','100','500','2,000']);a.axhline(1,color=INK,ls=':',lw=.85)
        a.grid(axis='y');a.minorticks_off()
        title(a,['(a)  Driven resonance  ·  2.0443 GHz','(b)  Undriven partner  ·  3.7901 GHz'][j])
    ax[0,0].legend(ncols=4,bbox_to_anchor=(-.08,1.23),loc='lower left',handlelength=2.9)
    ax[0,0].set_ylabel('Median spectral radius')
    t=read(E/'intervals.csv')
    d=[sub(t,case=m,beta=6.,Q=500)[0] for m in NAMES]
    a=ax[1,0]; x=np.arange(len(d))
    a.axhspan(0,1,fc='#fdf0de');a.axhline(1,ls=':',lw=1,c=INK)
    a.vlines(x,data(d,'first'),data(d,'lower'),color=GREY)
    a.scatter(x,data(d,'first'),marker='o',s=24,lw=.9,c='white',edgecolor=BLUE,label='Trace')
    a.scatter(x,data(d,'lower'),marker='D',s=23,lw=0,c=TEAL,label='+ second trace')
    a.set(ylabel='Lower bound on radius',ylim=(0.,5.48))
    a.legend(loc='lower left',ncol=2,fontsize=7.4,handletextpad=.3,borderaxespad=.1)
    title(a,'(c)  Any passive termination  ·  Q = 500,  β = 6')
    a=ax[1,1]
    for i,row in enumerate(d):
        a.plot([i,i],[(float(row[k])-float(row['fGHz']))*1000 for k in ['lo','hi']],lw=6.3,c='#a0bbcc',solid_capstyle='round')
    a.axhspan(-.3681644974,.3718355026,fc=TEAL,zorder=4,alpha=.96,label='Exact  ·  all β in [0, 6]')
    a.axhline(0,c='white',ls=':',lw=.8,zorder=5)
    a.set(ylabel='Detuning (MHz)',ylim=(-4.6,4.7),yticks=[-4,-2,0,2,4])
    title(a,'(d)  Excluded bands  ·  Q = 500')
    for j,a in enumerate(ax[1]):
        a.set_xticks(x,[v+str(e) for v in ['S','H','P'] for e in [6,9,12]])
        a.grid(axis='y')
    save(f,'pec_spectrum')

def generalize():
    info=sub(read(E/'transfer_systems.csv'),n=24)
    ids=[r['case'] for r in sorted(info,key=lambda x:int(x['eps']))]
    tab=sub(read(E/'transfer_scores.csv'),reference=24)
    methods=['Raw','Local','Decode','Global','Soft','CIE']
    def vec(method,k):
        return np.array([float(sub(tab,case=n,method=method)[0][k]) for n in ids])
    f=plt.figure(figsize=(10.05,6.9))
    g=f.add_gridspec(3,4,height_ratios=[1.,1.,1.12],hspace=.67,wspace=.56)
    a=f.add_subplot(g[0,:])
    for i,m in enumerate(methods):
        for j,(n,hit) in enumerate(zip(ids,vec(m,'pass'))):
            got=hit==1
            a.add_patch(mpl.patches.Rectangle((j-.5,i-.5),1,1,facecolor=(TEAL if got else '#e6edf1'),
                        edgecolor='white',lw=1.5))
            if got:a.plot(j,i,'o',c='white',ms=3.2)
        a.text(17.75,i,str(int(sum(vec(m,'pass'))))+' / 18',va='center',fontsize=8.8,color=INK,weight='bold')
    a.set_yticks(range(6),methods)
    a.set_xticks(range(18),[n[-2:] for n in ids])
    for i,e in enumerate([6,9,12]):
        a.text(i*6+2.5,-.88,r'$\epsilon_r^\prime = '+str(e)+'$',ha='center',weight='bold',fontsize=9)
    for j in (5.5,11.5):a.axvline(j,c=INK,lw=1)
    a.set(ylim=(5.5,-.5),xlim=(-.5,19.1))
    a.tick_params(length=0);a.spines[['left','bottom']].set_visible(False)
    a.set_title('(a)  Four-criterion pass on the locked 24³ data     /     IDs sorted by peak permittivity',pad=23)
    keys=['rel','iou','H1','H2']
    for j,key in enumerate(keys):
        a=f.add_subplot(g[1,j])
        x=vec('Decode',key);y=vec('Global',key)
        lim=(0,1.03) if j==1 else (min(x.min(),y.min())*.72,max(x.max(),y.max())*1.25)
        a.plot(lim,lim,ls='--',color=GREY,lw=1)
        if j!=1:a.set(xscale='log',yscale='log')
        for i,col in enumerate([BLUE,RUST,VIOLET]):
            sl=slice(i*6,i*6+6)
            a.scatter(x[sl],y[sl],s=24,c=col,marker=['o','s','^'][i],edgecolors='white',lw=.4)
        a.set(xlim=lim,ylim=lim,xlabel='Decode')
        if j==0:a.set_ylabel('Global')
        title(a,'('+chr(98+j)+')  '+['Material error','Volume IoU','H1 error','H2 error'][j])
        a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter());a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    for j,key in enumerate(keys):
        a=f.add_subplot(g[2,j])
        for i,(m,col) in enumerate(zip(methods,[GREY,BLUE,RUST,TEAL,VIOLET,GOLD])):
            y=vec(m,key)
            a.scatter(y,i+np.linspace(-.2,.2,len(y)),c=col,alpha=.44,edgecolors='none',s=12)
            a.scatter(np.median(y),i,c=col,marker='D',s=32,lw=.6,edgecolor='white')
        a.axvline(.5 if j<2 else .3,color=INK,ls=':',lw=.8)
        if j!=1:a.set_xscale('log')
        a.grid(axis='x')
        a.set_ylim(5.55,-.55)
        a.set_yticks(range(6),methods if j==0 else ['']*6)
        title(a,'('+chr(102+j)+')  '+['Material error','Volume IoU','H1 error','H2 error'][j])
        a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    save(f,'pec_transfer')

def depth():
    a=read(E/'depth_ranks.csv');b=read(E/'large_scores.csv')
    p=read(E/'poles.csv');z=read(E/'pole_response.csv')
    f=plt.figure(figsize=(10.15,6.38))
    g=f.add_gridspec(2,3,height_ratios=[1,1.15],hspace=.57,wspace=.36)
    ax=f.add_subplot(g[0,0])
    x=np.arange(4)
    ax.bar(x,data(a,'rank'),color=[GREY,BLUE,TEAL,INK],width=.66)
    ax.axhline(216,lw=.8,ls=':',c=INK)
    for i,r in enumerate(a):
        ax.text(i,int(r['rank'])-10,r['rank'],ha='center',va='top',c='white',fontsize=8,weight='bold')
    ax.set_xticks(x,[r['k'] for r in a]);ax.set(ylim=(0,230),yticks=[0,72,144,216],xlabel='Retained modes',ylabel='Rank out of 216')
    title(ax,'(a)  Moment map, 6³')
    ax=f.add_subplot(g[0,1])
    names=['shell_e09','hollow_e09','gap_e09']
    colors=[BLUE,TEAL,RUST]
    a6=read(E/'depth_scores.csv')
    for i,name in enumerate(names):
        rs=[sub(a6,case=name,method='Port',reference='n32_k70_pred70')[0]]+[sub(b,case=name,method='Port',reference=32,k=k)[0] for k in [70,114]]
        x=data(rs,'rel');y=data(rs,'H2')
        ax.plot(x,y,c=colors[i],alpha=.5,lw=1.1)
        for j,(v,w) in enumerate(zip(x,y)):
            ax.scatter(v,w,marker=['s','^','o'][j],c=colors[i] if j else 'white',s=42,
                       lw=.9,edgecolor=colors[i],zorder=2)
    ax.axhline(.3,ls=':',lw=.8,c=INK)
    ax.set(xlabel='Projected material error',ylabel='H2 error',yscale='log',ylim=(.025,1.6),xlim=(.09,.5))
    title(ax,'(b)  Port continuation')
    ax=f.add_subplot(g[0,2])
    tr=sub(p,source='truth',k=114)
    for j,(src,m,l) in enumerate([('truth','o','32³ truth'),('projection','s','Exact 12³ projection'),('estimate','^','12³ estimate')]):
        for i,name in enumerate(names):
            v=sub(p,case=name,k=114,source=src)[0]
            x=(float(v['re'])-4.23)*1000; y=float(v['im'])*1000
            ax.scatter(x,y,s=38,c=colors[i] if j!=1 else 'white',edgecolor=colors[i],marker=m,lw=1.1)
    ax.axvline(0,ls=':',lw=.8,c=INK);ax.set(xlabel='Re pole − 4.23 GHz (MHz)',ylabel='Im pole (MHz)',ylim=(-6.7,-4.6),xlim=(-23,25))
    title(ax,'(c)  Nearest pole, 114 modes')
    for i,name in enumerate(names):
        ax=f.add_subplot(g[1,i])
        s=sub(z,case=name,k=114)
        x=data(s,'fGHz')
        for lab,key,c,ls,m in [('12³ projection','projection',GREY,'--','s'),('12³ estimate','relative',colors[i],'-','o')]:
            y=data(s,key)
            ax.plot(x,y,ls=ls,c=c,marker=m,lw=1.3,ms=4.2,markerfacecolor='white' if key=='projection' else c,label=lab)
        ax.axvspan(4.10,4.36,facecolor='#f4ede1',zorder=-1)
        ax.axhline(.3,c=INK,ls=':',lw=.8)
        ax.set(xlabel='Frequency (GHz)',yscale='log',ylim=(.00043,3),xlim=(1.69,4.38),xticks=[1.8,2.6,3.4,4.23])
        ax.grid(axis='y')
        if i==0:ax.set_ylabel('Scattered-wave error')
        title(ax,'('+chr(i+100)+')  '+TITLES[i])
    f.legend(handles=[Line2D([],[],color=c,marker='o',ls='',label=l) for c,l in zip(colors,DISPLAY)]
            +[Line2D([],[],marker='s',color=GREY,markerfacecolor='white',ls='--',label='12³ projection  (d–f)'),
              Line2D([],[],marker='o',color=INK,ls='-',label='12³ estimate  (d–f)')],
             ncols=5,loc='lower center',bbox_to_anchor=(.51,.96))
    save(f,'pec_depth')
if __name__=='__main__':
    traces();mechanism();matrix();pair_coverage();finer();spectrum();generalize();depth()
