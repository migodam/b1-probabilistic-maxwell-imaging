"""Grid, subcell, and component-space diagnostics. No estimate inputs."""
from plates import *
def interfaces():
    base=select(table('b_check_ratios'),grid='galerkin')
    data=table('b_check_subcell')
    fig=plt.figure(figsize=(8.3,6.24))
    gs=fig.add_gridspec(2,2,width_ratios=[1.1,1],wspace=.36,hspace=.5)
    a,b,c,d=[fig.add_subplot(s) for s in gs]
    groups=['Fit','H1','H2','H12']
    title(a,'(a)  Holding parent spectra fixed')
    for i,(g,col,marker) in enumerate(zip(GROUP,[INK,BLUE,RED,GOLD],['o','s','^','D'])):
        yy=np.array([[at(base,'ratio',case=k,group=g),
            at(data,'ratio',case=k,group=g,variant='repeat'),
            at(data,'ratio',case=k,group=g,variant='prolong')] for k in CASES])
        a.plot(np.arange(3)+(.042*(i-1.5)),np.median(yy,axis=0),marker=marker,color=col,label=groups[i],ms=5)
    a.axhline(1,ls='--',lw=.9,color=SLATE)
    a.axhline(2,ls=':',lw=.85,color=TEAL)
    a.set(xticks=[0,1,2],xticklabels=['Native 16³','Repeat 32³','Plane 32³'],ylabel='Median dispersion / grid',ylim=(0,5.1))
    a.legend(loc='upper left',ncol=2,handlelength=1.6,columnspacing=.9)
    clean(a)
    title(b,'(b)  Planar reconstruction, $D/G$')
    a0=np.array([[at(data,'ratio',case=k,group=g,variant='prolong') for g in GROUP] for k in CASES])
    annotate(a0,b,fmt='.2f',textsize=7.2,bound=3.)
    b.set(xticks=range(4),xticklabels=groups,yticks=range(8),yticklabels=CASES)
    b.axhline(3.5,color=INK,lw=1)
    title(c,'(c)  Known spatial fractions, fixed spectra')
    rec=select(table('region_grid'),mode='fixed')
    for j,(f,col,lbl,marker) in enumerate([('eps_inf',BLUE,r'$\epsilon_\infty$','o'),
                              ('delta',TEAL,r'$\Delta\epsilon$','D'),('sigma',RED,r'$\sigma_s$','^')]):
        q=select(rec,field=f)
        x,y=[[abs(float(r[l])) for r in q] for l in ['galerkin','prolong']]
        c.scatter(x,y,s=23,marker=marker,label=lbl,edgecolor='white',lw=.5,color=col,zorder=4)
    bounds=(2.8e-4,200.)
    c.plot(bounds,bounds,'--',lw=.9,color=SLATE)
    c.axhline(1,color=GRAY,lw=.9,ls=':')
    c.set(xscale='log',yscale='log',xlim=bounds,ylim=bounds,
          xlabel=r'Native grid bias  (absolute SD units)',ylabel='Planar bias  (absolute SD units)')
    c.legend(ncol=3,loc='lower right',handletextpad=.25,columnspacing=.65,fontsize=7.4)
    clean(c)
    title(d,'(d)  Information on relaxation strength')
    keys=[('d1','H'),('d4','F'),('u1','T'),('u3','T'),('u4','M')]
    source=select(table('region_crb'),shift=0,field='delta')
    for j,(mode,clr,label,marker) in enumerate(zip(['fixed','free_tau','free_cole'],[INK,TEAL,RED],
                                             ['Fixed','Free τ','Free τ, α'],['o','s','^'])):
        v=[]
        for name,tissue in keys:
            q=select(source,mode=mode,case=name,tissue=tissue)
            v.append(float(q[0]['std'])/float(q[0]['truth']) if q else np.nan)
        d.plot(np.arange(len(keys))+(j-1)*.15,v,marker,ms=5,color=clr,label=label)
    d.axhline(1,color=GRAY,lw=.85,ls='--')
    d.set(yscale='log',xticks=range(len(keys)),xticklabels=[k+' / '+q for k,q in keys],
          ylabel=r'SD bound / true $\Delta\epsilon$',ylim=(.01,53),xlabel='Object / component')
    d.legend(loc='upper left',ncol=3,handletextpad=.2,columnspacing=.45,borderaxespad=.15,fontsize=7.0)
    clean(d)
    save(fig,'subcell')
def scene():
    from subcell import prolong
    import matplotlib.colors as mc
    fig,ax=plt.subplots(3,5,figsize=(8.1,5.2))
    fig.subplots_adjust(wspace=.10,hspace=.21,right=.901)
    for i,name in enumerate(['d2','u1','u4']):
        with np.load(RUN/'b'/'vault'/f'{name}.npz') as v:
            truth=v['eps32'][2]
            coarse=v['eps16'][2]
            new=prolong(v['eps16'])[2]
            roi=v['roi_fraction32']
        k=np.argmax(roi.sum((0,1)))
        yy=[truth.real,coarse.real,new.real,abs(truth-coarse.repeat(2,0).repeat(2,1).repeat(2,2)),abs(truth-new)]
        for j,(a,Q) in enumerate(zip(ax[i],yy)):
            sl=Q[:,:,k if j!=1 else k//2].T
            a.set(xticks=[],yticks=[])
            pic=a.imshow(sl,origin='lower',cmap='viridis' if j<3 else 'magma',
                 norm=mc.Normalize(1.,56.) if j<3 else mc.Normalize(0,20.),interpolation='nearest')
            for spine in a.spines.values():spine.set_visible(False)
            if i==0:a.set_title(['Truth 32³','Mean 16³','Plane 32³','Repeat error','Plane error'][j],pad=6,fontsize=8.6)
            if j==0:a.set_ylabel(f'{name}   ·   z index {k}',fontsize=8.2)
            if i==0 and j==2:re=pic
            if i==0 and j==4:er=pic
    for p,y,lab in [(re,.56,r'Re $\epsilon$'),(er,.12,r'$|\delta\epsilon|$')]:
        bx=fig.add_axes([.919,y,.014,.32]);cb=fig.colorbar(p,cax=bx,extend='max' if p is er else 'neither')
        bx.set_title(lab,fontsize=7.5,pad=5)
    save(fig,'interfaces')
if __name__=='__main__':interfaces();scene()
