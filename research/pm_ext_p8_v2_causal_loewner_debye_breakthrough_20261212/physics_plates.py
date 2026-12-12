"""Pre-solver controls: actual wave contrasts, grid effects and local conditioning."""
from plates import *
from information import columns,stats
def phase():
    data=select(table('b_check_ratios'),grid='galerkin')
    fig,axes=plt.subplots(2,2,figsize=(8.05,6.2))
    fig.subplots_adjust(left=.077,right=.982,bottom=.088,top=.938,hspace=.45,wspace=.29)
    a,b,c,d=axes.ravel()
    title(a,'(a)  Material dispersion vs. grid change')
    bounds=(.06,9.)
    x=np.geomspace(*bounds,151)
    a.fill_between(x,x,10,color='#e2f4ef')
    a.plot(x,x,color=INK,lw=.86);a.plot(x,2*x,'--',color=TEAL,lw=.8)
    for g,col,mark,name in zip(GROUP,[INK,BLUE,RED,GOLD],['o','s','^','D'],['Fit','H1','H2','H12']):
        r=select(data,group=g)
        a.scatter([float(t['grid_sigma']) for t in r],[float(t['constant_sigma']) for t in r],
             color=col,marker=mark,label=name,zorder=4,s=27,edgecolors='white',lw=.3)
    a.text(.092,2.75,'Dispersion > grid',fontsize=7.6,color=TEAL)
    a.text(1.46,.092,'Grid > dispersion',fontsize=7.6,color=RED)
    a.set(xscale='log',yscale='log',xlim=bounds,ylim=bounds,xlabel=r'Grid change  (RMS / $\sigma_c$)',
          ylabel=r'Constant substitution  (RMS / $\sigma_c$)')
    a.legend(loc='upper left',ncol=4,columnspacing=.7,handletextpad=.08,borderaxespad=.05,fontsize=7.2)
    clean(a,'both')
    mat=np.array([[at(data,'ratio',case=z,group=t) for t in GROUP] for z in CASES])
    title(b,'(b)  Dispersion / grid, 16³ to 32³')
    annotate(mat,b,textsize=7.5,fmt='.3f')
    b.set(xticks=range(4),xticklabels=['Fit','H1','H2','H12'],yticks=range(8),yticklabels=CASES)
    b.axhline(3.5,color=INK,lw=1.0)
    rows=select(table('b_check_factor_counts'),group='coded')
    title(c,'(c)  Four shared objects, median ratio')
    xx=np.arange(4)
    for gl,clr,k,title1 in [('grid',BLUE,-1,'Collocation'),('galerkin',TEAL,1,'Galerkin')]:
        y=[at(rows,'median_ratio',grid=gl,n=n,band=band) for n in (24,32) for band in ('narrow','wide')]
        pos=xx+k*.178
        c.bar(pos,y,.34,color=clr,label=title1)
        for m,v in enumerate(y):c.text(pos[m],v+.032,f'{v:.2f}',ha='center',fontsize=7.25)
    c.axhline(1,color=INK,ls='--',lw=.8)
    c.set(xticks=xx,xticklabels=['Narrow\n12³ / 24³','Wide\n12³ / 24³','Narrow\n16³ / 32³','Wide\n16³ / 32³'],
          ylim=(0,1.38),ylabel='Training ratio')
    c.legend(ncol=2,loc='upper left',borderaxespad=.08,handlelength=1.25)
    clean(c)
    title(d,'(d)  Frequency dependence on training ports')
    ticks=[1.5,2.5,3.5,4.5,5.5,6.5]
    val=np.array([[at(data,'ratio',case=z,group='coded_'+str(f)) for f in ticks] for z in CASES])
    annotate(val,d,textsize=7.)
    d.set(xticks=range(len(ticks)),xticklabels=ticks,yticks=range(8),yticklabels=CASES,xlabel='Frequency  (GHz)')
    d.axhline(3.5,color=INK,lw=1.0)
    save(fig,'dispersion_grid')
def info():
    fig,axes=plt.subplots(2,2,figsize=(8.05,5.68))
    fig.subplots_adjust(left=.085,right=.98,bottom=.092,top=.935,hspace=.53,wspace=.31)
    a,b,c,d=axes.ravel()
    freq=np.geomspace(.09,5.,120)
    title(a,'(a)  Spectral separation at one voxel')
    for law,col,label in [('fixed',TEAL,'Fixed 13 ps'),('two',BLUE,'8 and 20 ps'),('free',GOLD,'Free log τ'),('cole',RED,'Free log τ and α')]:
        cond=[stats(columns(np.linspace(4-x/2,4+x/2,6),law,alpha=.05 if law=='cole' else 0),np.full(6,1/6))[1] for x in freq]
        a.loglog(freq,cond,color=col,label=label)
        a.scatter([5],[cond[-1]],s=12,color=col)
    a.set(xlabel='Six-frequency span about 4 GHz  (GHz)',ylabel='Fisher condition number')
    a.legend(fontsize=7.1,loc='upper right')
    a.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
    a.set_xticks([.1,.2,.5,1.,2.,5.],labels=['0.1','0.2','0.5','1','2','5'])
    clean(a,'y')
    title(b,'(b)  Switched-wave singular values')
    for n,band,clr,style in [(12,'narrow',GRAY,'--'),(12,'wide',BLUE,'--'),(16,'narrow',GOLD,'-'),(16,'wide',TEAL,'-')]:
        with np.load(EV/f'info_{n}_{band}.npz') as z:
            y=z['sigma']
            b.semilogy(np.arange(1,len(y)+1),y,style,color=clr,label=f'{n}³  {band}')
    b.axhline(1,color=INK,lw=.7,ls=':')
    b.set(ylim=(1e-9,120),xlabel='Singular-value index',ylabel='Whitened amplitude')
    b.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
    b.legend(loc='lower left',fontsize=7.4,ncol=2,columnspacing=.7)
    clean(b)
    title(c,'(c)  Conditional Δε uncertainty')
    for i,(n,band,clr) in enumerate([(12,'narrow',GRAY),(12,'wide',BLUE),(16,'narrow',GOLD),(16,'wide',TEAL)]):
        with np.load(EV/f'info_{n}_{band}.npz') as z:
            y=np.sort(z['delta_std'])
            c.plot(np.linspace(0,100,len(y)),y,color=clr,label=f'{n}³ {band}')
    c.legend(loc='upper left',ncol=2,fontsize=7.2,handlelength=1.5,borderaxespad=.28,columnspacing=1.1)
    c.axhline(1.592,color=RED,lw=.9,ls='--')
    c.text(25,6.9,'Fat-scale Δε = 1.592 (dashed)',color=RED,fontsize=7.25)
    c.set(xlabel='Voxel percentile  (%)',ylabel='Standard-deviation bound',ylim=(0,20))
    clean(c)
    title(d,'(d)  Propagation-only loss model')
    r=table('info_loss')
    for L,col in [(20,BLUE),(40,TEAL),(80,RED)]:
        points=[p for p in r if float(p['path_mm'])==L and float(p['sigma_b'])<=4]
        d.semilogy([float(p['sigma_b']) for p in points],[float(p['med_delta_std']) for p in points],
                   'o-',ms=3.5,color=col,label=f'{L} mm')
    d.set(xlabel='Effective bath conductivity  (S/m)',ylabel='Median bound for Δε')
    d.legend(loc='upper left',fontsize=7.2)
    d.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
    clean(d)
    save(fig,'information')
if __name__=='__main__':phase();info()
