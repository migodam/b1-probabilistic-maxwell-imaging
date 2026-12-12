"""Compare actual inner spectra with the direction of material descent."""
from plots114 import *
def band():
    sp=sub(read(E/'spectra.csv'),cohort='fresh')
    freq=np.unique(data(sp,'f'))
    loads=np.unique(data(sp,'h'))
    f,axes=plt.subplots(1,3,figsize=(10.4,3.42),gridspec_kw={'wspace':.38})
    for i,(k,t) in enumerate(zip(['Born','CIE6','DR'],['a    Born','b    Real shift CIE-6','c    Wave DR'])):
        a=axes[i]
        for j,(h,c,name) in enumerate(zip(loads,[GREY,RUST,BLUE,TEAL],['Open','Physical','h = 0.27','h = 2.55'])):
            pts=[data(sub(sp,h=h,f=w),k) for w in freq]
            assert all(len(p)==12 for p in pts)
            med=np.median(pts,axis=1)
            if i<2:a.set_yscale('log')
            a.plot(freq,med,marker=['o','s','^','D'][j],ls=['--','-','-.','-'][j],mfc='white',ms=4,lw=1.25,color=c,label=name)
            if j==3:a.fill_between(freq,np.min(pts,axis=1),np.max(pts,axis=1),color=c,alpha=.12,lw=0)
        a.axhline(1,c=INK,lw=.7,ls=':')
        a.set_xticks(freq,[f'{v:g}' for v in freq],rotation=39);a.grid(axis='y')
        a.set_xlabel('Frequency (GHz)')
        a.set_ylabel(r'Spectral radius $\rho$')
        a.ticklabel_format(axis='y',style='plain',useOffset=False) if i==2 else None
        title(a,t)
    handles,names=axes[0].get_legend_handles_labels()
    f.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,1.14),ncol=4)
    save(f,'band')
def confirmation():
    f,axes=plt.subplots(1,3,figsize=(10.6,3.38),gridspec_kw=dict(wspace=.32))
    rows=sub(read(E/'confirm.csv'),reference=32)
    order3=['DBIM','Fisher','CIE','Sweep','Bare','BareLM','Soft','Port','SoftPort','PortLM']
    m=np.array([[int(r['pass_fine']) for r in sub(rows,method=method)] for method in order3])
    a=axes[0]
    a.imshow(m,interpolation='none',aspect='auto',cmap=mpl.colors.ListedColormap(['#f3dbcc','#007562']),vmin=0,vmax=1)
    a.set_xticks(np.arange(10),np.arange(1,11));a.set_yticks(np.arange(10),order3)
    a.set_xticks(np.arange(-.5,10,1),minor=True);a.set_yticks(np.arange(-.5,10,1),minor=True)
    a.grid(which='minor',color='white',lw=1.3);a.tick_params(which='both',length=0)
    for i in range(10):a.text(9.7,i,str(m[i].sum()),va='center',ha='left',color=INK,fontsize=8)
    a.set_xlabel('Independent vented cube');title(a,'a    Joint gate   ·   peak 12')
    for i,(metric,name) in enumerate([('fine_rel','b    Material error'),('H2','c    Out-of-band H2')],1):
        a=axes[i]
        for method,marker in [('CIE','s'),('SoftPort','o')]:
            rr=sub(rows,method=method)
            v=data(rr,metric);a.plot(np.arange(1,11),v,marker=marker,color=colors[method],lw=1.3,label=method)
        a.axhline(.5 if i==1 else .3,ls='--',color=RUST,lw=.9)
        if i==2:a.set_yscale('log')
        a.grid(axis='y');a.set_xlabel('Specimen number');a.set_xticks(np.arange(1,11))
        title(a,name)
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,1.34),ncols=2)
    save(f,'confirmation')
if __name__=='__main__':
    band()
    if (E/'confirm.csv').exists():confirmation()

