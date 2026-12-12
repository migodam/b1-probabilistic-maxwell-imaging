"""Port modes, intersample errors, transmission and paired stress outcomes."""
from plates import *
import score_a as s
from functools import lru_cache
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter
MODEL=['local','band','v1','minimal','robust']
PAL=[BLUE,RED,GOLD,TEAL,VIOLET]
LAB=['Local GLS','Band GLS','VF v1','Minimal','Robust']
@lru_cache(None)
def readout(name,mode='clean'):
    k=select(table('a_observations'),object=name,mode=mode)[0]
    with np.load(s.RUN/'predictions'/(k['token']+'.npz')) as h:z=dict(h)
    q,bg=s.truth(name,s.F*1e9)
    out={m:s.direct(z[m+'_coeff'],z[m+'_poles'],int(z['n'])) for m in MODEL[2:]}
    return z,q,bg,out
def poles():
    modal=table('a_modal')
    fig,ax=plt.subplots(2,2,figsize=(8,5.4),gridspec_kw={'width_ratios':[1.45,1.]})
    fig.subplots_adjust(hspace=.66,wspace=.35)
    for row,name in enumerate(['o06','o12']):
        z,q,bg,out=readout(name)
        a,b=ax[row]
        clean(a);clean(b,'both')
        tag=str(int(z['n']))+'-port asymmetric network'
        title(a,f'({["a","c"][row]})  {name}   ·   {tag}')
        err=lambda m:100*s.norm(out[m]-q)/s.norm(q-bg)
        peak=s.F[np.argmax(err('v1'))]
        modes=select(modal,object=name,method='v1')
        r=min(modes,key=lambda x:abs(float(x['center'])-peak))
        pc=float(r['center']);alpha=1000*float(r['damping'])
        center=round(pc/.025)*.025
        band=(s.F>=center-.0875)&(s.F<=center+.0875)
        for m,c,capt in [('v1',GOLD,'VF v1'),('minimal',TEAL,'Minimal')]:
            y=err(m)
            a.plot(s.F[band],y[band],color=c,label=capt,lw=1.65)
            xy=s.YIDX[band[s.YIDX]]
            a.scatter(s.F[xy],y[xy],facecolor='white',edgecolor=c,s=16,zorder=4)
        a.axvline(pc,ls=':',color=GRAY,lw=1)
        a.set(xlim=(center-.0875,center+.0875),ylim=(0,1.23*np.max(err('v1')[band])),
              xlabel='Frequency (GHz)',ylabel='Admittance error (%)')
        a.xaxis.set_major_locator(MaxNLocator(5))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.3f}'))
        a.legend(loc='upper right',ncol=1,handlelength=1.5,borderpad=.15)
        a.text(.025,.94,f'$Q$ = {float(r["q"]):.1f}',transform=a.transAxes,va='top',fontsize=8)
        title(b,f'({["b","d"][row]})  '+r'$U_{'+r['port1']+r['port2']+r'}$'+r'   ·   pole–zero detail')
        p0=-alpha+0j
        zz=1000*(float(r['re_zero'])+1j*(float(r['im_zero'])-pc))
        d=abs(zz-p0)
        ctr=.5*(zz+p0)
        b.plot([p0.real,zz.real],[p0.imag,zz.imag],color=GOLD,lw=1.4)
        b.scatter([p0.real],[0],marker='x',c=RED,s=47,lw=1.5,zorder=4)
        b.scatter([zz.real],[zz.imag],marker='o',edgecolor=BLUE,facecolor='white',s=42,lw=1.4,zorder=4)
        for w,label,c in [(p0,'Pole',RED),(zz,'Zero',BLUE)]:
            b.annotate(label,(w.real,w.imag),xytext=(0,9),textcoords='offset points',ha='center',color=c,fontsize=7.6)
        b.set(xlim=(ctr.real-1.21*d,ctr.real+1.21*d),ylim=(ctr.imag-d,ctr.imag+d),
              xlabel=r'Re $s$ (MHz)',ylabel=f'Im $s$ − {pc*1000:.3f} MHz')
        b.xaxis.set_major_locator(MaxNLocator(4));b.yaxis.set_major_locator(MaxNLocator(4))
        b.ticklabel_format(axis='both',useOffset=False)
        b.text(.5,.025,f'Gap = {d*1000:.2f} kHz   ·   V2 absent',
               ha='center',va='bottom',transform=b.transAxes,color=TEAL,fontsize=7.1)
        assert not any(abs((p-1j*pc)*1000-ctr)<2*d for p in z['minimal_poles'])
    save(fig,'a_pole_zero')
def resonances():
    panels=[('o04',(2.37,2.73),0,1,'Shunt trap, $Q$ = 53.4'),
            ('n08',(3.58,3.91),0,1,'Off-grid trap, $Q$ = 81'),
            ('o11',(.5,4),0,1,'First channel pair'),('o11',(.5,4),2,3,'Second channel pair')]
    fig,axes=plt.subplots(2,2,figsize=(8.05,5.15))
    fig.subplots_adjust(hspace=.62,wspace=.29)
    for j,(a,(name,bounds,p,k,head)) in enumerate(zip(axes.flat,panels)):
        z,q,bg,out=readout(name)
        band=(s.F>=bounds[0])&(s.F<=bounds[1])
        ii=s.YIDX[band[s.YIDX]]
        if j>=2:ii=ii[::4]
        title(a,f'({"abcd"[j]})  {name}   ·   {head}')
        clean(a)
        fun=lambda x:20*np.log10(abs(s.net.y_to_s(x)[:,p,k]))
        a.plot(s.F[band],fun(q[band]),color=INK,lw=2.3,label='Circuit')
        a.plot(s.F[ii],fun(z['local_q'][ii//100]),'o',mec=BLUE,mfc='white',ms=3,mew=.75,label='Local GLS')
        a.plot(s.F[ii],fun(z['band_q'][ii//100]),'v-',color=RED,ms=2.6,lw=.9,label='Band GLS')
        a.plot(s.F[band],fun(out['minimal'][band]),ls=(0,(4,1.9)),lw=1.4,color=TEAL,label='Minimal')
        a.set(xlim=bounds,xlabel='Frequency (GHz)',ylabel=fr'$|S_{{{p+1}{k+1}}}|$ (dB)')
        a.xaxis.set_major_locator(MaxNLocator(6))
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.5,1.012))
    save(fig,'a_transmission')
def benchmark():
    r=table('a_scores');groups=table('a_groups')
    fig=plt.figure(figsize=(8.4,6.35))
    gs=fig.add_gridspec(2,2,height_ratios=[1.03,1.],width_ratios=[1.,1.12],wspace=.42,hspace=.56)
    a,b,c=fig.add_subplot(gs[0,:]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])
    for ax in (a,b,c):clean(ax)
    title(a,'(a)  Worst of 14,001 frequencies per network   ·   one nominal sweep')
    x=np.arange(len(s.NAMES))
    for j,m in enumerate(MODEL[:4]):
        v=np.array([at(r,'dense_pct',object=name,mode='clean',method=m) for name in s.NAMES])
        a.scatter(x+.13*(j-1.5),v,s=22 if j!=3 else 26,marker='o^sD'[j],edgecolor='white',linewidth=.5,
                  label=LAB[j],facecolor=PAL[j],zorder=4)
    a.set(yscale='log',xticks=x,xticklabels=s.NAMES,xlim=(-.65,len(s.NAMES)-.25),ylabel='Maximum error (%)')
    a.axvspan(11.5,21.75,color='#e9f4f1',zorder=-2)
    a.axhline(5,ls=(0,(4,2)),color=RED,lw=1)
    a.axhline(2,ls=':',color=TEAL,lw=.95)
    a.text(.986,.95,'10 new networks',ha='right',va='top',transform=a.transAxes,color=TEAL,fontsize=7.8,
           bbox=dict(facecolor='white',edgecolor='none',pad=1.1,alpha=.85))
    a.xaxis.set_tick_params(labelsize=7.25)
    a.legend(loc='lower left',bbox_to_anchor=(0,.986),ncol=4,fontsize=7.3,borderaxespad=0.,columnspacing=1.,handletextpad=.3)
    a.title.set_y(1.12)
    a.set_title(a.get_title(loc='left'),loc='left',pad=22)
    title(b,'(b)  Thermal scatter over four sweeps')
    sc=table('a_scatter')
    vals=lambda m:np.array([at(sc,'scatter',method=m,object=k) for k in s.NAMES])
    base=vals('local');v=vals('minimal')
    low=.7*min(v.min(),base.min());high=1.4*max(base.max(),v.max())
    b.plot([low,high],[low,high],ls='--',color=SLATE,lw=.9)
    for sl,cc,ma,lab in [(slice(None,12),BLUE,'o','Development'),(slice(12,None),TEAL,'D','New')]:
        b.scatter(base[sl],v[sl],s=28,c=cc,marker=ma,label=lab,edgecolor='white',linewidth=.55,zorder=3)
    b.set(xscale='log',yscale='log',xlim=(low,high),ylim=(low,high),xlabel='Local GLS RMS (%)',ylabel='Minimal RMS (%)')
    b.legend(loc='upper left')
    j=vals('minimal').argmax()
    b.annotate(s.NAMES[j],(base[j],v[j]),xytext=(-22,-1),textcoords='offset points',color=RED,fontsize=7.4)
    title(c,'(c)  Faults in the third measurement arm')
    modes=['clean','jump1','jump2','shift','spike']
    for i,j in enumerate((2,3,4)):
        val=np.array([at(groups,'pass5',panel='all',mode=mode,method=MODEL[j]) for mode in modes])
        c.bar(np.arange(5)+.24*(i-1),val,width=.229,color=PAL[j],label=LAB[j])
        for h,y in enumerate(val):
            if y<22:c.text(h+.24*(i-1),y+.55,str(int(y)),ha='center',fontsize=6.9,color=INK)
    c.axhline(22,lw=.65,color=TEAL,ls='--')
    c.text(0,22.45,'All 22',fontsize=6.9,ha='center')
    c.set(xticks=range(5),xticklabels=['Nominal','Jump','2 jumps','Shift','Spike'],ylim=(0,26.5),yticks=[0,5,10,15,20,22],ylabel='Networks passing 5% (of 22)')
    c.legend(loc='upper center',ncol=3,handlelength=1.2,fontsize=7.1,columnspacing=1.,borderaxespad=.1)
    save(fig,'a_benchmark')
if __name__=='__main__':
    assert (s.RUN/'sealed.json').exists()
    poles();resonances();benchmark()
