"""Why ordinary noise can require registration, and what the new trigger changes."""
from a_plates import *
def detail():
    z,q,bg,out=readout('n04','thermal1')
    fig,ax=plt.subplots(2,2,figsize=(8.14,5.62))
    fig.subplots_adjust(hspace=.59,wspace=.35)
    a,b,c,d=ax.ravel()
    for e in ax.ravel():clean(e)
    title(a,'(a)  n04   ·   thermal repeat 1')
    for m,col,label in [('v1',GOLD,'VF v1'),('minimal',TEAL,'Minimal'),('robust',VIOLET,'Robust')]:
        a.semilogy(s.F,100*s.norm(out[m]-q)/s.norm(q-bg),color=col,label=label,lw=1.24)
    a.axhline(5,c=RED,ls='--',lw=.9)
    a.set(xlabel='Frequency (GHz)',ylabel='Admittance error (%)',xlim=(.5,4),ylim=(1.e-2,3.e4))
    a.legend(ncol=3,loc='upper left',handlelength=1.4,columnspacing=.7,borderaxespad=.2,fontsize=7.1)
    title(b,'(b)  A spurious mode between dense bins')
    p=z['v1_poles'];p=p[p.real.argmax()]
    f=p.imag+np.linspace(-.00039,.00039,78001)
    q,bg=s.truth('n04',f*1e9)
    pred=s.direct(z['v1_coeff'],z['v1_poles'],2,f)
    err=100*s.norm(pred-q)/s.norm(q-bg)
    b.plot(1e6*(f-p.imag),err/1000,color=GOLD)
    s0=(abs(s.F-p.imag)<.00039)
    _,q0,b0,y0=readout('n04','thermal1')
    y=100*s.norm(y0['v1']-q0)/s.norm(q0-b0)
    b.plot(1e6*(s.F[s0]-p.imag),y[s0]/1000,'o',mfc='white',mec=BLUE,ms=5,label='0.25 MHz grid')
    b.set(xlabel='Offset from fitted pole (kHz)',ylabel='Error  (10³ %)',xlim=(-390,390),ylim=(0,32))
    b.text(.04,.92,'3.591688 GHz\n$Q$ ≈ 181,000',ha='left',va='top',fontsize=7.7,color=SLATE,transform=b.transAxes)
    b.legend(loc='upper right',borderaxespad=.2,fontsize=7.1)
    s.store('a_subgrid_counterexample.csv',[dict(object='n04',mode='thermal1',model='v1',
                center_GHz=p.imag,damping_kHz=-p.real*1e6,q=abs(p)/(-2*p.real),error_center_pct=err[len(f)//2],
                error_max_pct=err.max(),dense_max_pct=y.max())])
    title(c,'(c)  n10   ·   original and expanded fits')
    z,q,bg,out=readout('n10')
    token=select(table('a_observations'),object='n10',mode='clean')[0]['token']
    with np.load(s.RUN/'plus'/'predictions'/f'{token}.npz') as g:r=dict(g)
    for m,col,lab in [('robust',TEAL,'Robust'),('plus',VIOLET,'Expanded')]:
        zhat=s.direct(r[m+'_coeff'],r[m+'_poles'],4)
        e=100*s.norm(zhat-q)/s.norm(q-bg)
        c.plot(s.F,e,c=col,label=lab+f'   ·   order {int(r[m+"_order"])}')
    c.axhline(2,color=RED,ls='--',lw=.85)
    c.set(xlabel='Frequency (GHz)',ylabel='Admittance error (%)',xlim=(.47,4.03),ylim=(0,max(2.45,e.max()*1.2)))
    c.legend(loc='upper center',bbox_to_anchor=(.56,.815),fontsize=7.1)
    title(d,'(d)  Eight further networks, frozen rule')
    names=[f'f{i:02}' for i in range(1,9)]
    data=table('a_supplement')
    for i,(m,col,mark,label) in enumerate([('robust',TEAL,'o','Original'),('plus',VIOLET,'D','Expanded')]):
        d.scatter(np.arange(8)+.1*(2*i-1),[at(data,'dense_pct',object=k,method=m) for k in names],s=27,
                  c=col,marker=mark,label=label,edgecolors='white',lw=.4,zorder=4)
    d.axhline(2,color=TEAL,ls=':',lw=1.);d.axhline(5,color=RED,ls='--',lw=.85)
    d.set(yscale='log',xticks=range(8),xticklabels=names,ylabel='Worst dense error (%)',xlabel='Independent confirmation panel')
    d.set_ylim(min(.081,d.get_ylim()[0]),max(d.get_ylim()[1]*1.8,10.))
    d.legend(loc='upper center',ncol=2,borderaxespad=.12,fontsize=7.2,handletextpad=.25)
    save(fig,'a_challenge')
if __name__=='__main__':detail()
