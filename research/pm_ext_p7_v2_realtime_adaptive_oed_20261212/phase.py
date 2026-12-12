"""Information phase map and interactive per-object pacing calculator."""
from plotstyle import *
from study import base,OBJECTS,TARGETS,SPARSE
import json
def load_cases():
    scores={(r['target'],r['snr'],r['k'],r['arm']):r for r in read(EV/'scores.csv')}
    values=read(EV/'phase_cases.csv');data={}
    with np.load(EV/'phase_eigenvalues.npz') as f:ev=f['weights']
    assert ev.shape==(len(values),64)
    metrics=lambda r:[r[q] for q in ('rel_l2','h1_noisy_contrast_relative','h2_noisy_contrast_relative')]
    for v,w in zip(values,ev):
        t,s,k,b=v['target'],int(v['snr']),int(v['k']),v['arm']
        id0=f"{t}|{s}|{k}|{v['hardware']}"
        refs=data.setdefault(id0,{})
        if 'empty' not in refs:
            ref=dict(zero=0,actual=0,edge=0,hidden=0,total=64*base(s,k)[0]*1000,avg=0,max=0,
                    eig=[],calls=0,metrics=metrics(scores[t,s,k,'empty']))
            refs['empty']=ref
            if k==8:
                refs['pipe']=dict(ref,metrics=metrics(scores[t,s,k,'pipe']))
        refs[b]=dict(zero=v['zero']-v['static'],actual=v['phi']-v['static'],edge=v['threshold_ms'],
            hidden=v['hidden_ms'],total=v['total'],avg=v['mean_ms'],max=v['max_ms'],eig=w.tolist(),
            calls=int(v['n_calls']),metrics=metrics(scores[t,s,k,b]))
    assert len(data)==12*2*4*2 and all(len(x)==4 for x in data.values())
    return data
def delta(r,w):
    z=np.atleast_1d(w)
    a=np.maximum(0,z-r['hidden'])/r['total']
    assert a.max()<1
    return r['zero']+np.log1p(-np.outer(a,r['eig'])).sum(1)
def figure(data):
    fig,ax=plt.subplots(2,2,figsize=(10.7,7.2))
    fig.subplots_adjust(wspace=.32,hspace=.42,bottom=.1,left=.09,right=.96,top=.94)
    order=[(n,s) for n in OBJECTS for s in (70,80)]
    grab=lambda n,s,b:data[f"{n}|{s}|24|nominal"][b]
    c=[grab(n,s,'serial_native') for n,s in order]
    w=np.linspace(0,900,241)
    h=np.linspace(0,1,2)
    loss=np.array([x['zero']-delta(x,w) for x in c])
    low,m,high=np.percentile(loss,[0,50,100],axis=0)
    a=ax[0,0];title(a,'a','Serial latency and information break-even')
    y=np.linspace(-.12*m[-1],m[-1]*1.15,180)
    gain=y[:,None]-m
    mx=np.abs(gain).max()
    mesh=a.pcolormesh(w,y,gain,cmap=CM.reversed(),shading='auto',norm=Normalize(-mx,mx),rasterized=True)
    a.fill_between(w,low,high,color=INK,alpha=.28,lw=0)
    a.plot(w,m,c=INK,lw=1.15)
    a.axvline(492,c=INK,lw=.85,ls='--')
    a.text(492,.055,' 492 ms',transform=a.get_xaxis_transform(),fontsize=8,ha='left',va='bottom')
    a.text(.08,.81,'Net gain',color=INK,transform=a.transAxes,weight='bold')
    a.text(.72,.28,'Net loss',color=INK,transform=a.transAxes,weight='bold')
    a.set_xlim(0,900);a.set_ylim(y.min(),y.max());a.set_xlabel('Latency per batch (ms)')
    a.set_ylabel(r'Required path gain  $\Delta\Phi(0)$')
    a=ax[0,1];title(a,'b','Measured path gain at zero charged time')
    x=np.arange(12)
    for j,b in enumerate(('serial_native','pipe')):
        y=np.array([grab(n,s,b)['zero'] for n,s in order]).reshape(12,2)
        cc=COLORS[b]
        l=x+(j-.5)*.28
        a.vlines(l,y.min(1),y.max(1),lw=1.8,colors=cc,alpha=.62)
        for k,style in enumerate(['o','s']):a.scatter(l,y[:,k],marker=style,s=23,facecolor=cc if k==0 else 'white',edgecolor=cc,zorder=4,lw=1.)
    a.axhline(0,c=INK,ls='--',lw=.9);a.axvline(5.5,c=LIGHT,lw=.8)
    a.set_xticks(x,[f'{tag}{i}' for tag in ('C','S') for i in range(1,7)])
    a.set_xlim(-.6,11.6);a.set_xlabel('Classic phantoms (C) and sparse targets (S)')
    a.set_ylabel(r'$\Phi(0)-\Phi_{\rm empty}$')
    axes_grid(a)
    top=a.get_ylim()[1];bottom=a.get_ylim()[0];a.set_ylim(bottom,top+.25*(top-bottom))
    a.legend(handles=[Line2D([],[],color=TEAL,label='Serial'),Line2D([],[],color=BLUE,label='Pipeline'),
        Line2D([],[],marker='o',mfc=SLATE,mec=SLATE,ls='',label='70 dB',ms=4),
        Line2D([],[],marker='s',mfc='white',mec=SLATE,ls='',label='80 dB',ms=4)],
        ncol=4,columnspacing=.9,handletextpad=.25,handlelength=1.2,loc='upper center',fontsize=7.9)
    a=ax[1,0];title(a,'c','Net information along the acquired paths')
    x=np.r_[0,np.geomspace(.1,1200,201)]
    for b,cn in [('serial_native','Serial'),('pipe','Pipeline')]:
        v=np.array([delta(grab(n,s,b),x) for n,s in order])
        l,mid,h=np.percentile(v,[25,50,75],axis=0)
        a.fill_between(x,l,h,alpha=.15,color=COLORS[b],lw=0)
        a.plot(x,mid,color=COLORS[b],lw=2,label=cn)
    a.axhline(0,ls='--',c=SLATE,lw=.8)
    a.axvline(15,ls=':',lw=1,c=SLATE)
    a.set_xscale('log');a.set_xlim(.1,1200)
    a.set_xticks([.1,1,15,100,492,1200],['0.1','1','15','100','492','1200'])
    axes_grid(a);a.set_xlabel('Latency per batch (ms)');a.set_ylabel('Net log-det difference')
    a.legend(loc='lower left')
    a=ax[1,1];title(a,'d','Information and final material recovery')
    for b,l in [('serial_native','Serial'),('pipe','Pipeline')]:
        for marker,T in [('o',TARGETS),('s',SPARSE)]:
            z=[(grab(n,s,b)['actual'],grab(n,s,b)['metrics'][0]/grab(n,s,'empty')['metrics'][0]) for n in T for s in (70,80)]
            v=np.array(z)
            a.scatter(v[:,0],v[:,1],c=COLORS[b],s=34,marker=marker,alpha=.84,linewidth=.6,edgecolors='white',
                      label=l+' · '+('classic' if marker=='o' else 'sparse'))
    a.axvline(0,c=SLATE,lw=.9,ls='--');a.axhline(1,c=SLATE,lw=.9,ls='--')
    a.set_xlabel('Net log-det difference at measured latency');a.set_ylabel(r'Material $L_2$ / empty D')
    axes_grid(a)
    a.legend(loc='upper center',ncol=2,fontsize=7.8,handletextpad=.15,columnspacing=1.2)
    lo,hi=a.get_ylim();a.set_ylim(lo,hi+.32*(hi-lo))
    emit(fig,'latency_phase')
def main():
    data=load_cases()
    figure(data)
    (U/'phase.html').write_text((U/'phase_template.txt').read_text().replace(
      '__DATA__',json.dumps(data,separators=(',',':'),allow_nan=False)).replace('__NAMES__',json.dumps(NAME,ensure_ascii=False)))
if __name__=='__main__':main()
