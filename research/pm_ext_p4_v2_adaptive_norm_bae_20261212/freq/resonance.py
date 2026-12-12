"""Offline diagnosis of true spectral structure and local peaks, without selecting models."""
from settings import WORK,RESULTS,table,json,np
import sys
from settings import HERE
sys.path.insert(0,str(HERE))
from score import norm,F
from plots import plt,INK,RED,SEA,BLUE,GRAY,AMBER,PALE,save,DUTS

def run():
    seal=json.loads((WORK/'closed.json').read_text())
    assert seal['closed']==1080
    views=json.loads((WORK/'vault'/'labels.json').read_text())
    rows=[]
    examples=[]
    for r in views:
        obj=r['object']
        with np.load(WORK/'vault'/f'{obj}.npz',allow_pickle=False) as z:
            q,b=z['q'],z['bg']
        with np.load(WORK/'pred'/(r['id']+'.npz'),allow_pickle=False) as z:
            den=norm(q-b)
            target=100*den/norm(b)
            curvature=100*norm(np.diff(q,n=2,axis=0))/norm(q[1:-1])
            k=int(np.argmax(curvature)+1)
            alarm=z['jump']|z['drop']
            missing=z['absent']
            u0=z['e0']/z['thresholds'][0]
            score=z['score']
            raw=100*norm(z['GLS_q']-q)/den
            alg=100*norm(z['adaptive_q']-q)/den
            loc=100*norm(z['alignGLS_q']-q)/den
            a=int(np.argmax(alg))
            v=int(np.argmax(raw))
            valid=z['valid']
            near=np.where(valid,norm(z['roots']-q[:,None]),np.inf).argmin(axis=1)
            truth_bins=np.asarray(r['jumps'],int)+r['shift']
            rows.append(dict(id=r['id'],object=obj,condition=r['condition'],k=k,f_ghz=F[k],
                max_curvature=curvature[k-1],u0_ratio=u0[k],phase_score=score[k],
                alert_at_curve=int(alarm[k]),true_jump_at_curve=int(k in truth_bins),
                gls_at_curve=raw[k],corrected_at_curve=loc[k],adaptive_at_curve=alg[k],
                gls_peak=raw[v],gls_peak_ghz=F[v],gls_peak_jump=int(v in truth_bins),
                adaptive_peak=alg[a],adaptive_peak_ghz=F[a],adaptive_peak_jump=int(a in truth_bins),
                adaptive_peak_absent=int(missing[a]),adaptive_peak_alert=int(alarm[a]),
                adaptive_peak_wrong_root=int(z['adaptive_pick'][a]!=near[a]),
                adaptive_peak_abs=norm(z['adaptive_q']-q)[a],adaptive_peak_den=den[a]))
            if r['condition']=='mixed' and any(t in r['parent'] for t in ('_notch__','_pass__')):
                examples.append((obj,k,target,100*norm(z['adaptive_q']-b)/norm(b),
                                 100*norm(z['GLS_q']-b)/norm(b),raw,loc,alg,truth_bins))
    table('resonance.csv',rows)
    assert len(examples)==4
    fig,axes=plt.subplots(2,4,figsize=(14.5,6.2),sharex=True)
    fig.subplots_adjust(top=.88,bottom=.20,wspace=.25,hspace=.15)
    for col,(obj,k,true,pred,base,raw,loc,alg,jumps) in enumerate(sorted(examples,key=lambda row:row[0])):
        a,b=axes[:,col]
        for ax in (a,b):
            ax.set_yscale('log')
            ax.set_xlim(.48,4.02)
            ax.grid(axis='y',color=PALE,lw=.6)
            ax.axvline(F[k],color=GRAY,ls=':',lw=1.1)
            for f in F[jumps]:ax.axvline(f,color=AMBER,lw=1.3,ls='--',alpha=.85)
        a.plot(F,base,color=RED,lw=1.25,label='Local GLS')
        a.plot(F,true,color=INK,lw=2.6,label='True contrast')
        a.plot(F,pred,color=SEA,lw=1.6,ls=(0,(2,2)),label='Adaptive VF')
        a.set_title('('+chr(97+col)+')  '+DUTS[obj],loc='left',pad=12)
        b.plot(F,raw,color=RED,lw=1.2)
        b.plot(F,loc,color=BLUE,lw=1.35,label='Corrected GLS')
        b.plot(F,alg,color=SEA,lw=1.5)
        b.axhline(5,color=INK,ls='-.',lw=.9)
        b.set(xticks=[.5,1,2,3,4],xlabel='Frequency (GHz)')
    axes[0,0].set_ylabel('Contrast amplitude (%)')
    axes[1,0].set_ylabel('Admittance error (%)')
    axes[1,0].plot([],[],color=GRAY,ls=':',label='Peak curvature')
    axes[1,0].plot([],[],color=AMBER,lw=1.3,ls='--',label='Injected jump')
    items={}
    for axis in axes[:,0]:
        handles,labels=axis.get_legend_handles_labels()
        items.update(zip(labels,handles))
    fig.legend(items.values(),items.keys(),loc='lower center',bbox_to_anchor=(.505,.02),
               ncol=6,frameon=False,fontsize=9.6,handlelength=2.2)
    save(fig,'resonance')

if __name__=='__main__':run()
