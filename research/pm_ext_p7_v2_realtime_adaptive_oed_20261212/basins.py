"""Post-score objective counterexamples. Fixed decisions, no endpoint is replaced."""
from study import *
from assess import verify_all,result
from io_utils import read,save
from ledger import entries,oid
from oed import tangent
from reconstruct import regularizer
from contract import NC
from time import perf_counter
from functools import lru_cache
R=regularizer(12)
def objective(x,net,y,codes,sigma):
    assert np.all(x>=0) and np.all(x<=5.5)
    a,b=ACTIVE_UPPER
    u=np.stack([coded(v,load_states(c,f)) for v,f,c in zip(net,FIT_FREQS,[codes]*4)])
    diff=(u-y)[:,:,a,b]/np.broadcast_to(sigma,(4,len(codes)))[:,:,None]
    data=.5*np.vdot(diff,diff).real/NC
    pen=.5*np.linalg.norm(R@x.ravel())**2/NC
    return dict(total=data+pen,prior=pen,data=data,standardized_rms=np.sqrt(np.mean(abs(diff)**2)/2))
def run():
    verify_all()
    data=[]
    stamp=perf_counter()
    for n in OBJECTS:
        x=load(source(n)/'vault'/(n+'.npz'))['x_projected']
        rt,mvp=tangent(x.ravel())
        st=np.stack([a[0] for a in rt])
        wire={s:result((n,s,24,'wire')) for s in SNRS}
        for a,p in entries():
            if a[0]!=n or a[3]=='wire':continue
            _,s,k,b=a
            pkt=load(p);z=result(a)
            d=dict(observation_id=oid(*a),panel=panel(n),target=n,snr=s,k=k,arm=b,
                   stored_value=z['objective'].item(),mvp_truth_once_per_target=mvp)
            for key,x0,net in [('own',z['x'],z['s_fit']),('projected',x,st),('other_wiring',wire[s]['x'],wire[s]['s_fit'])]:
                scores=objective(x0,net,pkt['y'],pkt['codes'],pkt['sigma'])
                d.update({key+'_'+t:v for t,v in scores.items()})
            d['self_rel_check']=abs(d['stored_value']-d['own_total'])/d['stored_value']
            assert d['self_rel_check']<2.e-4
            d['gap_lower']=max(0.,d['own_total']-min(d['projected_total'],d['other_wiring_total']))
            data.append(d)
    save(EV/'feasible_points.csv',data)
    print(len(data),'cost checks',max(q['self_rel_check'] for q in data),'wall',perf_counter()-stamp)
    for d in data:
        if d['k']==24 and d['arm']=='empty':
            print(d['target'],d['snr'],*(round(d[k],3) for k in ('own_total','projected_total','other_wiring_total','projected_standardized_rms')))
if __name__=='__main__':run()
