"""Replay every paid packet without any holdout. Check both physical clocks and decisions."""
from study import *
from collect import Instrument
from controller import Controller
from collections import defaultdict
import json
from time import perf_counter
from io_utils import save
NATIVE=W/'native'
def source_name(n,s):
    prefix='pm_highres3d_20261211' if n in TARGETS else 'pm_p7v2_sparse_open_20261212'
    return f'{prefix}_{n}_{s}'
def oid(name,s,k,b):
    return 'p7v2o_'+key(name,s,k,b)
def entries():
    for a in sessions():
        yield a,legal(*a)
        if a[-1] in ACTIVE:
            yield (*a[:-1],a[-1]+'_native'),NATIVE/'legal'/(key(*a)+'.npz')
    from nofeedback import cases
    for a in cases():yield a,legal(*a)
    for n in OBJECTS:
        for s in SNRS:
            a=n,s,24,'wire'
            f=W/'wiring/legal'/(key(*a)+'.npz')
            if f.exists():yield a,f
def run():
    t0=perf_counter()
    cache={**load(W/'cache.npz'),**load(W/'network.npz')}
    from nofeedback import design
    uniform={s:design(cache,s) for s in SNRS}
    acquisitions=[];slots=[];decisions=[];covered=[]
    maps={tuple(c):i for i,c in enumerate(POOL)}
    for a,f in entries():
        n,s,k,arm=a
        if arm=='wire':continue
        core=arm.removesuffix('_native')
        d0,sg=base(s,k)
        z=load(f);d=z['dwell'];codes=z['codes'];pid=z['pool_id']
        assert np.array_equal(pid,[maps.get(tuple(c),-1) for c in codes])
        y=Instrument(n,s).read(codes,sigma_for(s,d),0)
        diff=np.max(abs(y-z['y']))
        assert diff<1e-13 and np.max(abs(sigma_for(s,d)-z['sigma']))<1e-14
        assert len(set(map(tuple,codes)))==k and np.all((codes>=0)&(codes<3))
        info=dict(observation_id=oid(*a),panel=panel(n),target=n,snr=s,k=k,arm=arm,budget_s=k*2)
        e=cache[f'empty_{s}_{k}']
        lag=4 if core=='pipe' else 0
        feedback=core in ACTIVE+STRESS
        rounds=(k-4-lag)//4 if feedback else 0
        if feedback:
            assert np.array_equal(pid[:4+lag],e[:4+lag])
            ctrl=Controller(cache,e,core,sg)
        elif core=='archive':assert np.array_equal(codes,cache['archive'])
        elif core=='random':assert np.array_equal(pid,np.arange(k))
        elif core=='empty':assert np.array_equal(pid,e)
        elif core=='uniform':assert np.array_equal(pid,uniform[s])
        elif core=='network':assert np.array_equal(pid,cache[f'network_{s}_{k}'])
        assert rounds==len(z['round_s'])
        delays=np.zeros(k); recheck=0.
        for r in range(rounds):
            i,j=(r+1)*4,(r+1)*4+lag
            assert i==z['prefix'][r] and j==z['committed'][r]
            cmd,packet,_,stats=ctrl.choose(y[:,:i].copy(),pid[:j].copy(),z['sigma'][:j].copy())
            assert np.array_equal(cmd,pid[j:j+4]) and np.array_equal(np.frombuffer(packet,dtype='uint8'),codes[j:j+4].ravel())
            for field in ('var_before','var_after','posterior','gain'):
                delta=float(np.max(abs(np.asarray(stats[field])-z[field][r])))
                recheck=max(delta,recheck)
            window=lag*.048+16*sum(d[i:j])
            w=z['round_s'][r]
            delays[j]=max(0.,w-window)
            assert abs(window-z['window_s'][r])<1e-11 and abs(delays[j]-z['stall_s'][r])<1e-11
            assert np.max(abs(d[j:j+4]-(d0-delays[j]/64)))<1e-14
            p=stats['posterior']
            before=stats['var_before'];after=stats['var_after']
            decisions.append(dict(**info,round=r+1,completed=i,scheduled=j,
                first_new=j+1,last_new=j+4,wall_ms=w*1000,cpu_ms=z['round_cpu_s'][r]*1000,
                update_ms=z['update_s'][r]*1000,greedy_ms=z['greedy_s'][r]*1000,
                meets_15ms=w<.015,meets_10ms=z['greedy_s'][r]<.010,
                overlap_s=min(window,w),window_s=window,stall_s=delays[j],
                next_dwell_ms=d[j]*1000,forecast_trace_before=before.sum(),
                forecast_trace_after=after.sum(),forecast_weighted_after=p@after,
                max_probability=p.max(),effective_cells=1/np.dot(p,p),
                posterior_peak=int(np.argmax(p)),candidates=544,extra_fullwave=0))
        assert recheck<1e-10
        t=4*1.032
        for i in range(k):
            t+=delays[i]
            end=t+.048+16*d[i]
            h=(i-4-lag)//4+1 if feedback and i>=4+lag else 0
            slots.append(dict(**info,slot=i+1,round=h,pool_index=pid[i] if pid[i]>=0 else '',
                loads=' '.join(map(str,codes[i])),start_s=t,end_s=end,dwell_per_source_s=d[i],
                sigma_real=z['sigma'][i],paid_gap_s=delays[i]))
            t=end
        assert np.max(abs(d[:(4+lag if feedback else k)]-d0))<1e-14 and abs(t-2*k)<1e-11
        acquisitions.append(dict(**info,input_path=str(f.relative_to(W)),n_decisions=rounds,
            calibration_s=4*1.032,switch_and_fixed_s=.048*k,total_integration_s=16*d.sum(),
            online_s=sum(z['round_s']),online_cpu_s=sum(z['round_cpu_s']),stall_s=sum(delays),
            hidden_s=sum(z['round_s'])-sum(delays),max_ms=max(z['round_s'],default=0)*1000,
            over15=int(sum(z['round_s']>=.015)),over10_rank=int(sum(z['greedy_s']>=.010)),
            closure_error_s=t-2*k,max_wave_abs=diff,decision_replay_abs=recheck,
            noise_source=source_name(n,s)+'_coded',h1=source_name(n,s)+'_h1',h2=source_name(n,s)+'_h2'))
    for name,rows in [('acquisitions',acquisitions),('codebooks',slots),('decisions',decisions)]:
        save_csv(EV/(name+'.csv'),rows)
    results=[]
    for arm in ACTIVE+STRESS+('serial_native','pipe_native'):
        rs=[r for r in decisions if r['arm']==arm]
        for k in (0,)+KS:
            items=[r for r in rs if not k or r['k']==k]
            if not items:continue
            total=sum(r['wall_ms'] for r in items)
            row=dict(arm=arm,k=k or 'all',n=len(items),n_ge15=sum(not r['meets_15ms'] for r in items),
                n_greedy_ge10=sum(not r['meets_10ms'] for r in items),total_s=total/1000,
                lost_s=sum(r['stall_s'] for r in items),hidden_s=sum(r['overlap_s'] for r in items))
            for field in ('wall_ms','cpu_ms','greedy_ms','update_ms'):
                p=np.percentile([r[field] for r in items],[50,95,99,100])
                for j,v in zip(('median','p95','p99','max'),p):row[field+'_'+j]=v
            results.append(row)
    save_csv(EV/'timing.csv',results)
    stats=dict(n=len(acquisitions),commands=len(slots),decisions=len(decisions),max_abs_wave=float(max(x['max_wave_abs'] for x in acquisitions)),
        max_abs_clock=max(abs(x['closure_error_s']) for x in acquisitions),max_policy_delta=max(x['decision_replay_abs'] for x in acquisitions),
        wall_s=perf_counter()-t0)
    write_json(EV/'acquisition_audit.json',stats)
    print(stats)
if __name__=='__main__':run()
