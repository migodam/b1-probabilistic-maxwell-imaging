"""Separate native acquisitions and a physical-time loopback (no radio device)."""
from study import *
from hot import Native,check,build
from collect import acquire,Instrument
from concurrent.futures import ThreadPoolExecutor
import time,ctypes,gc,sys,os
from time import perf_counter as clock
F=W/'native'
def qos():
    if sys.platform!='darwin':return -1
    return ctypes.CDLL('/usr/lib/libSystem.B.dylib').pthread_set_qos_class_self_np(0x19,0)
class Engine:
    def __init__(self,cache,snr,k,arm):
        self.raw=Native(cache,snr,k,arm)
    def __call__(self,reference,y,sched,sd):
        # Only this call is needed before command handoff. Variance is diagnostic.
        packet,pick,p,gain,w,c,u,g=self.raw.call(y,sched,sd)
        h=reference.sg**2*reference.reg+(reference.sg/sd)**2@reference.g[sched]
        v0=reference.sg**2/h
        v1=reference.sg**2/(h+reference.g[pick].sum(0))
        return pick,packet,dict(prefix=y.shape[1],committed=len(sched),posterior=p,gain=gain,
                 var_before=v0,var_after=v1,round_s=w,round_cpu_s=c,update_s=u,greedy_s=g)
def cases():
    for a in sessions():
        if a[-1] in ACTIVE:yield a
def path(a):return F/'legal'/(key(*a)+'.npz')
def capture(cache):
    stats=[]
    t0=clock()
    for a in cases():
        n,s,k,arm=a
        if path(a).exists():continue
        mode=Engine(cache,s,k,arm)
        z=acquire(cache,Instrument(n,s),s,k,arm,engine=mode)
        write_npz(path(a),**z)
    print('native acquisition',clock()-t0)
def compare():
    records=[]; rounds=[]
    from controller import Controller
    cache=load(W/'cache.npz')
    for a in cases():
        n,s,k,b=a
        z=load(path(a)); old=load(legal(*a))
        same=all(np.array_equal(z[x],old[x]) for x in ('codes','sigma','y'))
        records.append(dict(session=key(*a),arm=b,identical=same,
          changed_codes=int(np.any(z['codes']!=old['codes'],axis=1).sum()),
          max_wave_change=float(np.max(abs(z['y']-old['y']))),
          stall_ms=sum(z['stall_s'])*1000,dwell_s=z['dwell'].sum()*16,
          budget_s=2*k,closure_s=16*z['dwell'].sum()+z['overhead_s']+z['stall_s'].sum()-2*k))
        ctrl=Controller(cache,cache[f'empty_{s}_{k}'],b,base(s,k)[1])
        for r,(i,j) in enumerate(zip(z['prefix'],z['committed'])):
            choice,cmd,_,ref=ctrl.choose(z['y'][:,:i].copy(),z['pool_id'][:j],z['sigma'][:j])
            assert np.array_equal(choice,z['pool_id'][j:j+4]) and cmd==z['codes'][j:j+4].astype('uint8').tobytes()
            delta=max(np.max(np.abs(z[f][r]-ref[f])) for f in ('var_before','var_after','gain','posterior'))
            assert delta<1.e-11
            rounds.append(dict(session=key(*a),arm=b,round=r+1,prefix=i,committed=j,
               wall_ms=z['round_s'][r]*1e3,cpu_ms=z['round_cpu_s'][r]*1e3,greedy_ms=z['greedy_s'][r]*1e3,
               update_ms=z['update_s'][r]*1e3,stall_s=z['stall_s'][r],window_s=z['window_s'][r],
               max_absolute_difference=delta))
    save_csv(EV/'native_sessions.csv',records);save_csv(EV/'native_rounds.csv',rounds)
    print('same input',sum(x['identical'] for x in records),'changed codes',sum(x['changed_codes'] for x in records))
    for b in ACTIVE:
        w=np.array([r['wall_ms'] for r in rounds if r['arm']==b])
        print(b,len(w),np.percentile(w,[0,50,95,99,100]),'miss',sum(w>=15))
def wait_until(t):
    time.sleep(max(0.,t-clock()))

def deliver(engine,y,ids,sd):
    t0=clock()
    cmd,idx,p,g,w,c,u,h=engine.call(y,ids,sd)
    return t0,clock(),cmd,idx,w,c
def realtime(cache):
    results=[]
    with ThreadPoolExecutor(max_workers=1,initializer=qos) as pool:
        pool.submit(clock).result()
        for n,s in (('graded_shell',70),('sparse_05',80)):
            for b in ('pipe','serial'):
                a=n,s,24,b
                z=load(path(a)); ctrl=Native(cache,s,24,b)
                d,_=base(s,24)
                dt=4*(.048+16*d)
                lag=4 if b=='pipe' else 0
                # Prepare stream buffers. Only a completed prefix is ever transferred.
                stream=[z['y'][:,i:i+4].copy() for i in range(0,24,4)]
                received=np.empty_like(z['y'])
                t0=clock();due=t0+4*1.032+dt
                wait_until(due)
                for r,(i,j) in enumerate(zip(z['prefix'],z['committed'])):
                    received[:,i-4:i]=stream[i//4-1]
                    release=clock()
                    f=pool.submit(deliver,ctrl,received[:,:i],z['pool_id'][:j],z['sigma'][:j])
                    deadline=due+(dt if lag else 0.)
                    if lag:wait_until(deadline)
                    begin,done,cmd,idx,w,c=f.result()
                    assert cmd==z['codes'][j:j+4].astype('uint8').tobytes()
                    assert np.array_equal(idx,z['pool_id'][j:j+4])
                    # Host dispatch time is included. Trim integration by the physical delay.
                    stall=max(0.,done-deadline)
                    assert stall<64*d
                    results.append(dict(session=key(*a),arm=b,round=r+1,prefix=i,committed=j,
                        release_s=release-t0,dispatch_ms=1000*(begin-release),decision_ms=w*1e3,cpu_ms=c*1e3,
                        completion_s=done-t0,e2e_ms=1000*(done-release),deadline_s=deadline-t0,
                        margin_s=deadline-done,late_s=stall,next_dwell_s=d-stall/64,
                        total_wall_s='',finish_error_ms=''))
                    due+=dt
                    wait_until(due)
                if lag:
                    due+=dt;wait_until(due)
                elapsed=clock()-t0
                results[-1].update(total_wall_s=elapsed,finish_error_ms=(elapsed-48.)*1e3)
                print(key(*a),elapsed,flush=True)
                save_csv(EV/'host_clock.csv',results)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='build':build();sys.exit()
    cache=load(W/'cache.npz')
    print('ratio checks',check(cache),'QoS',qos(),flush=True)
    gc.collect();gc.disable()
    if op=='capture':capture(cache);compare()
    elif op=='compare':compare()
    elif op=='clock':realtime(cache)
    else:raise ValueError(op)
