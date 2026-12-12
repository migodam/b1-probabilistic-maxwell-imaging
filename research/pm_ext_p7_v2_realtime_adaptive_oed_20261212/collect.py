"""Sequential and pipelined replays. The instrument never hands out its internal network."""
from study import *
from controller import Controller,timed
from collections import defaultdict
from time import perf_counter,process_time
import gc, argparse

class Instrument:
    def __init__(self,name,snr):
        src=source(name)
        with np.load(src/'legal/design.npz') as d,np.load(src/'legal'/f'{name}.npz') as y, \
                np.load(src/'vault'/f'{name}.npz') as r:
            self.s=r['fine_s'][:4,:16,:16]
            self.tol=r['tolerance']
            self.thermal=(y[f'coded_{snr}']-r['coded_clean'])/float(y[f'coded_sigma_{snr}'])
            assert np.max(abs(self.clean(d['codes'])-r['coded_clean']))<1e-12
    def clean(self,codes):
        return np.stack([coded(s,load_states(codes,f,self.tol)) for s,f in zip(self.s,FIT_FREQS)])
    def read(self,codes,sigma,n):
        assert n+len(codes)<=24
        return self.clean(codes)+self.thermal[:,n:n+len(codes)]*sigma[None,:,None,None]

def acquire(cache,sim,snr,k,arm,engine=timed):
    d,sg=base(snr,k)
    dwell=np.full(k,d); sigma=np.full(k,sg)
    ids=np.full(k,-1,int)
    codes=np.empty((k,12),int)
    y=np.empty((4,k,4,4),complex)
    stats=defaultdict(list)
    empty=cache[f'empty_{snr}_{k}']
    if arm in STATIC:
        if arm=='archive':
            codes[:]=cache['archive']
        else:
            ids[:]=np.arange(k) if arm=='random' else cache[f'{arm}_{snr}_{k}']
            codes[:]=POOL[ids]
        y[:]=sim.read(codes,sigma,0)
    else:
        ctrl=Controller(cache,empty,arm,sg)
        lag=4 if arm=='pipe' else 0
        warm=4+lag
        ids[:warm]=empty[:warm]; codes[:warm]=POOL[ids[:warm]]
        y[:,:4]=sim.read(codes[:4],sigma[:4],0)
        for pos in range(warm,k,4):
            n=pos-lag
            # No pending wave has even been generated when this view is passed.
            seq,payload,info=engine(ctrl,y[:,:n],ids[:pos],sigma[:pos])
            window=.048*lag+16*dwell[n:pos].sum()
            stall=max(0.,info['round_s']-window)
            assert stall<64*d
            dwell[pos:pos+4]-=stall/64
            sigma[pos:pos+4]=sigma_for(snr,dwell[pos:pos+4])
            ids[pos:pos+4]=seq
            codes[pos:pos+4]=np.frombuffer(payload,dtype='uint8').reshape(4,12)
            info.update(window_s=window,stall_s=stall)
            for field,val in info.items():stats[field].append(val)
            y[:,n:n+4]=sim.read(codes[n:n+4],sigma[n:n+4],n)
        if lag:y[:,-4:]=sim.read(codes[-4:],sigma[-4:],k-4)
        assert np.array_equal(POOL[ids],codes)
    for field in ('posterior','var_before','var_after','locator'):
        stats[field]=np.asarray(stats[field]).reshape(-1,216)
    for field in ('prefix','committed'):
        stats[field]=np.asarray(stats[field],int)
    for field in ('round_s','round_cpu_s','window_s','stall_s','greedy_s','update_s','gain'):
        stats[field]=np.asarray(stats[field])
    overhead=4*(1.032+.012*k)
    assert abs(dwell.sum()*16+overhead+sum(stats['stall_s'])-2*k)<1e-11
    assert len(set(map(tuple,codes)))==k
    return dict(codes=codes,y=y,sigma=sigma,pool_id=ids,dwell=dwell,overhead_s=overhead,
                budget_s=2*k,**stats)

def check_reuse(t,snr,k,arm,z):
    if arm not in STATIC or arm=='network' or t not in TARGETS or k==8:return -1.
    path=V1/f'legal/{t}_{snr}_{arm}_k{k}_t{2*k}.npz'
    if not path.exists():return -1.
    old=load(path)
    assert np.array_equal(z['codes'],old['codes'])
    err=float(np.max(abs(z['y']-old['y'])))
    assert err<1e-13
    z['y']=old['y']
    return err

def main():
    t0=perf_counter()
    cache={**load(W/'cache.npz'),**load(W/'network.npz')}
    setup=perf_counter()-t0
    gc.collect()
    gc.disable()
    durations=[]; checks=[]; total=0
    for t,snr,k,arm in sessions():
        path=legal(t,snr,k,arm)
        if path.exists():continue
        z=acquire(cache,Instrument(t,snr),snr,k,arm)
        delta=check_reuse(t,snr,k,arm,z)
        if delta>=0:checks.append(delta)
        write_npz(path,**z)
        durations.extend(z['round_s'])
        total+=1
    gc.enable()
    print('sessions',total,'timings',len(durations),'reused',len(checks),max(checks,default=0))
    if durations:
        print('decision_ms',np.percentile(durations,[0,50,95,99,100])*1000)
        write_json(W/'acquisition.json',dict(setup_s=setup,replay_s=perf_counter()-t0,n=total,
          rounds=len(durations),n_previous=len(checks),max_abs_previous=max(checks,default=0.)))
if __name__=='__main__':main()
