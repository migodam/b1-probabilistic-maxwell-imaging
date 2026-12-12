"""Simulate acquisitions by time slot. Private instrument, public controller, offline oracle."""
import accelerate
import argparse,time
from collections import defaultdict
from functools import lru_cache
from settings import (SOURCE,RUN,POOL,budget,manifest,stem,write_npz,write_json,np,SLOT,
                      SNRS,TARGETS,SLOTS)
from instrument import Instrument,archive
from oed import prior,nominal,empty_state,tangent,gram,greedy,Controller
from time import perf_counter, process_time

def path(name,snr,arm,k,t):
    return RUN/'legal'/(stem(name,snr,arm,k,t)+'.npz')

def static(references=False):
    """Empty design is reusable. Save costs independently of acquisition time."""
    tic,pc=perf_counter(),process_time()
    keys=set()
    for name,snr,arm,k,t in manifest():
        if arm not in ('empty','empty_pad','random','archive'): continue
        b=budget(snr,k,t,arm)
        if arm.startswith('empty'):
            keys.add((snr,k,t,b['sigma']))
        filename=path(name,snr,arm,k,t)
        if filename.exists() or arm.startswith('empty'): continue
        if arm=='archive':
            codes,y,sg=archive(name,snr)
            assert np.isclose(b['sigma'],sg,rtol=1e-13,atol=0)
        else:
            codes=POOL[:k]
            y=Instrument(name,snr,b['sigma']).read(codes)
        write_npz(filename,codes=codes,y=y,**b,online_s=0.,online_cpu_s=0.,timeout=False)
    start,pc=perf_counter(),process_time()
    g=gram(empty_state())
    info={'empty_build_s':perf_counter()-start,'greedy':[]}
    book={}
    for snr,k,t,sg in sorted(keys):
        q=perf_counter()
        ids,_,_,gains=greedy(g,sg,[],k)
        book[sg,k]=ids
        info['greedy'].append(dict(snr=snr,k=k,t=t,sigma=sg,ids=ids,seconds=perf_counter()-q))
    info.update(empty_design_s=perf_counter()-start,empty_design_cpu=process_time()-pc)
    for name,snr,arm,k,t in manifest():
        if arm not in ('empty','empty_pad'): continue
        b=budget(snr,k,t,arm)
        codes=POOL[book[b['sigma'],k]]
        y=Instrument(name,snr,b['sigma']).read(codes)
        write_npz(path(name,snr,arm,k,t),codes=codes,y=y,**b,online_s=0.,online_cpu_s=0.,timeout=False)
    # Use the correct dwell even for the short-budget discovery codes.
    for snr in SNRS:
        for k,t in SLOTS:
            sg=budget(snr,k,t,'cl')['sigma']
            if (sg,k) not in book:
                q=perf_counter()
                ids=greedy(g,sg,[],8)[0]
                info['greedy'].append(dict(snr=snr,k=k,t=t,sigma=sg,ids=ids,seconds=perf_counter()-q))
                book[sg,k]=ids
    write_npz(RUN/'explore.npz',**{f'{s}_{k}_{t}':book[budget(s,k,t,'cl')['sigma'],k][:8]
                                  for k,t in SLOTS for s in SNRS},pool=POOL)
    info['wall_incl_replay']=perf_counter()-tic
    write_json(RUN/'static_timing.json',info)

def feedback(name,snr,arm,k,t):
    b=budget(snr,k,t,arm)
    sim=Instrument(name,snr,b['sigma'])
    with np.load(RUN/'explore.npz') as d:
        initial=d[f'{snr}_{k}_{t}'].tolist()
    c=Controller(initial,b['sigma'],'D' if arm=='cl' else 'roi')
    y=sim.read(POOL[initial])
    history=defaultdict(list)
    for _ in range((k-8)//4):
        start,pc=perf_counter(),process_time()
        next_codes,row=c.decide(y)
        row['round_s']=perf_counter()-start
        row['round_cpu_s']=process_time()-pc
        for key,val in row.items():
            history[key].append(val)
        y=np.concatenate([y,sim.read(next_codes)],axis=1)
    delay=np.asarray(history['round_s'])
    print(stem(name,snr,arm,k,t),np.round(delay,3),'overtime',int(sum(delay>SLOT)),flush=True)
    write_npz(path(name,snr,arm,k,t),codes=POOL[c.obs],y=y,**b,**history,
              online_s=sum(delay),online_cpu_s=sum(history['round_cpu_s']),timeout=bool(max(delay)>SLOT))

def oracle():
    """Projection labels only here. No controller call. No holdout readings."""
    timing=[]
    for name in TARGETS:
        start,cpu=perf_counter(),process_time()
        with np.load(SOURCE/'vault'/f'{name}.npz') as v:
            x=v['x_projected'].ravel()
        state,mvp=tangent(x)
        g=gram(state)
        base=perf_counter()-start
        for snr in SNRS:
            for k,t in SLOTS:
                b=budget(snr,k,t,'oracle')
                q=perf_counter()
                ids=greedy(g,b['sigma'],[],k)[0]
                dur=perf_counter()-q
                codes=POOL[ids]
                y=Instrument(name,snr,b['sigma']).read(codes)
                write_npz(path(name,snr,'oracle',k,t),codes=codes,y=y,**b,online_s=0.,online_cpu_s=0.,
                          timeout=False,design_s=dur,design_base_s=base)
        timing.append(dict(name=name,base_s=base,wall_incl_replay=perf_counter()-start,
                           cpu_incl_replay=process_time()-cpu,mvp=mvp,residual=max(q[3] for q in state)))
        print(name,timing[-1],flush=True)
    write_json(RUN/'oracle_timing.json',timing)

def main():
    op=argparse.ArgumentParser()
    op.add_argument('mode',choices=['static','feedback','oracle','all'])
    op.add_argument('--filter',default='')
    args=op.parse_args()
    if args.mode in ('static','all'): static()
    if args.mode in ('feedback','all'):
        q=perf_counter()
        empty_state(); prior(); nominal()
        print('common empty cache',perf_counter()-q,flush=True)
        for a in ('cl','roi'):
            for m in manifest():
                if m[2]==a and args.filter in stem(*m) and not path(*m).exists():
                    feedback(*m)
    if args.mode in ('oracle','all'): oracle()
if __name__=='__main__':
    main()
