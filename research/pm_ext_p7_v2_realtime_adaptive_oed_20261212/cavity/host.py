"""Two wall-clock paced asynchronous replays. Sleeping receiver emulates RF acquisition, not computation."""
from common import *
from realtime import offline,Incremental
from scan import gateway
from concurrent.futures import ThreadPoolExecutor
from time import sleep,thread_time
def pace(work,out):
    pub=read(work/'public.npz')
    cache=offline(pub)
    rows=[]
    for target,snr in (('qsp01',70),('qsp06',80)):
        k=24
        runner=Incremental(pub,cache,k,snr,'async')
        acquire=gateway(work,pub,target,snr)
        d=t0(k)
        slot=.048+16*d
        ids=pub[f'empty_{snr}_24'][:8].copy()
        all_y=[]
        def receive(order):
            start=perf_counter()
            sleep(slot)
            y=acquire(order,np.full(4,d))
            return y,start,perf_counter()
        with ThreadPoolExecutor(max_workers=1) as pool:
            zero=perf_counter()
            sleep(1.032)
            first,_,ready=pool.submit(receive,ids[:4]).result()
            all_y.append(first)
            for n in range(4,24,4):
                future=pool.submit(receive,ids[n:n+4].copy())
                if n<20:
                    start=perf_counter();cpu=thread_time()
                    new,payload,_,_,_,_=runner.push(ids.copy(),all_y[-1].copy(),np.full(len(ids),d))
                    ids=np.r_[ids,new]
                    assert len(payload)==32
                    cost=thread_time()-cpu;done=perf_counter()
                next_y,launch,end=future.result()
                all_y.append(next_y)
                if n<20:
                    rows.append(dict(target=target,snr=snr,k=k,observed=n,pending=4,
                                     prefix_ready_s=ready-zero,launch_s=launch-zero,decision_start_s=start-zero,
                                     packet_ready_s=done-zero,current_batch_end_s=end-zero,
                                     decision_cpu_s=cost,decision_wall_s=done-start,modeled_slot_s=slot,
                                     nominal_margin_s=slot-(done-start),measured_margin_s=end-done,
                                     actual_overlap_s=max(0.,min(end,done)-max(launch,start)),future_used=False,
                                     planned_codes=' '.join(map(str,new))))
                    assert ready<=start<done<end
                ready=end
        elapsed=perf_counter()-zero
        old=read(work/'scans'/(key(target,snr,k,'async')+'.npz'))
        np.testing.assert_array_equal(ids,old['code_ids'])
        np.testing.assert_array_equal(np.concatenate(all_y),old['train'])
        for r in rows[-4:]:
            r.update(total_elapsed_s=elapsed,host_overhead_s=elapsed-12.,all_ids_equal=True,all_waves_equal=True)
        progress(f'{target} {elapsed:.4f}s')
    save_csv(out/'host.csv',rows)
if __name__=='__main__':pace(WORK if len(sys.argv)==1 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
