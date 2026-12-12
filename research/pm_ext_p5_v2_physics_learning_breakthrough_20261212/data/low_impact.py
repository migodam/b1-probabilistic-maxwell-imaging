"""Low priority MPS stream under macOS, charged CPU time averaged across samples."""
import argparse, json, time
from pathlib import Path
from adaptive import ART, HERE, next_item, pressure
from sample_order import stream

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['mps','hybrid_mps'],default='hybrid_mps')
    ap.add_argument('--out',type=Path,default=ART/'data')
    ap.add_argument('--stop-file',type=Path,default=ART/'cloud/data_cuda_ready')
    ap.add_argument('--budget',type=float,default=.25)
    a=ap.parse_args()
    assert 0<a.budget<=1
    start=time.perf_counter()
    proc=time.process_time()
    first=next_item(a.out)
    import torch
    import numpy as np
    from generate import BENCH, generate, write_json, FREQUENCIES
    torch.set_num_threads(1)
    with np.load(ART.parent/BENCH.name/'legal'/'design.npz') as d:
        assert tuple(d['frequency_ghz'])==tuple(FREQUENCIES[:4])
        assert int(d['n_truth'])==24 and int(d['n'])==12
        codes=d['codes']
    meta=dict(device=a.device,torch=str(torch.__version__),numpy=np.__version__,start=first,
              cpu_limit=a.budget,pressure_wait_s=0.,pacing_s=0.)
    run=a.out/'audit'/f'run_mps_{first:04d}.json'
    write_json(run,meta)
    def normal():
        if pressure()[0]<=1:
            return
        t=time.perf_counter()
        torch.mps.empty_cache()
        print('memory pressure, paused',time.strftime('%H:%M:%S'),flush=True)
        while pressure()[0]>1:
            time.sleep(10)
        meta['pressure_wait_s']+=time.perf_counter()-t
    for k,(split,i) in enumerate(stream()):
        if k<first: continue
        if a.stop_file.exists(): break
        normal()
        if a.stop_file.exists(): break
        generate(split,i,a.device,codes,a.out,before_frequency=normal)
        meta['next_offset']=k+1
        meta['wall_s']=time.perf_counter()-start
        meta['cpu_s']=time.process_time()-proc
        meta['driver_bytes']=torch.mps.driver_allocated_memory()
        write_json(run,meta)
        t0=time.perf_counter()
        while not a.stop_file.exists():
            delay=(time.process_time()-proc)/a.budget-(time.perf_counter()-start)
            if delay<.05: break
            time.sleep(min(delay,4))
        meta['pacing_s']+=time.perf_counter()-t0
    meta.update(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-proc,
                complete=next_item(a.out)==230)
    write_json(run,meta)
    print('P5 MPS released',json.dumps(meta),flush=True)

if __name__=='__main__':
    main()
