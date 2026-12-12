"""Isolate mesh-only vs common-interface changes. No vault or observed waves."""
import json,argparse
from time import perf_counter,process_time
import numpy as np
from b_replay import inventory,compute,material
from b_model import Fixture,FREQ,RUN,contract,reserve_gpu
from subcell import prolong,restrict

WORK=RUN/'transfer'
VARIANTS=('repeat','interface')
def run(device):
    paths=inventory()
    WORK.mkdir(exist_ok=True)
    if (WORK/'complete.json').exists():
        print('Reuse the fixed readout archive');return
    with np.load(RUN/'legal'/'design.npz') as d:gamma=d['gamma'][-1]
    wait=perf_counter()
    if device=='mps':reserve_gpu()
    t,c=perf_counter(),process_time()
    ff=Fixture(32,FREQ[-1],fine=True,held=True,device=device)
    run=dict(wait_s=t-wait,device=device,setup_wall_s=perf_counter()-t,setup_cpu_s=process_time()-c)
    done=0
    try:
        names=[]
        for j,(k,f) in enumerate(paths.items()):
            with np.load(f) as z:eps=material(z)
            for mode in (VARIANTS if j%2==0 else VARIANTS[::-1]):
                file=WORK/f'{k}_{mode}.npz'
                names.append(file.name)
                if file.exists():continue
                ts,cs=perf_counter(),process_time()
                if mode=='repeat':
                    vol=eps[-1].repeat(2,0).repeat(2,1).repeat(2,2)
                    np.testing.assert_allclose(restrict(vol[None])[0],eps[-1],rtol=1.e-13,atol=1.e-13)
                else:vol=prolong(eps)[-1]
                assert vol.shape==(32,32,32) and vol.imag.min()>-1.e-10
                s,w,h,a=compute(ff,vol,gamma)
                contract.write_npz(file,s=s,h2=w,h12=h,audit=json.dumps(a),device=device,
                    wall_s=perf_counter()-ts,cpu_s=process_time()-cs)
                print(k,mode,round(perf_counter()-ts,3),a['max_original_residual'],flush=True)
                done+=1
        assert len(names)==len(set(names))==96 and all((WORK/a).is_file() for a in names)
        contract.write_json(WORK/'complete.json',dict(complete=True,files=names))
    finally:
        with (WORK/'runs.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(**run,done=done,wall_s=perf_counter()-t,cpu_s=process_time()-c))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=('mps','cpu'),default='mps')
    run(p.parse_args().device)
