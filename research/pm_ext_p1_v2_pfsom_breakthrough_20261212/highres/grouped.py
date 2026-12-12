"""Run complete matched groups serially with same-device continuation before next group.

Use on a clean online worker with the unchanged legal payload + extend.py.
The separate group order also permits resuming after instance reclamation.
"""
from argparse import Namespace,ArgumentParser
from time import perf_counter
import json,gc
from common import np,package,prediction,OUT,applicable
from run import execute,environment,check,snapshot
from device import fixtures
from extend import resume,EXTRA,METHODS,LIMIT

def main(order):
    cases=package()['cases']
    info=environment('cuda',True)
    EXTRA.mkdir(exist_ok=True,parents=True)
    archive=[]
    for tag in order:
        name,_,init=tag.partition('_init')
        x0=int(init)/100 if init else .025
        assert x0 in (.025,.5,1.5)
        q=next(q for q in cases if q['case']==name)
        if init:assert q['target'] in ('shell_e06','shell_e09')
        print('Start matched group',tag,flush=True)
        args=Namespace(device='cuda',eager=False,check_only=False,prefix_only=False,cases=[name],
                       methods=METHODS,with_basin=False,save_prefix=True,from_prefix=False,
                       initial=x0,module='transfer',tag='one_group')
        execute(args)
        gc.collect()
        planned=applicable(METHODS,x0)
        start=cases.index(q)%len(planned)
        jobs=[]
        for method in planned[start:]+planned[:start]:
            p=prediction(tag,method)
            archive.append(p)
            with np.load(p,allow_pickle=False) as z:meta=json.loads(str(z['meta']))
            assert meta['device']==info and meta['method']==method
            if not init and meta['status']<=0 and meta['seconds']<LIMIT:
                jobs.append((q,method,p,EXTRA/p.name,meta))
        if jobs:
            t=perf_counter()
            model=fixtures('cuda',graph=True)
            held=fixtures('cuda',held=True,graph=True)
            check(model,'cuda',name)
            elapsed=perf_counter()-t
            print('Additional paid stages',tag,len(jobs),'shared setup',elapsed,flush=True)
            for job in jobs:
                if not job[3].is_file():
                    resume(model,held,job,info,elapsed)
                with np.load(job[3],allow_pickle=False) as z:meta=json.loads(str(z['meta']))
                assert meta['device']==info and meta['original_s']==job[-1]['seconds']
                archive.append(job[3])
                print('Extra saved',tag,job[1],flush=True)
            del model,held
            gc.collect()
        snapshot(OUT/'grouped.zip',archive)
        print('Group sealed for transfer',tag,len(archive),flush=True)
    print('Grouped complete',len(archive),flush=True)
if __name__=='__main__':
    default=['eccentric_core_shell_80','two_cubes_80']
    default+=[f'{family}_e{p}_70' for family in ['shell','hollow','gap'] for p in ['06','09']]
    default+=[f'shell_e{p}_70_init{t}' for t in ['050','150'] for p in ['06','09']]
    arg=ArgumentParser()
    arg.add_argument('--groups',nargs='+',default=default)
    main(arg.parse_args().groups)
