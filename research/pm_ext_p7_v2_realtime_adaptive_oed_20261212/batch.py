"""Optional per-object scheduling for homogeneous paired terminal solves."""
from study import *
from run_open import single,unique,pred,inputs,digest
from concurrent.futures import ProcessPoolExecutor,as_completed
import time,sys,argparse,platform

def batch():
    p=argparse.ArgumentParser()
    p.add_argument('--indices',type=int,nargs='+',required=True)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--ks',nargs='+',type=int,default=KS)
    p.add_argument('--arms',nargs='+',default=arms(24))
    p.add_argument('--snrs',nargs='+',type=int,default=SNRS)
    p.add_argument('--segments',type=int,default=2)
    p.add_argument('--order',choices=['first','last'],default='last')
    p.add_argument('--mode',choices=['solve','audit','both'],default='both')
    a=p.parse_args()
    assert not (W/'seal.json').exists()
    print('Start',time.ctime(),a,platform.machine(),np.__version__,flush=True)
    t=time.monotonic()
    pairs=list(unique().items())
    if a.order=='last':pairs.reverse()
    tasks=[]
    for arg,main in pairs:
        n,s,k,b=arg
        if arg!=main or OBJECTS.index(n) not in a.indices or s not in a.snrs or k not in a.ks or b not in a.arms:continue
        if a.mode!='audit' and pred(*arg).exists():
            with np.load(pred(*arg)) as z:
                if (z['converged'] or int(z['segments'])>=a.segments) and a.mode=='solve':continue
        if a.mode!='solve' and (W/'audit'/(key(*arg)+'.npz')).exists() and str(load(W/'audit'/(key(*arg)+'.npz'))['sha256'])==digest(pred(*arg)):continue
        tasks.append((arg,a.mode,a.segments))
    print('tasks',len(tasks),flush=True)
    failed=0
    with ProcessPoolExecutor(max_workers=a.jobs) as exe:
        fs=[exe.submit(one,task) for task in tasks]
        for i,f in enumerate(as_completed(fs)):
            ok,msg=f.result()
            print(i+1,round(time.monotonic()-t,2),msg,flush=True)
            failed+=int(not ok)
    if failed:sys.exit(f'{failed} failures')

def one(task):
    args,mode,segments=task
    if mode!='both':return single(task)
    ok,msg=single((args,'solve',segments))
    if not ok:return ok,msg
    ok,a=single((args,'audit',segments))
    return ok,msg+' '+a
if __name__=='__main__':batch()
