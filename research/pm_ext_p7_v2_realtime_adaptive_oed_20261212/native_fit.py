"""Fit independent native serial scans. Identical pipeline packets refer to the main fit."""
import os,sys
from pathlib import Path
U0=Path(__file__).resolve().parent
main=Path(os.environ.get('P7V2_MAIN',os.environ.get('P7V2_RUN',U0.parents[1]/'.artifacts'/U0.name))).resolve()
os.environ['P7V2_RUN']=str(main/'native')
os.environ["P7V2_MAIN"]=str(main)
from batch import *
from run_open import verify,write_json,load
def start():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--indices',nargs='+',type=int,default=range(12))
    p.add_argument('--segments',type=int,default=2)
    p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    jobs=[]
    stamp={}
    assert not (W/'seal.json').exists()
    for args in sessions():
        n,s,k,b=args
        if b not in ('pipe','serial') or OBJECTS.index(n) not in a.indices:continue
        name=key(*args)
        if b=='pipe':
            if not a.seal:continue
            d=load(main/'legal'/(name+'.npz'));u=load(legal(*args))
            assert all(np.array_equal(d[q],u[q]) for q in ('sigma','codes','y'))
        if a.seal:
            folder=main if b=='pipe' else W
            f=folder/'pred'/(name+'.npz');q=folder/'audit'/(name+'.npz')
            with np.load(q) as z,np.load(f) as v:
                assert bool(z['audit_ok']) and str(z['sha256'])==digest(f) and float(v['max_resid'])<=1.e-5
                stamp[name]=dict(folder='main' if b=='pipe' else 'native',legal=digest(legal(*args)),
                     pred=digest(f),audit=digest(q),converged=bool(v['converged']) and bool(z['converged']))
            continue
        q=W/'audit'/(name+'.npz')
        if q.exists() and str(load(q)['sha256'])==digest(pred(*args)):
            z=load(pred(*args))
            if bool(z['converged']) or int(z['segments'])>=a.segments:continue
        jobs.append((args,'both',a.segments))
    if a.seal:
        assert len(stamp)==192
        write_json(W/'seal.json',dict(files=stamp,complete=True))
        print(len(stamp),'sealed',sum(z['converged'] for z in stamp.values()),'converged');return
    print('Native serial',len(jobs),time.ctime(),a,flush=True)
    t=time.monotonic()
    failed=0
    with ProcessPoolExecutor(max_workers=a.jobs) as exe:
        fs=[exe.submit(one,j) for j in jobs]
        for i,f in enumerate(as_completed(fs)):
            ok,msg=f.result()
            print(i+1,round(time.monotonic()-t,3),msg,flush=True)
            failed+=int(not ok)
    if failed:sys.exit(f'{failed} failures')
if __name__=='__main__':start()
