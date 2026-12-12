"""Blind, resumable terminal solves and verification, independent of controller timing."""
from study import *
import argparse,json,time,hashlib,traceback,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache

@lru_cache(None)
def held():
    with np.load(SOURCE/'legal/design.npz') as z:return z['codes']

def inputs(args):
    with np.load(legal(*args)) as z:
        return z['codes'],z['y'],z['sigma'],held()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def payload(args):
    h=hashlib.sha256()
    for a in inputs(args):h.update(a.tobytes(order='C'))
    return h.digest()

def unique():
    seen={}; out={}
    for args in sessions():
        h=payload(args)
        out[args]=seen.setdefault(h,args)
    return out

def single(job):
    args,mode,segments=job
    from converge import fit,audit
    k=key(*args); p=pred(*args)
    try:
        q=W/'audit'/(k+'.npz')
        start=time.monotonic()
        if mode=='solve':
            z=load(p) if p.exists() else None
            while (z is None or (not z['converged'] and int(z['segments'])<segments)):
                old=z
                z=fit(*inputs(args),resume=old,max_trials=100)
                write_npz(p,**z)
                if old is not None and z['objective']>=old['objective']*(1.-2e-10):break
            msg=f"{z['stop']} f={z['objective']:.6g} n={z['nfev']} kkt={z['kkt']:.2g} step={z['model_step']:.2g} drop={z['model_drop_bound']:.2g} cpu={z['cpu_s']:.2f}"
        else:
            assert mode=='audit'
            z=audit(*inputs(args),load(p))
            write_npz(q,sha256=digest(p),**z)
            msg=f"audit={z['audit_ok']} conv={z['converged']} obj={z['objective_rel']:.2g} kkt={z['kkt']:.2g} cpu={z['cpu_s']:.2f}"
        return (True,f"{k} {msg} {time.monotonic()-start:.2f}s")
    except Exception:
        return False,k+' '+traceback.format_exc()

def seal():
    status=[]; files={}; source={}
    for args,main in unique().items():
        k=key(*args); owner=key(*main)
        p=pred(*main)
        a=W/'audit'/(owner+'.npz')
        sha=digest(p)
        with np.load(a) as z,np.load(p) as v:
            assert str(z['sha256'])==sha and bool(z['audit_ok']) and float(v['max_resid'])<=1e-5,k
            status.append(bool(z['converged']) and bool(v['converged']))
        if args!=main:
            import shutil
            assert all(np.array_equal(i,j) for i,j in zip(inputs(args),inputs(main)))
            shutil.copyfile(p,pred(*args))
            shutil.copyfile(a,W/'audit'/(k+'.npz'))
        source[k]=owner
        files[k]=dict(pred=sha,legal=digest(legal(*args)),audit=digest(a))
    assert len(status)==576
    info=dict(complete=True,num=len(files),converged=int(sum(status)),source=source,files=files)
    write_json(W/'seal.json',info)
    print('Sealed',len(status),'converged',sum(status),'unique',len(set(source.values())))
def verify():
    info=json.loads((W/'seal.json').read_text())
    assert info['complete'] and info['num']==len(list(sessions()))
    for args in sessions():
        k=key(*args)
        for folder,sha in info['files'][k].items():
            assert sha==digest(W/folder/(k+'.npz')),k
    return info

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['solve','audit','seal','verify'])
    p.add_argument('--jobs',type=int,default=4);p.add_argument('--segments',type=int,default=2)
    p.add_argument('--match',default='')
    a=p.parse_args()
    if a.mode=='seal':return seal()
    if a.mode=='verify':return verify()
    if (W/'seal.json').exists():raise RuntimeError("sealed")
    start=time.monotonic()
    jobs=[]
    for args,canonical in unique().items():
        if args!=canonical or a.match not in key(*args):continue
        k=key(*args); path=pred(*args)
        if a.mode=='solve':
            if path.exists():
                with np.load(path) as d:
                    if d['converged'] or int(d['segments'])>=a.segments:continue
        else:
            q=W/'audit'/(k+'.npz')
            if q.exists() and str(load(q)['sha256'])==digest(path):continue
        jobs.append((args,a.mode,a.segments))
    print('start',a.mode,len(jobs),'workers',a.jobs,time.ctime(),flush=True)
    issues=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as exe:
        fs=[exe.submit(single,j) for j in jobs]
        for i,f in enumerate(as_completed(fs)):
            ok,msg=f.result()
            print(i+1,round(time.monotonic()-start,2),msg,flush=True)
            if not ok:issues.append(msg)
    if issues:sys.exit(f"{len(issues)} failed")
if __name__=='__main__':main()
