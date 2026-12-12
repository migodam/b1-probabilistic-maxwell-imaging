"""Matched post-exposure runs: remove feedback or use an independent nonlinear particle dictionary."""
from common import *
from particles import static_paths,evaluate_codes
import scan,terminal,polish,roundoff,shutil
from expanded_run import verify_expanded
from concurrent.futures import ProcessPoolExecutor
ARM_SET=('uniform','pathzero','p_static','p_serial','p_async')
def jobs_new():
    return [(target,snr,24,arm) for target in NAMES for snr in SNRS for arm in ARM_SET]
def collect(work):
    dst=work/'ensemble'
    if (dst/'input_receipt.json').exists():return
    start=perf_counter()
    pub=read(work/'public.npz')
    lib=read(dst/'library.npz')
    plans={str(snr):static_paths(pub,lib,snr) for snr in SNRS}
    write_json(dst/'static_paths.json',plans)
    (dst/'scans').mkdir(exist_ok=True)
    (dst/'predictions').mkdir(exist_ok=True)
    shutil.copyfile(work/'prediction_geometry.npz',dst/'prediction_geometry.npz')
    write_npz(dst/'public.npz',**{k:v for k,v in pub.items() if k not in ('FI','J')})
    todo=jobs_new()
    np.random.default_rng(712123513).shuffle(todo)
    stats=[]
    for spec in todo:
        name,snr,k,arm=spec
        path=dst/'scans'/(key(*spec)+'.npz')
        if path.exists():continue
        acquire=scan.gateway(work,pub,name,snr)
        if arm in ('uniform','p_static','pathzero'):
            if arm=='pathzero':
                # Explicitly noncausal counterfactual. Only this diagnostic can read a past path.
                with np.load(work/'scans'/(key(name,snr,k,'serial')+'.npz')) as f:
                    ids=f['code_ids']
            else:ids=np.asarray(plans[str(snr)][arm]['ids'])
            static={**pub,f'empty_{snr}_24':ids}
            pack=scan.single(acquire,static,snr,k,'empty')
        else:
            def one(p,obs,pending,raw,dwell,snr,k,mode):
                return evaluate_codes(p,lib,obs,pending,raw,dwell,snr)
            scan.decide=one
            pack=scan.single(acquire,pub,snr,k,'serial' if arm=='p_serial' else 'async')
        receipt=json.loads(pack['receipt']);receipt['arm']=arm
        pack['receipt']=json.dumps(receipt)
        stats+=json.loads(pack['decisions'])
        write_npz(path,**pack)
    report=dict(time=now(),n=len(todo),decisions=len(stats),new_fullwave_calls=0,wall_s=perf_counter()-start,
                controller=hashfile(HERE/'particles.py'),freeze=hashfile(HERE/'ensemble/FREEZE_ZH.md'),
                median_ms=np.median([r['decision_s']*1000 for r in stats]),
                over15ms=sum(r['decision_s']>=.015 for r in stats),
                library=hashfile(dst/'library.npz'),static_paths=hashfile(dst/'static_paths.json'))
    write_json(dst/'input_receipt.json',report)
    progress(report)

def fit(work):
    dst=work/'ensemble'
    if (dst/'seal.json').exists():
        verify_expanded(dst)
        roundoff.check(dst,verification=verify_expanded)
        return
    todo=jobs_new()
    np.random.default_rng(712123514).shuffle(todo)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=2,initializer=terminal.setup,initargs=(dst,)) as pool:
        for n,r in enumerate(pool.map(terminal.fit,todo),1):
            if n%10==0:progress(f'ensemble {n}/{len(todo)}')
    pub=read(dst/'public.npz')
    model=hold=None
    (dst/'continuation').mkdir(exist_ok=True)
    files={}
    for spec in todo:
        name=key(*spec)
        task=read(dst/'predictions'/(name+'.npz'))
        if not json.loads(str(task['receipt']))['fit_success']:
            if model is None:
                model=build_model(CONFIG,pub)
                hold=Holdouts(CONFIG,read(dst/'prediction_geometry.npz'))
            run=read(dst/'scans'/(name+'.npz'))
            extra=polish.finish_one(model,pub['prior'],pub['gamma'][run['code_ids']],run['train'],run['sigma'],task,hold)
            write_npz(dst/'continuation'/(name+'.npz'),**extra)
        for p in (dst/'predictions'/(name+'.npz'),dst/'scans'/(name+'.npz'),polish.final_path(dst,name)):
            files[str(p.relative_to(dst))]=hashfile(p)
    for fname in ('public.npz','prediction_geometry.npz','input_receipt.json','static_paths.json','library.json'):
        files[fname]=hashfile(dst/fname)
    write_json(dst/'seal.json',dict(jobs=[key(*s) for s in todo],files=files,time=now(),wall_s=perf_counter()-start))
    roundoff.check(dst,verification=verify_expanded)
if __name__=='__main__':
    work=WORK if len(sys.argv)<2 else Path(sys.argv[1])
    collect(work);fit(work)
