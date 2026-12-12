"""Exposed-panel mechanism audit on the 6553 eligible ternary states and matched 544 control."""
from common import *
from scipy.linalg import solve_triangular
import shutil
from inverse import _ReciprocalCoordinates
import scan,terminal,polish,realtime,roundoff
from concurrent.futures import ProcessPoolExecutor
def conditions():
    return [(target,snr,24,arm) for target in NAMES for snr in SNRS for arm in ('empty','fi','serial','async')]
def extra544():
    return [(target,snr,24,'serial') for target in NAMES for snr in SNRS]
def lazy_greedy(J,P,sigma,count):
    """Exact full D greedy. Previous-step marginals are safe upper bounds."""
    precision=P.copy()
    ids=[];gains=[];n_exact=[]
    bound=np.full(len(J),np.inf)
    for step in range(count):
        factor=cholesky(precision,lower=True,check_finite=False)
        order=np.argsort(-bound,kind='stable')
        best=-np.inf;winner=-1;tested=0
        for start in range(0,len(order)-step,128):
            sub=order[start:min(start+128,len(order)-step)]
            if bound[sub[0]]+1e-8<best:break
            A=J[sub].reshape(-1,J.shape[-1])/sigma
            W=solve_triangular(factor,A.T,lower=True,check_finite=False).T.reshape(len(sub),20,-1)
            part=W@W.transpose(0,2,1)+np.eye(20)
            vals=2*np.log(np.linalg.cholesky(part).diagonal(axis1=1,axis2=2)).sum(1)
            assert (vals<=bound[sub]+1e-7).all()
            bound[sub]=vals
            i=int(np.argmax(vals))
            if vals[i]>best:
                best=float(vals[i]);winner=int(sub[i])
            tested+=len(sub)
        ids.append(winner);gains.append(best);n_exact.append(tested)
        bound[winner]=-np.inf
        W=J[winner]/sigma
        precision+=W.T@W
    return ids,gains,n_exact

def setup(work,dest):
    dest.mkdir(exist_ok=True)
    source=read(work/'public.npz')
    model=build_model(CONFIG,source)
    s0,ds=z_to_s(*model.forward(np.zeros(216),jac=True))
    codes0,held=pattern()
    base=3**np.arange(8)
    global_ids=np.setdiff1d(np.arange(6561),held@base)
    codes=global_ids[:,None]//base%3
    gamma=hardware_loads(codes,ron=2,loss=1)
    assert len(codes)==6553
    locate=np.searchsorted(global_ids,codes0@base)
    np.testing.assert_array_equal(codes[locate],codes0)
    phy={k:source[k] for k in ('z_empty_coarse','z_empty_fine','prior','s0','axes')}
    phy.update(global_ids=global_ids,codes=codes,gamma=gamma,wave0=realwave(load(s0,ACTIVE4,gamma)[0]))
    log={}
    for name,der,prior in (('fi',_ReciprocalCoordinates(12).jacobian,np.eye(156)/.06**2),('empty',ds,source['prior'])):
        t=perf_counter()
        J=np.empty((len(codes),20,der.shape[-1]))
        for i in range(0,len(codes),128):
            J[i:i+128]=transfer_jac(s0,der,gamma[i:i+128])
        log[name+'_J_s']=perf_counter()-t
        for snr in SNRS:
            tag=f'{name}_{snr}_24'
            sigma=predict_sigma(snr,t0(24))
            # Check lazy ordering against the original complete-pool implementation.
            check=lazy_greedy(J[locate],prior,sigma,24)[0]
            np.testing.assert_array_equal(check,source[tag])
            t=perf_counter();cpu=process_time()
            ids,gains,n=lazy_greedy(J,prior,sigma,24)
            phy[tag]=np.asarray(ids)
            log[tag]=dict(seconds=perf_counter()-t,cpu_s=process_time()-cpu,
                          candidate_counts=n,gains=gains,local_indices=ids,verified_544=True)
            progress(f'{tag} / {sum(n)} exact evaluations')
        if name=='empty':
            phy['J']=J
            phy['FI']=np.einsum('kmq,kmq->kq',J,J)
        del J
    write_npz(dest/'public.npz',**{k:v for k,v in phy.items() if k not in ('FI','J')})
    write_json(dest/'design.json',log)
    return phy,source

def policy(pub,cache):
    runner=None
    def decide(public,observed,pending,raw,dwell,snr,k,arm):
        nonlocal runner
        if runner is None:runner=realtime.Incremental(pub,cache,k,snr,arm)
        ids,payload,x,var,w,m=runner.push(np.concatenate((observed,pending)),raw[-4:],dwell)
        m.update(n_candidates=len(pub['codes']),eligible=len(pub['codes'])-len(observed)-len(pending),
                 new_fullwave_solves=0,n_reserved=1)
        return ids,payload,x,var,w,m
    return decide

def collect(work):
    t=perf_counter()
    main=work/'expanded';small=work/'fast544'
    if (main/'input_receipt.json').exists():return
    full,orig=setup(work,main)
    cache=[realtime.offline(p,(24,)) for p in (full,orig)]
    small.mkdir(exist_ok=True)
    write_npz(small/'public.npz',**{k:v for k,v in orig.items() if k not in ('FI','J')})
    for root in (main,small):
        (root/'scans').mkdir(exist_ok=True)
        (root/'predictions').mkdir(exist_ok=True)
        shutil.copyfile(work/'prediction_geometry.npz',root/'prediction_geometry.npz')
    todo=[(0,s) for s in conditions()]+[(1,s) for s in extra544()]
    np.random.default_rng(712123007).shuffle(todo)
    for flag,spec in todo:
        name,snr,k,arm=spec
        pub=(full,orig)[flag]
        root=(main,small)[flag]
        path=root/'scans'/(key(*spec)+'.npz')
        if path.exists():continue
        scan.decide=policy(pub,cache[flag])
        packet=scan.single(scan.gateway(work,pub,name,snr),pub,snr,k,arm)
        write_npz(path,**packet)
    for flag,root in enumerate((main,small)):
        log=dict(utc=now(),overall_s=perf_counter()-t,n_scans=len(list((root/'scans').glob('*.npz'))),
                 precompute_cache_s=cache[flag]['wall_s'],precompute_cache_cpu_s=cache[flag]['cpu_s'],
                 freeze=hashfile(HERE/'expanded/FREEZE_ZH.md'),source=hashfile(Path(__file__)),
                 control=hashfile(HERE/'realtime.py'))
        write_json(root/'input_receipt.json',log)
        progress(log)

def verify_expanded(root):
    log=json.loads((root/'seal.json').read_text())
    for path,h in log['files'].items():
        assert hashfile(root/path)==h
    return log

def fit_panel(work,small):
    target=work/('fast544' if small else 'expanded')
    if (target/'seal.json').exists():
        verify_expanded(target)
        return
    start=perf_counter()
    todo=extra544() if small else conditions()
    np.random.default_rng(712123017).shuffle(todo)
    with ProcessPoolExecutor(max_workers=2,initializer=terminal.setup,initargs=(target,)) as pool:
        for n,r in enumerate(pool.map(terminal.fit,todo),1):
            if n%10==0:progress(f'{target.name} {n}/{len(todo)}')
    pub=read(target/'public.npz')
    model=hold=None
    (target/'continuation').mkdir(exist_ok=True)
    files={}
    for spec in todo:
        name=key(*spec)
        task=read(target/'predictions'/(name+'.npz'))
        if not json.loads(str(task['receipt']))['fit_success']:
            if model is None:
                model=build_model(CONFIG,pub)
                hold=Holdouts(CONFIG,read(target/'prediction_geometry.npz'))
            run=read(target/'scans'/(name+'.npz'))
            extra=polish.finish_one(model,pub['prior'],pub['gamma'][run['code_ids']],run['train'],run['sigma'],task,hold)
            write_npz(target/'continuation'/(name+'.npz'),**extra)
        for p in (target/'predictions'/(name+'.npz'),target/'scans'/(name+'.npz'),polish.final_path(target,name)):
            files[str(p.relative_to(target))]=hashfile(p)
    for fname in ('public.npz','prediction_geometry.npz','input_receipt.json'):
        files[fname]=hashfile(target/fname)
    write_json(target/'seal.json',dict(jobs=[key(*s) for s in todo],files=files,time=now(),wall_s=perf_counter()-start))
    roundoff.check(target,verification=verify_expanded)

if __name__=='__main__':
    work=WORK if len(sys.argv)<3 else Path(sys.argv[2])
    if sys.argv[1]=='collect':collect(work)
    elif sys.argv[1]=='fit':
        for small in (False,True):fit_panel(work,small)
