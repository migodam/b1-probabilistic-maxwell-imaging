"""Offline after both method seals and the separate opening instruction. No inverse result is loaded."""
import os,sys,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,argparse,subprocess,platform,resource,csv
from functools import lru_cache

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
clock = time.perf_counter
cpu = time.process_time
BEGIN,CPU = clock(),cpu()
HERE = Path(__file__).resolve().parent
U = HERE.parent
ROOT = U.parents[1]
H = U.parent/'port_maxwell_highres_3d_benchmark_20261211'
J = ROOT/'.artifacts'/U.name
SOURCE = J/'seam_panel'
SEALS = U/'localfield'/'evidence'
CFG = json.loads((HERE/'freeze.json').read_text())
SGT = timezone(timedelta(hours=8))


def stamp():
    return datetime.now(SGT).isoformat(timespec='seconds')


def gates():
    """Read completion flags only. No prediction, score or inverse volume is opened."""
    checks = {}
    for key in ('seal.json','parent_seal.json'):
        flag = SEALS/key
        if not flag.is_file() or json.loads(flag.read_text()).get('complete') is not True:
            raise RuntimeError(f'Waiting for complete {key}')
        checks[key] = dict(complete=True,modified_SGT=datetime.fromtimestamp(flag.stat().st_mtime,SGT).isoformat())
    return checks


def system_ok():
    pressure = int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True))
    return pressure==1 and os.getloadavg()[0]<15


class Pace:
    def __init__(self):
        self.slept = self.waited = 0.
        self.events = 0
        self.last = -1.

    def __call__(self):
        begin = clock()
        while True:
            due = (cpu()-CPU)/CFG['cpu_fraction'] - (clock()-BEGIN)
            if due<.02:
                break
            time.sleep(min(due,2.))
        self.slept += clock()-begin
        if clock()-self.last<1.:
            return
        check = clock()
        while not system_ok():
            self.events += 1
            torch.mps.empty_cache()
            time.sleep(15)
        self.last = clock()
        self.waited += clock()-check


def setup():
    global torch,scipy,np,contract,HybridMPSFixture,N
    while not system_ok():
        time.sleep(15)
    import numpy as np
    import torch
    import scipy
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS is required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path[:0] = [str(HERE),str(H),str(U/'data')]
    import contract
    from strong_mps import HybridMPSFixture
    import numerics as N
    assert np.array_equal(N.A,contract.ACTIVE)
    assert tuple(contract.FREQUENCIES)==(2.4,3.,3.6,4.2,4.6)


@lru_cache(maxsize=5)
def fixture(f):
    return HybridMPSFixture(24,f,fine=True,held=True,fft_workers=1)


def solve_field(x,index,gamma,ids,tag,ledger,pace,need_basis=True):
    """No inherited field between candidates. Each solve audits all 18 open RHS."""
    pace()
    t0,c0 = clock(),cpu()
    f = contract.FREQUENCIES[index]
    op = fixture(f)
    setup_s = clock()-t0
    old = dict(op.ledger)
    s,_,memo,maximum = op.evaluate(x)
    audit = op.last_audit
    residuals = np.array(audit['per_rhs_original_residuals'])
    assert residuals.shape==(18,) and np.isfinite(residuals).all() and np.isfinite(s).all()
    if not (residuals.min()>=0 and maximum==residuals.max() and maximum<=CFG['rhs_limit']):
        raise ArithmeticError('Failed the per-RHS original equation audit')
    fit = N.upper(contract.coded(s[:16,:16],gamma))
    T = None
    if need_basis:
        T = np.asarray(memo['fields'].reshape(18,3,-1)[:,:,ids],dtype=np.complex128,order='C')
    del memo
    changes = {k:float(v-old.get(k,0)) for k,v in op.ledger.items() if k!='mps_driver_bytes_sampled'}
    ledger.append(dict(tag=tag,ghz=f,wall_s=clock()-t0,cpu_s=cpu()-c0,setup_s=setup_s,
                       residuals=residuals.tolist(),maximum=float(maximum),ledger=changes))
    return dict(S=s.copy(),T=T,factor=op.port_factor*op.alpha,fit=fit)


def solve_band(x,gammas,ids,tag,ledger,pace):
    fields = [solve_field(x,j,gammas[j],ids,tag,ledger,pace) for j in range(4)]
    return dict(fields=fields,S=np.stack([q['S'] for q in fields]),fit=np.concatenate([q['fit'] for q in fields]))


def impedance_set(state,d):
    return np.stack([N.directional_impedance(q['T'],q['factor'],d) for q in state['fields']])


def band_jac(state,gammas,pace):
    columns,checks = [],[]
    for j,q in enumerate(state['fields']):
        pace()
        z = N.tangent_columns(q['S'],gammas[j],q['T'],q['factor'])
        v = np.cos(.618*np.arange(z.shape[1]))
        dZ = N.directional_impedance(q['T'],q['factor'],v)
        direct = N.terminal_direction(q['S'],gammas[j],dZ,held=False)
        checks.append(float(np.linalg.norm(z@v-direct)/np.linalg.norm(direct)))
        columns.append(z)
    assert max(checks)<1.e-10
    return np.vstack(columns),checks


def timing(start,pace):
    t,c,p,w = start
    return dict(wall_s=clock()-t,cpu_s=cpu()-c,pace_s=pace.slept-p,pressure_s=pace.waited-w,
                active_s=clock()-t-(pace.slept-p)-(pace.waited-w))


def fit_case(name,codes,out,pace):
    file = out/'fit'/(name+'.npz')
    receipt = out/'fit'/(name+'.json')
    if receipt.is_file() and file.is_file():
        assert json.loads(receipt.read_text())['complete']
        return
    start = clock(),cpu(),pace.slept,pace.waited
    # Only this explicit whitelist is decoded before the supplementary fit seal.
    gates()
    with np.load(SOURCE/'vault'/(name+'.npz'),allow_pickle=False) as z:
        x0 = z['cf_x_fine'].ravel()
        truth = z['x_fine'].ravel()
        roi = z['roi_mask'].ravel()
        assert np.array_equal((truth!=x0),roi) and np.array_equal(truth-x0,z['delta_x'].ravel())
        tol = z['tolerance']
        y = N.upper(z['coded_clean'])
        y0 = N.upper(z['cf_coded_clean'])
    ids = np.flatnonzero((~roi)&(x0>=CFG['min_x'])&(x0<=CFG['max_x'])&
                         (truth>=CFG['min_x'])&(truth<=CFG['max_x']))
    assert np.array_equal(x0[ids],truth[ids]) and len(ids)>0
    assert len(y)==len(y0)==960
    del truth
    gammas = [contract.load_states(codes,f,tol) for f in contract.FIT_FREQS]
    ledger,steps,trial_x,trial_fit,trajectory = [],[],[],[],[x0.copy()]
    initial = solve_band(x0,gammas,ids,'initial',ledger,pace)
    replay = float(np.linalg.norm(initial['fit']-y0))
    state = initial
    x,observed = x0.copy(),y0.copy()
    stop = 'three_updates'
    bound = CFG['radius']
    for k in range(CFG['gn_limit']):
        t0 = clock(),cpu(),pace.slept,pace.waited
        residual = y-observed
        old = float(np.linalg.norm(residual))
        jac,checks = band_jac(state,gammas,pace)
        R = N.real_rows(residual)
        correction = x[ids]-x0[ids]
        d,qp = N.solve_step(N.real_rows(jac),R,-bound-correction,bound-correction,
                            CFG['lambda_relative'],pace)
        if k==0:
            linear_first = y0+jac@d
            full_d = d.copy()
        step = dict(step=k+1,pre=old,qp=qp,checks=checks,calculation=timing(t0,pace),trials=[])
        steps.append(step)
        accepted = False
        for alpha in CFG['tries']:
            proposed = x.copy()
            proposed[ids] = np.clip(x[ids]+alpha*d,x0[ids]-bound,x0[ids]+bound)
            assert np.array_equal(proposed[roi],x0[roi])
            assert np.max(np.abs(proposed-x0))<=bound+1.e-14
            assert proposed.min()>=0 and proposed.max()<=5.5
            tag = f'gn{k+1}_{alpha:g}'
            candidate = solve_band(proposed,gammas,ids,tag,ledger,pace)
            err = float(np.linalg.norm(y-candidate['fit']))
            accepted = err<old
            linear = observed+jac@(proposed[ids]-x[ids])
            step['trials'].append(dict(tag=tag,alpha=alpha,linear_norm=float(np.linalg.norm(y-linear)),
                                       actual_norm=err,defect=float(np.linalg.norm(candidate['fit']-linear)),
                                       accepted=accepted))
            trial_x.append(proposed.copy())
            trial_fit.append(candidate['fit'].copy())
            if k==0 and alpha==1:
                S_first = candidate['S'].copy()
            if accepted:
                x,state,observed = proposed,candidate,candidate['fit']
                trajectory.append(x.copy())
                break
            del candidate
        del jac
        if not accepted:
            stop = 'no_strict_fit_descent'
            break
    d_final = x[ids]-x0[ids]
    dz1 = impedance_set(initial,full_d)
    dzf = impedance_set(initial,d_final)
    assert np.all(x0[roi]==x[roi]) and np.array_equal(x0!=x, np.isin(np.arange(x.size),ids[d_final!=0]))
    assert len(trajectory)<=4 and float(np.linalg.norm(y-observed))<=float(np.linalg.norm(y-y0))
    contract.write_npz(file,free=ids,trajectory=np.stack(trajectory),trials=np.stack(trial_x),
                       trial_fit=np.stack(trial_fit),initial_s=initial['S'],first_s=S_first,final_s=state['S'],
                       dz_first=dz1,dz_final=dzf,full_d=full_d,linear_first=linear_first,
                       initial_replay=initial['fit'],actual_final=observed)
    result = dict(complete=True,material=name,phase='fit',variables=int(len(ids)),ledger=ledger,steps=steps,
                  replay_error=replay,stop=stop,accepted=len(trajectory)-1,
                  base_norm=float(np.linalg.norm(y-y0)),final_norm=float(np.linalg.norm(y-observed)),
                  radius=float(np.max(np.abs(d_final))),bound_hits=int(np.sum(np.abs(d_final)>=bound-1.e-8)),
                  change_norm=float(np.linalg.norm(d_final)),closed_SGT=stamp(),time=timing(start,pace))
    contract.write_json(receipt,result)
    print(stamp(),name,'fit closed',result['accepted'],stop,flush=True)


def lock_fits(out):
    items = []
    for name in CFG['cases']:
        receipt = json.loads((out/'fit'/(name+'.json')).read_text())
        assert receipt['complete'] and receipt['material']==name
        with np.load(out/'fit'/(name+'.npz'),allow_pickle=False) as d:
            seq = d['trajectory']
            assert len(seq)==1+receipt['accepted']
            assert np.max(np.abs(seq-seq[0]))<=CFG['radius']+1.e-14
            assert len(d['trial_fit'])==sum(len(q['trials']) for q in receipt['steps'])
        current = receipt['base_norm']
        for step in receipt['steps']:
            assert step['pre']==current
            for trial in step['trials']:
                assert trial['accepted']==(trial['actual_norm']<current)
                if trial['accepted']:
                    assert trial is step['trials'][-1]
                    current = trial['actual_norm']
        assert current==receipt['final_norm']
        items.append(dict(material=name,closed_SGT=receipt['closed_SGT'],accepted=receipt['accepted']))
    assert len(items)==6
    path = out/'fit_seal.json'
    if path.is_file():
        assert json.loads(path.read_text())['items']==items
    else:
        contract.write_json(path,dict(complete=True,items=items,closed_SGT=stamp()))


def delta_readout(S,gamma,dz):
    waves = [N.terminal_direction(S[j],gamma[j],dz[j]) for j in range(4)]
    return np.concatenate([w[0] for w in waves]),np.concatenate([w[1] for w in waves])


def hidden_case(name,codes,out,pace):
    file = out/'waves'/(name+'.npz')
    receipt = out/'waves'/(name+'.json')
    if receipt.is_file() and file.is_file():
        assert json.loads(receipt.read_text())['complete']
        return
    start = clock(),cpu(),pace.slept,pace.waited
    gates()
    seal = json.loads((out/'fit_seal.json').read_text())
    assert seal['complete'] and [i['material'] for i in seal['items']]==CFG['cases']
    with np.load(SOURCE/'vault'/(name+'.npz'),allow_pickle=False) as z:
        tol = z['tolerance']
        sigmas = {}
        for db in CFG['snr']:
            sigma = contract.acquisition_times(db)['coded']['thermal_sigma']
            assert float(z[f'h1_sigma_{db}'])==float(z[f'h2_sigma_{db}'])==sigma
            sigmas[str(db)] = float(sigma)
        base,target = {},{}
        for channel,key in [('fit','coded'),('h1','h1'),('h2','h2')]:
            pack = (lambda a:a.reshape(-1)) if key=='h1' else N.upper
            base[channel] = pack(z['cf_'+key+'_clean'])
            target[channel] = pack(z[key+'_clean'])
            assert np.array_equal(target[channel]-base[channel],pack(z['delta_'+key]))
    gamma = [contract.load_states(codes,f,tol) for f in contract.FREQUENCIES]
    with np.load(out/'fit'/(name+'.npz'),allow_pickle=False) as f:
        info = dict(f)
    x0,first,final = info['trajectory'][0],info['trials'][0],info['trajectory'][-1]
    ids = info['free']
    same = np.array_equal(final,x0)
    hlog = []
    b = solve_field(x0,4,gamma[4],ids,'base_h2',hlog,pace)
    a = solve_field(first,4,gamma[4],ids,'first_h2',hlog,pace,False)
    if same:
        c = b
    elif np.array_equal(final,first):
        c = a
    else:
        c = solve_field(final,4,gamma[4],ids,'final_h2',hlog,pace,False)
    def read_h1(states):
        return np.concatenate([contract.held_probe_response(s,gamma[j]).ravel() for j,s in enumerate(states)])
    def linear_wave(dz,d):
        df,dh = delta_readout(info['initial_s'],gamma,dz)
        dz2 = N.directional_impedance(b['T'],b['factor'],d)
        dband = N.terminal_direction(b['S'],gamma[4],dz2,held=False)
        return dict(fit=base['fit']+df,h1=base['h1']+dh,h2=base['h2']+dband)
    stages = dict(base=base,
                  linear=linear_wave(info['dz_first'],info['full_d']),
                  first=dict(fit=info['trial_fit'][0],h1=read_h1(info['first_s']),h2=a['fit']),
                  linear_final=linear_wave(info['dz_final'],(final-x0)[ids]),
                  final=base if same else dict(fit=info['actual_final'],h1=read_h1(info['final_s']),h2=c['fit']))
    assert list(stages)==CFG['stages']
    assert np.allclose(stages['linear']['fit'],info['linear_first'],atol=1.e-12,rtol=1.e-11)
    waves = {stage+'_'+key:value for stage,group in stages.items() for key,value in group.items()}
    waves.update({'target_'+key:value for key,value in target.items()})
    replay = dict(fit=info['initial_replay'],h1=read_h1(info['initial_s']),h2=b['fit'])
    waves.update({'replay_'+key:value for key,value in replay.items()})
    assert all(np.isfinite(value).all() for value in waves.values())
    for key,size in CFG['keys'].items():
        assert all(group[key].size==size for group in [*stages.values(),target,replay])
    contract.write_npz(file,**waves)
    contract.write_json(receipt,dict(complete=True,material=name,phase='held',ledger=hlog,
                       sigmas=sigmas,closed_SGT=stamp(),time=timing(start,pace)))
    print(stamp(),name,'offline waves closed',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=J/'seam_audit')
    parser.add_argument('--released-at',required=True,help='SGT timestamp of explicit post-seal opening instruction')
    args = parser.parse_args()
    authorization = datetime.fromisoformat(args.released_at)
    if not __debug__ or sys.platform!='darwin':
        raise RuntimeError('Use assertions and the original MPS environment')
    checks = gates()
    assert datetime.fromisoformat(CFG['frozen_SGT'])<=authorization<=datetime.now(SGT)
    os.setpriority(os.PRIO_PROCESS,0,19)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    dest=out/f'run_{len(list(out.glob("run_*.json"))):02d}.json'
    run=dict(begin_SGT=stamp(),approved_SGT=args.released_at,main_seals=checks,complete=False,
             nice=os.getpriority(os.PRIO_PROCESS,0),cpu_fraction=CFG['cpu_fraction'])
    pace=Pace()
    try:
        setup()
        run.update(hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                   os=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),
                   numpy=np.__version__,scipy=scipy.__version__,threads=torch.get_num_threads(),fft_workers=1)
        contract.write_json(dest,run)
        with np.load(ROOT/'.artifacts'/H.name/'legal'/'design.npz',allow_pickle=False) as d:
            codes=d['codes']
            assert codes.shape==(24,12)
        for name in CFG['cases']:
            pace()
            fit_case(name,codes,out,pace)
        lock_fits(out)
        print(stamp(),'all six fit trajectories sealed',flush=True)
        for name in CFG['cases']:
            pace()
            hidden_case(name,codes,out,pace)
        pace()
        run['complete']=True
    except BaseException as e:
        run.update(error=type(e).__name__)
        raise
    finally:
        run.update(wall_s=clock()-BEGIN,cpu_s=cpu()-CPU,paced_s=pace.slept,
                   pressure_s=pace.waited,pressure_events=pace.events,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   end_SGT=stamp())
        tmp=dest.with_suffix('.part')
        tmp.write_text(json.dumps(run,indent=2,allow_nan=False)+'\n')
        tmp.replace(dest)
        print(stamp(),'offline run closed',run['complete'],round(run['wall_s'],2),flush=True)


if __name__=='__main__':
    main()
