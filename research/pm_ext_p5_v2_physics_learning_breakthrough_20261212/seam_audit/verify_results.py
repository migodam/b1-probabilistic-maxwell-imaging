"""Post-hoc replication only. Cold full-field endpoint replay plus independent load and norm checks."""
import os,time,json,sys,csv,resource,math
import run as op


def direct(s,gamma):
    """Full 16 by 16 incident equation. No call to the fitting load-transfer code."""
    active = [0,4,8,12]
    passive = [i for i in range(16) if i not in active]
    system = np.broadcast_to(np.eye(16,dtype=complex),(len(gamma),16,16)).copy()
    system[:,passive,:] -= gamma[:,:,None]*s[passive,:16]
    rhs = np.broadcast_to(np.eye(16)[:,active],(len(gamma),16,4))
    incident = np.linalg.solve(system,rhs)
    i,j = np.triu_indices(4)
    return (s[active,:16]@incident)[:,i,j].reshape(-1),(s[16:,:16]@incident).reshape(-1)


def direct_all(states,gamma):
    pairs=[direct(s,g) for s,g in zip(states,gamma)]
    out=dict(fit=np.concatenate([p[0] for p in pairs[:4]]),h1=np.concatenate([p[1] for p in pairs[:4]]))
    if len(states)==5:
        out['h2']=pairs[-1][0]
    return out


def test_distances(name,signals,rows):
    checked=0
    worst=0.
    for q in rows:
        if q['material']!=name:
            continue
        pieces={'fit':['fit'],'h1':['h1'],'h2':['h2'],'held':['h1','h2'],'joint':['fit','h1','h2']}[q['channel']]
        db=int(q['db'])
        std=op.contract.acquisition_times(db)['coded']['thermal_sigma']
        assert float(q['sigma'])==std
        v=np.concatenate([signals[q['stage']+'_'+key]-signals['target_'+key] for key in pieces])
        real=np.r_[v.real,v.imag]/std
        distance=float(np.sqrt(np.sum(real**2)))
        rms=float(np.sqrt(np.mean(real**2)))
        arg=distance/(2.*np.sqrt(2.))
        # erfcx retains logarithmic probabilities even if a probability underflows.
        log10=float((np.log(.5*erfcx(arg))-arg**2)/np.log(10.))
        for key,ref in [('D',distance),('rms_sigma',rms),('log10_bayes',log10),('bayes',.5*math.erfc(arg))]:
            item=abs(float(q[key])-ref)/max(1.,abs(ref))
            assert item<1.e-10
            worst=max(worst,item)
        checked+=1
    assert checked==50
    return worst


def replay(name,gammas,states,pairs,pace):
    cold=[]
    for i,f in enumerate(op.contract.FREQUENCIES):
        pace()
        t0,c0=op.clock(),op.cpu()
        device=op.fixture(f)
        before=dict(device.ledger)
        value,_,memo,maximum=device.evaluate(states['trajectory'][-1])
        del memo
        e=device.last_audit['per_rhs_original_residuals']
        assert len(e)==18 and 0<=min(e) and max(e)==maximum<=op.CFG['rhs_limit']
        cold.append(value.copy())
        pairs.append(dict(material=name,frequency=f,seconds=op.clock()-t0,cpu_s=op.cpu()-c0,
                          maximum=maximum,residuals=e,audit_rhs=int(device.ledger['mps_cpu_c128_audit_rhs']-before.get('mps_cpu_c128_audit_rhs',0))))
    return direct_all(cold,gammas)


def main():
    global np,erfcx
    if not __debug__ or sys.platform!='darwin':
        raise RuntimeError('Replay uses assertions and Apple MPS')
    checks=op.gates()
    assert json.loads((op.SEALS/'witness_seal.json').read_text())['complete']
    root=op.J/'seam_audit'
    assert json.loads((root/'fit_seal.json').read_text())['complete']
    run=json.loads(sorted(root.glob('run_*.json'))[-1].read_text())
    assert run['complete'] and run['approved_SGT']
    os.setpriority(os.PRIO_PROCESS,0,19)
    pace=op.Pace()
    op.setup()
    import numpy as np
    from scipy.special import erfcx
    with np.load(op.ROOT/'.artifacts'/op.H.name/'legal/design.npz',allow_pickle=False) as d:
        codes=d['codes']
    with (op.HERE/'distances.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==300
    stats,pairs=[],[]
    for name in op.CFG['cases']:
        pace()
        with np.load(root/'fit'/(name+'.npz'),allow_pickle=False) as d:
            states=dict(d)
        with np.load(root/'waves'/(name+'.npz'),allow_pickle=False) as d:
            signals=dict(d)
        with np.load(op.SOURCE/'vault'/(name+'.npz'),allow_pickle=False) as d:
            x0,x1=d['cf_x_fine'].ravel(),d['x_fine'].ravel()
            roi=d['roi_mask'].ravel()
            g=[op.contract.load_states(codes,f,d['tolerance']) for f in op.contract.FREQUENCIES]
            true=direct_all(d['fine_s'],g)
            base=direct_all(d['cf_fine_s'],g)
        free=(x0==x1)&(~roi)&(x0>=.4)&(x0<=5.1)&(x1>=.4)&(x1<=5.1)
        assert np.array_equal(states['free'],np.flatnonzero(free))
        assert np.array_equal(states['trajectory'][0],x0)
        for key in ('trials','trajectory'):
            differences=states[key]-x0
            assert np.max(np.abs(differences))<=.3+1.e-14
            assert not np.any(differences[:,~free])
        assert np.array_equal(roi,x1!=x0)
        readback=0.
        for phase,data in [('target',true),('base',base),('first',direct_all(states['first_s'],g)),
                           ('final',direct_all(states['final_s'],g))]:
            for channel,val in data.items():
                readback=max(readback,float(np.max(np.abs(val-signals[phase+'_'+channel]))))
        assert readback<1.e-11
        worst=test_distances(name,signals,rows)
        cold=replay(name,g,states,pairs,pace)
        delta=np.concatenate([cold[key]-signals['final_'+key] for key in ('fit','h1','h2')])
        stats.append(dict(material=name,direct_max=readback,score_error=worst,
                          replay_max_abs=float(np.max(np.abs(delta))),
                          replay_D80=float(np.linalg.norm(delta)/op.contract.acquisition_times(80)['coded']['thermal_sigma'])))
        print(op.stamp(),name,'verified',flush=True)
    assert len(pairs)==30
    pace()
    result=dict(complete=True,method_flags=checks,clock_end=op.stamp(),wall_s=op.clock()-op.BEGIN,cpu_s=op.cpu()-op.CPU,
                paced_s=pace.slept,pressure_s=pace.waited,pressure_events=pace.events,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,score_count=len(rows),
                state_count=len(pairs),rhs=sum(len(p['residuals']) for p in pairs),
                worst_residual=max(p['maximum'] for p in pairs),direct_max=max(x['direct_max'] for x in stats),
                score_error=max(x['score_error'] for x in stats),replay_max_abs=max(x['replay_max_abs'] for x in stats),
                replay_D80=max(x['replay_D80'] for x in stats),cases=stats)
    op.contract.write_json(root/'replication.json',dict(**result,states=pairs))
    op.contract.write_json(op.HERE/'replication_summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','method_flags')},indent=2))


if __name__=='__main__':
    main()
