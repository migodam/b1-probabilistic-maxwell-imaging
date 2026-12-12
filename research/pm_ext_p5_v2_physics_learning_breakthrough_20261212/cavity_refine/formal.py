"""Frozen replay on legal waves only. The source arrays for H1/H2 remain absent."""
from reconstruct import *
import platform,resource

def lock():
    spec=read_json(HERE/'LOCK.json')
    assert tuple(spec['arms'])==ARMS and spec['condition']==KEY and spec['budget']==BUDGET
    assert spec['readout_reserve']==30. and spec['detail_steps']==3 and spec['common_steps_each']==6
    return spec

def load_one(i):
    with np.load(DATA/'legal.npz',allow_pickle=False) as f:
        assert list(f['objects'])==IDS
        y=f[KEY+'_raw'][i];gamma=f[KEY+'_gamma']
        for n,label in ((6,'z_empty_coarse'),(12,'z_empty_fine')):
            reference=f[label];actual=model(n)._feed
            assert np.linalg.norm(actual-reference)<1e-10*np.linalg.norm(reference)
            wave=lambda z:load(z_to_s(z)[0],ACTIVE[4],gamma)[0]
            assert rms(upper(wave(actual)-wave(reference)))<1e-6*contract()['conditions'][KEY]['thermal_sigma']
    return y,gamma

def fit(i,arm,setup,spec):
    tick=(clock(),cpu())
    y,gamma=load_one(i)
    engine=Solver(y,gamma,setup,tick)
    m,p0=engine.anchor(0. if arm=='C0' else spec['beta'])
    p=engine.solve_detail(m,p0,'C' if arm=='C0' else arm,spec['penalty'],spec['detail_steps'])
    elapsed=engine.charged()
    duration=elapsed-setup['setup_s']
    cpu_s=cpu()-tick[1]
    assert not p['trace']['late'] and p['trace']['n']==12
    chosen=[r for r in engine.trace if r['n']==12 and r['accepted']]
    assert chosen[-1] is p['trace'] and p['sse']==min(r['sse'] for r in chosen)
    assert np.max(abs(avg(p['u'])-m))<1e-9
    tag=dict(object_id=IDS[i],arm=arm)
    detail=sum(q.get('detail_qp_s',0.) for q in engine.qp)
    cost=dict(**tag,stop=engine.stop,deadline=BUDGET,anchor_s=engine.t_anchor-setup['setup_s'],
              fit_solver_s=duration,fit_solver_cpu=cpu_s,fit_s=duration+setup['fit_setup_s'],
              fit_cpu=cpu_s+setup['fit_setup_cpu'],inference_s=engine.info.get('guide_s',0.),
              neural_s=engine.info.get('guide_s',0.) if arm=='B' else 0.,
              training_s=0.,extra_polish_s=0.,detail_qp_s=detail,
              physics_s=sum(r['physics_s'] for r in engine.trace),
              qp_s=sum(q['qp_s'] for q in engine.qp),
              total_at_fit_s=elapsed,accepted_at_s=p['trace']['charged_s'],
              late_trials=sum(r['late'] for r in engine.trace),fit_states=len(engine.trace),
              fit_coarse_states=sum(r['n']==6 for r in engine.trace),fit_fine_states=sum(r['n']==12 for r in engine.trace),
              accepted_detail_steps=sum(r['accepted'] and r['stage']=='details' for r in engine.trace),
              fit_sse=p['sse'],fit_rms=p['trace']['fit_rms'],initial_fit_sse=p0['sse'],
              norm_detail=float(np.linalg.norm(p['u']-full(m))),max_fit_state=max(r['pde'] for r in engine.trace),
              max_sv=max(r['sv'] for r in engine.trace),max_coarse_kkt=max(q.get('kkt_rel',0.) for q in engine.qp),
              max_detail_kkt=max(q.get('kkt',0.) for q in engine.qp),
              max_mass_error=float(np.max(abs(avg(p['u'])-m))),load_at_end=os.getloadavg()[0])
    trials=[dict(**tag,**r) for r in engine.trace]
    qps=[dict(**tag,**r) for r in engine.qp]
    guide=dict(**tag,**engine.info)
    save_npz(OUT/f'{IDS[i]}_{arm}.npz',dict(x=m,u=p['u'],x0=engine.coarse,y=p['y'],
             y0=p0['y'],u0=p0['u'],guide=engine.guide,
             coarse_probes=np.stack([u for u in engine.materials if len(u)==216]),
             fine_probes=np.stack([u for u in engine.materials if len(u)==1728]),
             trace_json=json.dumps(as_json([trials,qps,cost,guide]),allow_nan=False)))
    print('FITTED',i,arm,engine.stop,len(chosen),round(elapsed,3),round(p['sse'],6),
          cost['max_detail_kkt'],cost['max_mass_error'],flush=True)
    return m,p['u'],p['y'],cost,trials,qps,guide

def run():
    if (OUT/'materials.json').exists():raise FileExistsError('Use a new output directory')
    start,p0=clock(),cpu()
    spec=lock()
    assert tuple(ARMS[:3])==('C','D','B')
    setup=build()
    print('SETUP',setup,flush=True)
    x=np.empty((6,NA,216));u=np.empty((6,NA,1728))
    fit_wave=np.empty((6,NA,20,4,4),complex)
    rows=[];records=[];qps=[];nets=[]
    for i,obj in enumerate(IDS):
        for arm in SCHEDULE[i]:
            j=ARMS.index(arm)
            load0=os.getloadavg()[0]
            try:
                a,b,y,r,tr,qp,nn=fit(i,arm,setup,spec)
            except Exception as error:
                write_json(OUT/'failure.json',dict(object_id=obj,arm=arm,error=repr(error),
                           elapsed=clock()-start,at_epoch_s=epoch()))
                raise
            x[i,j]=a;u[i,j]=b;fit_wave[i,j]=y
            r['load_at_start']=load0
            rows.append(r);records+=tr;qps+=qp;nets.append(nn)
    assert len(rows)==NPOINTS and np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(fit_wave).all()
    assert (x[:,:3]==x[:,:1]).all(), 'The independently recomputed means differ'
    save_npz(OUT/'materials.npz',dict(ids=IDS,arms=ARMS,x=x,u=u,fit=fit_wave,
             axes=np.stack(model(6).axes),axes_fine=np.stack(model(12).axes)))
    save_csv(HERE/'trajectory.csv',records);save_csv(HERE/'quadratics.csv',qps);save_csv(HERE/'guidance.csv',nets)
    receipt=as_json(dict(**setup,ids=IDS,arms=ARMS,lock=spec,rows=rows,complete=True,at_epoch_s=epoch(),
        python=platform.python_version(),platform=platform.platform(),scipy=scipy.__version__,numpy=np.__version__,
        torch=str(torch.__version__),machine=platform.machine(),torch_threads=torch.get_num_threads(),
        actual_fit_batch_s=clock()-start,actual_fit_batch_cpu_s=cpu()-p0))
    write_json(OUT/'materials.json',receipt)
    t,c=clock(),cpu()
    s1=np.empty((6,NA,14,14),complex);s2=np.empty((6,NA,12,12),complex)
    for i,obj in enumerate(IDS):
        for arm in reversed(SCHEDULE[i]):
            j=ARMS.index(arm)
            row=next(r for r in receipt['rows'] if r['object_id']==obj and r['arm']==arm)
            ts,cs=clock(),cpu()
            s1[i,j],s2[i,j],details=bare(u[i,j])
            row.update(bare_s=clock()-ts,bare_cpu=cpu()-cs,**details)
            print('BARE',i,arm,round(row['bare_s'],3),flush=True)
    save_npz(OUT/'bare.npz',dict(ids=IDS,arms=ARMS,s1=s1,s2=s2,
        z_h1_empty=model(12,'h1')._feed,z_h2_empty=model(12,'h2')._feed))
    receipt.update(bare_at_epoch_s=epoch(),actual_bare_batch_s=clock()-t,actual_bare_batch_cpu_s=cpu()-c,
                   max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(OUT/'bare.json',as_json(receipt))
    print('BARE SEALED',NPOINTS,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
