"""Official fit. Only contract.json and legal.npz are read. Confirmations are independent cold starts."""
from response import *

def solve_one(i,arm,setup,choice):
    t,c=clock(),cpu()
    y,gamma=load_one(i)
    engine=Response(y,gamma,setup,(t,c))
    m0,p0=engine.anchor(beta=0.)
    source,tau,theta=choice
    final=engine.polish(m0,p0,source,tau,theta)
    x=engine.mean
    ready=engine.charged()
    duration=ready-setup['setup_s']
    process=cpu()-c
    assert np.max(abs(avg(final['u'])-x))<1.e-9 and violation(final['u'],m0)<1e-9
    assert np.array_equal(m0>=THRESHOLD,x>=THRESHOLD)
    accepted=[q for q in engine.trace if q['n']==12 and q['accepted']]
    assert accepted[-1] is final['trace'] and not final['trace']['late']
    assert min(q['sse'] for q in accepted)==final['sse']
    assert abs(final['sse']-final['trace']['sse'])<1.e-9
    tag=dict(object_id=IDS[i],arm=arm)
    trials=[dict(**tag,**q) for q in engine.trace]
    qps=[dict(**tag,**q) for q in engine.qp]
    info=dict(**tag,**engine.info)
    delta=float(np.linalg.norm(final['u']-p0['u']))
    reason=engine.stop
    duration_guide=engine.info['guide_s']
    after=max(0.,ready-engine.t_anchor-duration_guide)
    manifest=dict(**tag,source=source,tau=('fixed' if tau is None else tau),theta=theta,
            stop=reason,selected_s=final['trace']['charged_s'],raw_initial_sse=p0['sse'],
            original_sse=final['sse'],original_rms=final['trace']['fit_rms'],
            from_c0_norm=delta,mean_change=float(np.linalg.norm(x-m0)),within_change=float(np.linalg.norm(final['u']-full(x))),
            training_s=0.,extra_polish_s=0.,guide_s=duration_guide,neural_s=engine.info.get('neural_s',0.),
            filter_s=engine.info.get('filter_s',0.),detail_s=after if arm!='C0' else 0.,
            anchor_s=engine.t_anchor-setup['setup_s'],fit_solver_s=duration,fit_solver_cpu=process,
            cost_at_close=ready,fit_s=duration+setup['fit_setup_s'],fit_cpu=process+setup['fit_setup_cpu'],
            physics_s=sum(q['physics_s'] for q in trials),qp_s=sum(q['qp_s'] for q in qps),
            detail_qp_s=sum(q.get('detail_qp_s',0.) for q in qps),
            probes=len(trials),coarse_probes=sum(q['n']==6 for q in trials),fine_probes=sum(q['n']==12 for q in trials),
            late_trials=sum(q['late'] for q in trials),accepted_detail=sum(q['stage']=='details' and q['accepted'] for q in trials),
            detail_attempts=sum(q['stage']=='details' for q in trials),
            detail_rejected=sum(q['stage']=='details' and not q['accepted'] for q in trials),
            kkt_mean=max(q.get('kkt_rel',0.) for q in qps),kkt_detail=max(q.get('kkt',0.) for q in qps),
            mean_error=float(np.max(abs(avg(final['u'])-x))),interval_error=violation(final['u'],m0),
            max_vie=max(q['pde'] for q in trials),max_sv=max(q['sv'] for q in trials),load_end=os.getloadavg()[0])
    save_npz(OUTPUT/f'{IDS[i]}_{arm}.npz',dict(x=x,x0=engine.coarse,m0=m0,u=final['u'],u0=p0['u'],
       y=final['y'],y0=p0['y'],guide=engine.guide,raw_guide=engine.raw,
       probes6=np.stack([u for u in engine.materials if len(u)==216]),
       probes12=np.stack([u for u in engine.materials if len(u)==1728]),
       trace_json=json.dumps(as_json([trials,qps,manifest,info]),allow_nan=False)))
    print('FITTED',i,arm,reason,manifest['accepted_detail'],round(ready,3),
          round(manifest['original_sse'],6),round(delta,6),flush=True)
    return x,m0,final['u'],final['y'],manifest,trials,qps,info

def run():
    if (OUTPUT/'materials.json').exists():raise FileExistsError('Already sealed')
    t0,c0=clock(),cpu()
    freeze=spec()
    arms=freeze['arms'];schedule=freeze['schedule'];choices=freeze['policy']
    n=len(arms);count=n*len(IDS)
    assert len(schedule)==6 and all(sorted(s)==sorted(arms) for s in schedule)
    assert 'C0' in arms and 'F' in arms and choices['F']==['F',None,1.]
    assert freeze['reserve']==30. and freeze['common_steps_each']==6 and freeze['threshold']==THRESHOLD
    setup=build()
    print('SETUP',setup,flush=True)
    x=np.empty((6,n,216))
    m=np.empty_like(x)
    u=np.empty((6,n,1728));fit=np.empty((6,n,20,4,4),complex)
    rows=[];trace=[];qps=[];info=[]
    for i,obj in enumerate(IDS):
        for arm in schedule[i]:
            j=arms.index(arm)
            load0=os.getloadavg()[0]
            try:
                a,b,d,e,record,states,local,guide=solve_one(i,arm,setup,choices[arm])
            except Exception as ex:
                write_json(OUTPUT/'failure.json',dict(object_id=obj,arm=arm,error=repr(ex),at_epoch_s=epoch(),elapsed_s=clock()-t0))
                raise
            x[i,j]=a;m[i,j]=b;u[i,j]=d;fit[i,j]=e
            record['load_start']=load0
            rows.append(record);trace+=states;qps+=local;info.append(guide)
        assert np.array_equal(m[i],np.broadcast_to(m[i,0],m[i].shape))
    assert len(rows)==count and all(np.isfinite(k).all() for k in (x,m,u,fit))
    save_npz(OUTPUT/'materials.npz',dict(ids=IDS,arms=arms,x=x,m0=m,u=u,fit=fit,
             axes=np.stack(model(6).axes),axes_fine=np.stack(model(12).axes)))
    save_csv(BASE/'trajectory.csv',trace);save_csv(BASE/'quadratics.csv',qps);save_csv(BASE/'guidance.csv',info)
    receipt=as_json(dict(**setup,lock=freeze,ids=IDS,arms=arms,schedule=schedule,rows=rows,
            complete=True,at_epoch_s=epoch(),batch_fit_s=clock()-t0,batch_fit_cpu=cpu()-c0,
            python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            torch=str(torch.__version__),machine=platform.machine(),threads=torch.get_num_threads()))
    write_json(OUTPUT/'materials.json',receipt)
    print('MATERIALS SEALED',count,flush=True)
    tick,p=clock(),cpu()
    s1=np.empty((6,n,14,14),complex);s2=np.empty((6,n,12,12),complex)
    for i,obj in enumerate(IDS):
        for arm in reversed(schedule[i]):
            j=arms.index(arm)
            row=next(k for k in receipt['rows'] if k['object_id']==obj and k['arm']==arm)
            t,c=clock(),cpu()
            s1[i,j],s2[i,j],d=bare(u[i,j])
            row.update(bare_s=clock()-t,bare_cpu=cpu()-c,**d)
            print('BARE',i,arm,round(row['bare_s'],3),flush=True)
    save_npz(OUTPUT/'bare.npz',dict(ids=IDS,arms=arms,s1=s1,s2=s2,
         z_h1_empty=model(12,'h1')._feed,z_h2_empty=model(12,'h2')._feed))
    receipt.update(bare_at_epoch_s=epoch(),batch_bare_s=clock()-tick,batch_bare_cpu=cpu()-p,
                   max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(OUTPUT/'bare.json',receipt)
    print('BARE SEALED',count,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
