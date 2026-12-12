"""Wave and bound checks without any truth or measured held values."""
from pathlib import Path
import sys,time,os,csv,json,zipfile
from datetime import datetime,timezone
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from ports import *
E7=D/'evidence'
Y=J/D.name
P=Y/'parent_gpu'
MTH='pm_one_stage'
def read(p):return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()
def jobs(lock):
    assert lock['arms']==dict(old=['A','C','X','V','RAW','CAL'],moment=['A','C','X','V'],stress=['A'])
    for group,arms in lock['arms'].items():
        for i in range(5 if group=='stress' else 6):
            name=TARGETS[i] if group=='old' else ('ood%04d'%i if group=='stress' else 'moment%02d'%i)
            for snr in ([70] if group=='stress' else [70,80]):
                for arm in arms:
                    task=f'{group}{i:02d}_{snr}_{arm}'
                    yield dict(group=group,idx=i,target=name,snr=snr,arm=arm,task=task),Y/f'results/{group}/{task}.npz'
def raw(ids):
    g,n,i,s=ids['group'],ids['target'],ids['idx'],ids['snr']
    if g=='stress':
        with np.load(J/f'data/ood/{i:04d}.npz') as z:return z['y'],float(z['sigma'])
    path=SRC if g=='old' else J/'moment_panel'
    with np.load(path/'legal'/(n+'.npz')) as z:return z[f'coded_{s}'],float(z[f'coded_sigma_{s}'])
def per_task(ids,f,lock,trace,pairs):
    m=read(f.with_suffix('.json'))
    for k in ids:assert m[k]==ids[k]
    c,b,z=m['coarse'],m['block'],m['native'];arm=ids['arm']
    assert lock['block']==2
    if arm=='V':lock=dict(lock,block=3,code=1,step=2,adaptive=False)
    assert m['b']==lock['block'] and m['code']==lock['code']
    assert m['adaptive']==lock['adaptive']
    assert 1<=m['t']<=lock['step']
    assert m['t']==lock['step'] or lock['adaptive'] and z['steps'][-1]['fit_now']<=2.5
    if lock['adaptive']:assert all(q['fit_now']>2.5 for q in z['steps'][:-1])
    assert bool(z['pilot'])==(arm!='C')
    if z['pilot']:
        assert z['pilot']['after_q']<=z['pilot']['before_q']
        assert max(z['pilot'][k] for k in ('norm_error','qr','probe'))<2.e-10
    assert len(b['steps'])==m['b'] and len(z['steps'])==m['t']
    assert m['dispatch_s']>=m['saved_s']>=m['charged_s']>0.
    assert (c['prox_s']>0.)==(arm!='C')
    assert max(c['checks']+b['checks'])<2e-10
    assert m['machine']['hardware']==('NVIDIA L4' if ids['group']=='old' else 'Tesla T4')
    truthless,sig=raw(ids)
    assert sig==m['sigma']
    tag='end'
    ep=z['endpoints'][tag]
    with np.load(f,allow_pickle=False) as data:
        p={k:data[k] for k in data}
    assert all(np.isfinite(v).all() for v in p.values())
    flag=arm not in ('C','V')
    assert bool(z['resolution'])==bool(z['risk'])==flag
    h=z['resolution'];rv=z['risk']
    if flag:
        lev=p['lev'];d=p['directions']
        assert lev.shape==(8,12,12,12) and d.shape==(2,24**3)
        assert 0<=lev.min()<=lev.max()<=1.+1e-7
        assert max(h['err'],h['probe'],ep['risk_check'])<1.e-7 and rv['err']<1.e-6
        assert np.isclose(lev.sum(),h['trace'],rtol=1.e-7)
        assert np.array_equal(d[0],p['learned']-p['proposal'])
        assert np.allclose(np.linalg.norm(d,axis=1),[rv['step'],rv['kept']])
        for k,metric in [('end_weak','risk'),('end_plain','risk_raw')]:
            assert p[k].shape==(240,) and np.iscomplexobj(p[k])
            assert abs(np.linalg.norm(p[k])/sig/np.sqrt(480.)-ep[metric])<1.e-8
    assert p['input'].shape==(4,24,4,4)
    if arm!='RAW':assert np.array_equal(quant(rf.mirror(truthless)),p['input'])
    assert p['coarse_history'].shape==(7,1728)
    assert p['block_history'].shape==(1+m['b'],1728) and np.array_equal(p['coarse_history'][-1],p['block_history'][0])
    assert p['last_history'].shape==(1+m['t'],24,24,24)
    assert np.array_equal(p['last_history'][0],p['base_material'])
    assert np.max(abs(mean12(p['base_material']).ravel()-p['block_history'][-1]))<1.e-10
    assert np.array_equal(p['last_history'][-1],p[tag+'_material'])
    assert np.array_equal(mean12(p[tag+'_material']),p[tag+'_x'])
    for k in ('coarse_history','block_history','last_history','anchor','proposal','frozen','learned'):
        assert p[k].min()>=0. and p[k].max()<=5.5
    if arm=='C':assert np.array_equal(p['anchor'],p['base_material'].ravel())
    assert p[tag+'_h1'].shape==(4,24,2,4) and p[tag+'_h2'].shape==(24,4,4)
    assert p[tag+'_fit'].shape==p['input'].shape
    prev=0.;ne=0
    for label,section in [('coarse',c),('block',b),('native',z)]:
        idx=0
        if label!='native':
            idx+=1
            prev=section['audits'][0]['loss']
        for i,r in enumerate(section['steps']):
            if r.get('skipped'):continue
            assert r['before']==prev
            v=section['audits'][idx]['loss']
            idx+=1
            if label!='native':
                assert v==r['candidate']
            else:
                assert v==r['provisional']
                assert r['chart']=='p'
                assert r['after_q']<=r['before_q'] and r['relative_gap']>=-1e-7
                assert max(r[k] for k in ['qr','probe','norm_error'])<2.e-10
                if 'repair' in r:
                    assert r['corrected']==section['audits'][idx]['loss']
                    idx+=1
                    v=min(v,r['corrected'])
                assert v==r['after']
            assert bool(r['accept'])==(v<(1.-1.e-11)*prev)
            if r['accept']:
                prev=v;ne+=1
            elif label!='coarse':
                hist=p[('block' if label=='block' else 'last')+'_history']
                assert np.array_equal(hist[i+1],hist[i])
            trace.append(dict(**ids,section=label,trial=i,before=r['before'],after=v,accept=int(r['accept']),
                        corrected=int('repair' in r),qp_s=r.get('qp_s'),kkt=r.get('kkt'),gap=r.get('relative_gap'),
                        projection=r.get('proj_kkt'),predicted=r.get('predicted'),provisional=r.get('provisional')))
        assert idx==len(section['audits'])
    fit_diff=np.linalg.norm(take_upper(p[tag+'_fit']-p['input']))
    assert abs(fit_diff/S70-np.sqrt(prev))<1.e-6
    assert abs(fit_diff/sig/np.sqrt(NC)-ep['fit'])<1.e-6
    rec=c['audits']+b['audits']+z['audits']
    pde=max([q['error'] for q in rec]+[ep['readout_error']])
    assert pde<=1.e-5 and max(q['singular'] for q in rec)<=1+1.e-6 and max(q['mass'] for q in rec)<1.e-11
    if arm in ('X','CAL','RAW'):
        peer=f.with_name(f.stem.rsplit('_',1)[0]+'_A.npz')
        with np.load(peer) as a:
            q=dict(**ids,**c['front'])
            for k in ('input','coarse_history','block_history','base_material','frozen','proposal','learned','anchor','last_history',tag+'_fit',tag+'_h1',tag+'_h2','lev','directions','end_weak','end_plain'):
                q[k+'_bit']=int(a[k].tobytes()==p[k].tobytes())
                q[k+'_diff']=rel(p[k],a[k]) if p[k].shape==a[k].shape else None
            if arm=='X':
                assert all(q[k+'_bit'] for k in ('input','coarse_history','block_history','base_material','frozen','proposal','lev'))
            q['all_equal']=int(all(v for key,v in q.items() if key.endswith('_bit')))
            pairs.append(q)
    return dict(**ids,**m['machine'],charged_s=m['charged_s'],dispatch_s=m['dispatch_s'],dispatch_cpu_s=m['dispatch_cpu_s'],
           saved_s=m['saved_s'],input_s=m['measurement_s'],coarse_s=c['total_s'],weights_s=c['load_s'],
           calibration_s=c['front']['calibration_s'],bps_s=c['bps_s'],seed_s=c['seed_s'],prox_s=c['prox_s'],
           coarse_physics_s=c['physics_s'],coarse_jac_s=c['linear_s'],coarse_qp_s=sum(t.get('qp_s',0.) for t in c['steps']),
           block_s=m['block_setup_s']+b['total_s'],block_setup_s=m['block_setup_s'],block_physics_s=b['physics_s'],
           block_lift_s=b['lift_s'],block_jac_s=b['linear_s'],block_qp_s=sum(t.get('qp_s',0.) for t in b['steps']),
           native_s=ep['elapsed_s'],prior_s=z['prior_s'],visible_s=z['visible_s'],corrector_s=z['corrector_s'],
           pilot_s=z['pilot'].get('pilot_s',0.),count=m['t'],pilot_gap=z['pilot'].get('relative_gap',0.),
           resolution_s=h.get('resolution_s',0.),rank_eff=h.get('trace'),trace_err=h.get('err'),trace_probe=h.get('probe'),
           source=rv.get('source'),filtered=rv.get('filtered'),direction=rv.get('step'),kept=rv.get('kept'),
           risk_step_s=rv.get('time_s',0.),risk_endpoint_s=ep.get('risk_s',0.),
           risk_s=ep.get('risk_s',0.)+rv.get('time_s',0.),risk=ep.get('risk'),risk_raw=ep.get('risk_raw'),
           risk_check=ep.get('risk_check'),filter_check=rv.get('err'),
           native_physics_s=z['physics_s'],forecast_s=ep['forecast_s'],
           fit_sigma=ep['fit'],pde=pde,states=len(rec),rhs=c['rhs']+b['rhs']+z['rhs']+ep['forecast_rhs'],
           accepts=ne,repairs=sum('repair' in t for t in z['steps']),jac_probe=max(c['checks']+b['checks']),
           projected_gap=max(t['relative_gap'] for t in z['steps']),readout_diff=ep['fit_replay_diff'])
def seal():
    lock=read(E7/'lock.json')
    chosen=[a for a in csv.DictReader((E7/'selection.csv').open()) if int(a['selected'])]
    assert len(chosen)==1 and int(chosen[0]['b'])==lock['block'] and int(chosen[0]['t'])==lock['step']
    batch=list(jobs(lock));assert len(batch)==125
    trace=[];pairs=[];rows=[]
    t,p=clock(),cpu()
    for ids,path in batch:
        rows.append(per_task(ids,path,lock,trace,pairs))
        delay=(cpu()-p)/.27-(clock()-t)
        if delay>.04:time.sleep(delay)
    assert len(pairs)==48
    for tag,group in [('develop','dev'),('mainpanel','old'),('momenttest','moment'),('pressure','stress')]:
        log=(Y/f'logs/{tag}.log').read_text()
        assert log.count('closed ')==(15 if group=='dev' else len([q for q in rows if q['group']==group]))
    write_csv(E7/'jobs.csv',rows);write_csv(E7/'descent.csv',trace);write_csv(E7/'front.csv',pairs)
    rec=dict(complete=True,closed=now(),jobs=len(rows),forecasts=len(rows),lock=lock,max_pde=max(q['pde'] for q in rows),
       cal_equal=sum(q['all_equal'] for q in pairs if q['arm']=='CAL'),
       x_same=sum(q['proposal_bit']*q['base_material_bit'] for q in pairs if q['arm']=='X'),
       files=[str(f.relative_to(Y)) for _,f in batch])
    out=E7/'seal.json'
    if out.exists():assert dict(read(out),closed=rec['closed'])==rec
    else:write_json(out,rec)
    print('locked',rec['jobs'],rec['max_pde'],rec['cal_equal'],rec['x_same'],flush=True)
def verify():
    lock=read(E7/'lock.json')
    r=read(E7/'seal.json');parent=read(E7/'parent_seal.json')
    batch=list(jobs(lock))
    assert parent['complete'] and parent['jobs']==12 and parent['checkpoints']==24
    assert r['complete'] and r['lock']==lock and r['jobs']==len(batch)==125
    assert r['files']==[str(f.relative_to(Y)) for _,f in batch]
    return lock,batch
def batch_work():
    for n in TARGETS:
        for sn in (70,80):
            stub=f'{n}_{sn}'
            yield P/stub,n,sn,stub+'_'+MTH
def seal_parent():
    assert read(E7/'seal.json')['complete']
    jobs=[r for r in csv.DictReader((E7/'jobs.csv').open()) if r['group']=='old' and r['arm']=='A']
    assert len(jobs)==12
    records=[]
    for folder,n,sn,stem in batch_work():
        env=read(folder/'execution.json')
        times=read(folder/'dispatch.json')
        extensions=[read(folder/k/(stem+'.json')) for k in ('extension','extension_round2')]
        same=next(r for r in jobs if r['target']==n and int(r['snr'])==sn)
        assert all(same[k]==env[k] for k in ['platform','hardware','torch','numpy'])
        assert (n,sn)==(env['target'],int(env['snr']))
        assert env['hardware']=='NVIDIA L4' and len(env['ledgers'])==9
        with np.load(folder/'predictions'/(stem+'.npz')) as p:
            assert p['x'].shape==(2,12,12,12) and p['x'].min()>=0 and p['x'].max()<=5.5
            assert p['h1'].shape==(2,4,24,2,4) and p['h2'].shape==(2,24,4,4)
            assert all(np.isfinite(p[k]).all() for k in ['x','h1','h2','charged_seconds','s_fit'])
            assert p['method'].item()==MTH and p['optimizer_hybrid'].item() and p['device'].item()=='cuda'
            assert p['prediction_state_residual'].max()<=1.e-5 and p['solve_state_residual_max'].item()<=1.e-5
            assert np.allclose(p['seconds']+p['prediction_seconds'],p['charged_seconds'],atol=1.e-7,rtol=0)
            assert times['wall_s']>=np.max(p['charged_seconds'])-1.e-5
            assert list(p['budget'])==['fast','full']
            assert (folder/'trajectories'/(stem+'.npz')).exists()
            for i,k in enumerate(['fast','full']):
                rec=dict(target=n,snr=sn,stage=k,dispatch_s=times['wall_s'],dispatch_cpu_s=times['cpu_s'],
                        charged_s=float(p['charged_seconds'][i]),solve_s=float(p['seconds'][i]),
                        readout_s=float(p['prediction_seconds'][i]),pde=float(p['solve_state_residual_max']),
                        readout_pde=float(p['prediction_state_residual'][i]),fit_sigma=float(p['train_coded_wave_sigma'][i]),
                        rhs=int(p['total_mvp'][i]),iterations=int(p['iterations'][i]),nfev=int(p['nfev'][i]),
                        objective=float(p['objective'][i]),stop=str(p['stop'][i]),
                        solver_status=int(p['solver_status']) if i else None,hardware=env['hardware'],
                        extension1=bool(extensions[0]['did_extend']) if i else False,
                        extension2=bool(extensions[1]['did_extend']) if i else False)
                records.append(rec)
    assert len(records)==24
    write_csv(E7/'parent_cost.csv',records)
    q=dict(complete=True,method=MTH,checkpoints=24,jobs=12,scored=False,
         files=[str((f/'predictions'/(s+'.npz')).relative_to(P)) for f,n,db,s in batch_work()],closed=now())
    record=E7/'parent_seal.json'
    if record.exists():assert dict(read(record),closed=q['closed'])==q
    else:write_json(record,q)
    print('Reference CPU-optimizer CUDA-wave comparison locked',len(records))
if __name__=="__main__":seal();seal_parent()
