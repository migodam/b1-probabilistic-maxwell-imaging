"""Separate sealing of the two reference checkpoints and the hardware-matched speed analysis."""
from pathlib import Path
import sys,time,json,csv
from datetime import datetime,timezone
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D))
from seal_predictions import *
P=store5/'parent_gpu'
MTH='pm_one_stage'
def batch_work():
    for n in TARGETS:
        for sn in (70,80):
            stub=f'{n}_{sn}'
            yield P/stub,n,sn,stub+'_'+MTH
def seal_parent():
    assert read(E4/'seal.json')['complete']
    jobs=[r for r in csv.DictReader((E4/'jobs.csv').open()) if r['group']=='old' and r['arm']=='A']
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
    write_csv(E4/'parent_cost.csv',records)
    q=dict(complete=True,method=MTH,checkpoints=24,jobs=12,scored=False,
         files=[str((f/'predictions'/(s+'.npz')).relative_to(P)) for f,n,db,s in batch_work()],closed=now())
    record=E4/'parent_seal.json'
    if record.exists():assert dict(read(record),closed=q['closed'])==q
    else:write_json(record,q)
    print('Reference CPU-optimizer CUDA-wave comparison locked',len(records))
def score_parent():
    verify()
    seal=read(E4/'parent_seal.json')
    assert seal['complete'] and seal['checkpoints']==24
    from offline import score,getcsv
    info=getcsv(E4/'parent_cost.csv')
    results=getcsv(E4/'scores.csv')
    archive=getcsv(E/'scores.csv')
    rows=[];delta=[];speed=[]
    for f,n,db,s in batch_work():
        def at(seq,arm,stage):
            return next(r for r in seq if (r['target'],r['snr'],r['arm'],r['stage'])==(n,str(db),arm,stage))
        with np.load(f/'predictions'/(s+'.npz')) as p,np.load(SRC/'vault'/(n+'.npz')) as t:
            a=at(results,'A','U');c=at(results,'C','U')
            for i,tag in enumerate(['fast','full']):
                orig=at(archive,'PM',tag)
                b=next(v for v in info if (v['target'],int(v['snr']),v['stage'])==(n,db,tag))
                x=p['x'][i]
                r=score(n,db,'M',tag,t,x,x,p['h1'][i],p['h2'][i],
                       {k:float(b[k]) for k in ['charged_s','solve_s','readout_s','dispatch_s','fit_sigma']})
                rows.append(r)
                for comp in [orig,a,c]:
                    sgn=lambda k: -1 if 'iou' in k else 1
                    d=dict(target=n,snr=db,stage=tag,vs=comp['arm'],ratio=r['charged_s']/float(comp['charged_s']))
                    fields=('rel_l2','iou_30','h1_sigma','h2_sigma','native_l2','native_iou','target_interior_rel_l2',
                         'background_rms','core_mean','core_iou','core_error','void_fill','void_excess')
                    for key in fields:
                        if r.get(key) is not None and comp.get(key,'')!='':d[key]=r[key]-float(comp[key])
                    d['all_better_than_reference']=int(all(sgn(k)*d[k]>0 for k in fields[:4]))
                    delta.append(d)
                if tag=='fast':continue
                alg=float(a['charged_s']);baseline=r['charged_s']
                cost=dict(target=n,snr=db,A_s=alg,C_s=float(c['charged_s']),reference_s=baseline,
                        historical_s=float(orig['charged_s']),ratio=baseline/alg,
                        ratio_full_process=float(b['dispatch_s'])/float(a['dispatch_s']),
                        ratio_including_diagnostics=baseline/float(a['primary_with_diagnostics_s']),
                        speed3=int(baseline>=3.*alg),speed5=int(baseline>=5.*alg),
                        material_waves=int(a['joint4']),structure_cpu=int(a['structure']),pm_pass=r['joint4'],
                        raw_material_better=int(float(a['rel_l2'])<=r['rel_l2'] and float(a['iou_30'])>=r['iou_30']),
                        both_waves_better=int(float(a['h1_sigma'])<=r['h1_sigma'] and float(a['h2_sigma'])<=r['h2_sigma']))
                feature=all(float(a[k])<=r[k]+1.e-10 for k in ('core_error','void_excess') if k in r)
                if 'core_iou' in r:feature &= float(a['core_iou'])>=r['core_iou']-1.e-10
                cost['structure_same']=int(feature)
                cost['joint_same']=int(cost['speed3'] and alg<=80 and cost['material_waves'] and feature)
                cost['strict_same']=int(cost['joint_same'] and cost['raw_material_better'] and cost['both_waves_better'])
                speed.append(cost)
    assert len(rows)==24 and len(speed)==12
    write_csv(E4/'parent_scores.csv',rows);write_csv(E4/'parent_delta.csv',delta);write_csv(E4/'parent_speed.csv',speed)
    for db in (70,80):
        q=[v for v in speed if v['snr']==db]
        print(db,'median paired speed',np.median([r['ratio'] for r in q]),'speed3',sum(r['speed3'] for r in q),
              'joint',sum(r['joint_same'] for r in q),'strict',sum(r['strict_same'] for r in q))
if __name__=='__main__':
    assert sys.argv[1] in ('seal','score')
    (seal_parent if sys.argv[1]=='seal' else score_parent)()
