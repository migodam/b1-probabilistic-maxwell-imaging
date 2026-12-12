"""Summarize only sealed supplementary outputs. No primary data or reconstructions are opened."""
import csv,json
from pathlib import Path
import numpy as np
from numerics import hypothesis
from run import CFG,HERE,J,gates

CHANNELS = ['fit','h1','h2','held','joint']


def expand(waves):
    return dict(**waves,held=np.r_[waves['h1'],waves['h2']],joint=np.r_[waves['fit'],waves['h1'],waves['h2']])


def emit(name,records):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def load_json(path):
    return json.loads(path.read_text())


def summarize(out):
    gates()
    seal=load_json(out/'fit_seal.json')
    assert seal['complete'] and [s['material'] for s in seal['items']]==CFG['cases']
    runs=[load_json(p) for p in sorted(out.glob('run_*.json'))]
    assert runs and runs[-1]['complete']
    assert all(q['main_seals']['seal.json']['complete'] and q['main_seals']['parent_seal.json']['complete'] for q in runs)
    assert all(q['threads']==q['fft_workers']==1 and q['nice']==19 for q in runs if q.get('complete'))
    rows,allsteps,solves,table,checks=[],[],[],[],[]
    for i,name in enumerate(CFG['cases']):
        fit=load_json(out/'fit'/(name+'.json'))
        hold=load_json(out/'waves'/(name+'.json'))
        assert fit['complete'] and hold['complete'] and fit['closed_SGT']<=seal['closed_SGT']<=hold['closed_SGT']
        family='gap' if i<3 else 'inclusion'
        label=dict(material=name,family=family)
        with np.load(out/'fit'/(name+'.npz'),allow_pickle=False) as states:
            seq=states['trajectory']
            assert len(seq)==1+fit['accepted'] and len(seq)<=4
            ids=states['free']
            assert len(ids)==fit['variables']
            valid=np.zeros(seq.shape[1],bool)
            valid[ids]=True
            assert not np.any(seq[:,~valid]!=seq[0,~valid])
            for x in (seq,states['trials']):
                assert np.max(np.abs(x-seq[0]))<=.3+1.e-12 and x.min()>=0 and x.max()<=5.5
                assert np.array_equal(x[:,~valid],np.broadcast_to(seq[0,~valid],x[:,~valid].shape))
        for phase,m in [('fit',fit),('held',hold)]:
            for q in m['ledger']:
                rhs=q['residuals']
                assert len(rhs)==18 and min(rhs)>=0 and max(rhs)==q['maximum']<=CFG['rhs_limit']
                ledger=q['ledger']
                solves.append(dict(**label,phase=phase,tag=q['tag'],GHz=q['ghz'],rhs=len(rhs),wall_s=q['wall_s'],
                                   cpu_s=q['cpu_s'],setup_s=q['setup_s'],max_residual=q['maximum'],
                                   original_rhs=int(ledger['mps_cpu_c128_audit_rhs']),
                                   green_rhs=int(ledger['green_apply_rhs']),
                                   fallback_rhs=int(ledger.get('cpu_fallback_rhs',0)+18*ledger.get('mps_cpu_fallback_calls',0)),
                                   strong_calls=int(ledger.get('strong_calls',0))))
        for step in fit['steps']:
            for attempt in step['trials']:
                q=step['qp']
                allsteps.append(dict(**label,step=step['step'],before=step['pre'],**attempt,
                                     damping=q['damping'],kkt_ok=q['kkt_ok'],pg=q['normalized_pg'],optimizer=q['status'],
                                     active_rounds=q['active_rounds'],lbfgsb_rounds=q['lbfgsb_rounds'],
                                     j_check=max(step['checks'])))
        summary=dict(**label,variables=fit['variables'],accepted=fit['accepted'],stop=fit['stop'],
                     bound_hits=fit['bound_hits'],max_change=fit['radius'],change_l2=fit['change_norm'],
                     fit_cpu=fit['time']['cpu_s'],held_cpu=hold['time']['cpu_s'],
                     fit_wall=fit['time']['wall_s'],held_wall=hold['time']['wall_s'])
        with np.load(out/'waves'/(name+'.npz'),allow_pickle=False) as waves:
            preds={arm:expand({k:waves[arm+'_'+k] for k in CFG['keys']}) for arm in ['target','replay',*CFG['stages']]}
            for dim in CHANNELS:
                true=preds['target'][dim]
                base=preds['base'][dim]
                final=preds['final'][dim]
                fresh=preds['replay'][dim]
                d0=float(np.linalg.norm(base-true))
                df=float(np.linalg.norm(final-true))
                d_re=float(np.linalg.norm(fresh-base))
                r_lin=float(np.linalg.norm(preds['first'][dim]-preds['linear'][dim]))
                r_end=float(np.linalg.norm(final-preds['linear_final'][dim]))
                if dim=='fit':
                    assert df<=d0 and abs(d0-fit['base_norm'])<1.e-12 and abs(df-fit['final_norm'])<1.e-12
                summary[dim+'_fraction_left']=df/d0 if d0>0 else None
                checks.append(dict(**label,channel=dim,base_norm=d0,final_norm=df,replay_norm=d_re,
                                   full_step_linearization_defect=r_lin,final_linearization_defect=r_end))
                for db in CFG['snr']:
                    scale=hold['sigmas'][str(db)]
                    for arm in CFG['stages']:
                        stats=hypothesis(preds[arm][dim]-true,scale)
                        rows.append(dict(**label,db=db,channel=dim,stage=arm,**stats))
                        if arm=='final' and db==70:
                            summary[dim+'_rms70']=stats['rms_sigma']
                            summary[dim+'_D70']=stats['D']
                            summary[dim+'_log10_error70']=stats['log10_bayes']
        table.append(summary)
    assert len(rows)==6*2*5*5
    for name in CFG['cases']:
        for stage in CFG['stages']:
            for db in CFG['snr']:
                subset={r['channel']:r for r in rows if r['material']==name and r['stage']==stage and r['db']==db}
                for k,channels in [('held',['h1','h2']),('joint',['fit','h1','h2'])]:
                    expected=sum(subset[c]['D']**2 for c in channels)**.5
                    assert abs(subset[k]['D']-expected)<1.e-8*max(1.,expected)
                    assert subset[k]['complex_keys']==sum(subset[c]['complex_keys'] for c in channels)
                assert all(0<=r['bayes']<=.5 and np.isfinite(r['log10_bayes']) for r in subset.values())
    emitted = [('distances.csv',rows),('steps.csv',allsteps),('states.csv',solves),('materials.csv',table),('consistency.csv',checks)]
    for name,content in emitted:
        emit(name,content)
    wall,cpu=[sum(r[k] for r in runs) for k in ('wall_s','cpu_s')]
    stats=dict(complete=True,group=CFG['group'],approved_SGT=runs[0]['approved_SGT'],fit_seal=seal['closed_SGT'],
               end_SGT=runs[-1]['end_SGT'],independent_materials=6,attempts=len(allsteps),
               steps=sum(t['accepted'] for t in table),all_kkt=all(t['kkt_ok'] for t in allsteps),
               pg_max=max(t['pg'] for t in allsteps),j_error_max=max(t['j_check'] for t in allsteps),
               states=len(solves),rhs=sum(t['rhs'] for t in solves),
               audit_rhs=sum(t['original_rhs'] for t in solves),max_residual=max(t['max_residual'] for t in solves),
               fallback=sum(t['fallback_rhs'] for t in solves),paid_wall_s=wall,cpu_s=cpu,average_cpu=cpu/wall,
               pace_s=sum(r['paced_s'] for r in runs),pressure_s=sum(r['pressure_s'] for r in runs),
               pressure_events=sum(r['pressure_events'] for r in runs),
               beam_replay_max=max(t['replay_norm'] for t in checks),
               fit_SSE_reduction=[1.-t['fit_fraction_left']**2 for t in table],
               fit_cpu=sum(t['fit_cpu'] for t in table),held_cpu=sum(t['held_cpu'] for t in table),
               fit_wall=sum(t['fit_wall'] for t in table),held_wall=sum(t['held_wall'] for t in table),
               runs=runs)
    (HERE/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    names=[f'{area}/{name}.{ext}' for name in CFG['cases'] for area in ('fit','waves') for ext in ('json','npz')]
    names+=['fit_seal.json','run.log']+[q.name for q in sorted(out.glob('run_*.json'))]
    names += [k for k in ('replication.json','replication.log') if (out/k).is_file()]
    assert all((out/k).is_file() and not (out/k).is_symlink() for k in names)
    (HERE/'manifest.txt').write_text('\n'.join(names)+'\n')
    print(json.dumps({k:v for k,v in stats.items() if k!='runs'},indent=2))
    for t in table:
        print(t['material'],'fraction left and D70',[(k,round(t[k+'_fraction_left'],3),round(t[k+'_D70'],3)) for k in CHANNELS])
    return rows,table,stats


if __name__=='__main__':
    summarize(J/'seam_audit')
