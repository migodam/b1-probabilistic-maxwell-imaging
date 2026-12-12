"""Offline metrics from sealed predictions. Requires the three complete seals."""
from invert import *
from score import material_reference, material_metrics, wave_metrics, rel_l2, upper_triangle
import csv

def write_table(out,rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with out.open('w',newline='',encoding='utf8') as f:
        wr = csv.DictWriter(f,fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

def metrics(p,data,reference):
    x,fine,d = reference
    row = material_metrics(p['x'],x,fine,d)
    for g in ('h1','h2'):
        y,obs,clean,blank = p[g],data[g+'_70'],data[g+'_clean'],data[g+'_blank']
        row.update(wave_metrics(g,y,obs,clean,blank,float(data[g+'_sigma_70'])))
        if g=='h2':
            y,obs,clean = map(upper_triangle,(y,obs,clean))
        row[g+'_relative'] = rel_l2(y,obs)
        row[g+'_clean_relative'] = rel_l2(y,clean)
    for key in ('seconds','cpu_seconds','mvp','setup_per_arm','max_residual'):
        row['prediction_'+key] = p[key].item()
    return row

def score_all(root,output):
    out = root/'synthetic'
    for suffix,methods in (('',METHODS),('_step4',METHODS),('_cpu5',METHODS)):
        seal = json.loads((out/f'sealed{suffix}.json').read_text())
        assert seal['complete'] and set(seal['files'])=={t+'_'+m for t in CASES for m in methods}
    summary,matched,trajectory,network,comparison = [],[],[],[],[]
    cpu_rows,cpu_trace = [],[]
    labels = root/'acquisition'/'vault'
    for t in CASES:
        with np.load(labels/(t+'.npz')) as data:
            fine,x = data['x_fine'],data['x_projected']
            reference = x,fine,material_reference(x,fine)
            runs = [json.loads((out/'runs'/f'{t}_{m}.json').read_text()) for m in METHODS]
            common_cpu = min(r['cpu_seconds'] for r in runs)
            for m,run in zip(METHODS,runs):
                tag = t+'_'+m
                with np.load(out/'runs'/(tag+'.npz')) as details,np.load(out/'predictions'/(tag+'.npz')) as p:
                    audits = {a['index']:a for a in run['audits']}
                    eligible = [a for a in audits.values() if a['eligible']]
                    chosen = min(eligible,key=lambda a:a['objective'])
                    cp = min([r for r in eligible if r['cpu_seconds'] <= common_cpu],
                             key=lambda a:a['objective'])
                    tr = details['trajectory']
                    sel = int(details['selected'])
                    assert sel == chosen['index'] == run['selected']
                    assert np.array_equal(tr[sel],p['x'].ravel())
                    row = dict(target=t,method=m,steps=len(tr)-1,
                               steps_in_time=sum(z['seconds']<=CAP for z in run['history'])-1,
                               last_stage=run['history'][-1]['stage'],
                               eligible_updates=len(eligible)-1,selected=sel,stop=run['stop'],
                               selected_wall=chosen['seconds'],selected_cpu=chosen['cpu_seconds'],
                               selected_max_residual=chosen['max_residual'],
                               objective=chosen['objective'],train_delta=chosen['train_delta'],
                               train_sigma=chosen['train_sigma'],
                               raw_last_rel=rel_l2(tr[-1].ravel(),x.ravel()),
                               last_paid_rel=rel_l2(tr[eligible[-1]['index']],x.ravel()),
                               common_cpu=common_cpu,common_cpu_selected=cp['index'],
                               common_cpu_rel=rel_l2(tr[cp['index']],x.ravel()),
                               common_cpu_obj=cp['objective'])
                    row.update({k:run[k] for k in ('read_s','setup_s','save_s','seconds','cpu_seconds','mvp')})
                    row.update(metrics(p,data,reference))
                    row['overrun'] = max(0.,run['seconds']-CAP)
                    row['near_saturation'] = int((p['x']>9.99).sum())
                    row['peak'] = float(p['x'].max())
                    row['final_fft_residual'] = max(a.get('max_residual',0) for a in audits.values())
                    row['per_arm_total_s'] = (run['seconds']+run['read_s']+run['save_s']+
                        row['prediction_seconds']+row['prediction_setup_per_arm'])
                    if 'network' in run:
                        row['network_s'] = sum(a['seconds'] for a in run['network'])
                        S = details['network']
                        St = data['fine_s'][:4,:16,:16]
                        for i,(f,st) in enumerate(zip(FIT_FREQS,run['network'])):
                            network.append(dict(target=t,method=m,freq=f,
                                network_error=rel_l2(S[i],St[i]),**st))
                    if 'Cayley' in m:
                        vals = run['history'][1:]
                        row['inner_max'] = max(q['inner_max'] for q in vals)
                        row['projection_max'] = max(q['projection_error'] for q in vals)
                    summary.append(row)
                    for j,z in enumerate(run['history']):
                        stats = material_metrics(tr[j].reshape(x.shape),*reference)
                        tor = dict(target=t,method=m,k=j,selected=int(j==sel),
                                   in_time=z['seconds']<=CAP,**{k:v for k,v in z.items()
                                   if k not in ('eligible','inner','wall_seconds')})
                        if j in audits:
                            tor.update({'audit_'+k:v for k,v in audits[j].items()})
                        tor.update({k:stats[k] for k in ('rel_l2','fine_rel_l2','target_interior_rel_l2',
                            'background_rms','iou_30','volume_ratio')})
                        trajectory.append(tor)
                rc = json.loads((out/'replay'/(tag+'.json')).read_text())
                with np.load(out/'replay'/(tag+'.npz')) as replay,np.load(out/'cpu5'/(tag+'.npz')) as p:
                    rtr = replay['trajectory']
                    ras = {a['index']:a for a in rc['audits']}
                    a0 = ras[rc['selected']]
                    assert np.allclose(p['x'].ravel(),rtr[rc['selected']])
                    row = dict(target=t,method=m,selected=rc['selected'],selected_cpu=a0['cpu_seconds'],
                               selected_wall=a0['seconds'],objective=a0['objective'],
                               train_delta=a0['train_delta'],train_sigma=a0['train_sigma'],
                               eligible_updates=sum(a['eligible'] for a in ras.values())-1,
                               steps_in_time=sum(a['cpu_seconds']<=5 for a in rc['history'])-1,
                               prefix_relative=rc['prefix_relative'],reuse=p['reuse'].item(),
                               trace_origin=rc['origin'],seconds=rc['seconds'],cpu_seconds=rc['cpu_seconds'],
                               mvp=rc['mvp'],selected_max_residual=a0['max_residual'])
                    row.update(metrics(p,data,reference))
                    cpu_rows.append(row)
                    for j,z in enumerate(rc['history']):
                        trm = material_metrics(rtr[j].reshape(x.shape),*reference)
                        tor = dict(target=t,method=m,k=j,selected=int(j==rc['selected']),
                                   in_time=z['cpu_seconds']<=5,**{k:v for k,v in z.items()
                                   if k not in ('eligible','inner','wall_seconds')})
                        if j in ras:
                            tor.update({'audit_'+k:v for k,v in ras[j].items()})
                        tor.update({k:trm[k] for k in ('rel_l2','fine_rel_l2','target_interior_rel_l2',
                            'background_rms','iou_30','volume_ratio')})
                        cpu_trace.append(tor)
                with np.load(out/'step4'/(tag+'.npz')) as p:
                    row = dict(target=t,method=m)
                    row.update(metrics(p,data,reference))
                    row.update({k:p[k].item() for k in ('origin','objective','train_delta',
                               'audit_s','replay_s','replay_cpu','replay_mvp','repeated_relative_error')})
                    row['reuse'] = p['reuse'].item() if 'reuse' in p.files else 'none'
                    row['cpu4'] = ras[4]['cpu_seconds']
                    row['replay_wall4'] = ras[4]['seconds']
                    matched.append(row)
    keys = ['rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative',
            'target_interior_rel_l2','background_rms','train_delta','objective']
    for panel,rows in [('wall',summary),('step4',matched),('cpu5',cpu_rows)]:
        named = {(r['target'],r['method']):r for r in rows}
        pairs = [('CIE-I','PS-CIE'),('Cayley','Port-Cayley')]
        pairs += [('DBIM-LM','PS-CIE'),('DBIM-LM','Port-Cayley')]
        for base,port in pairs:
            for t in CASES:
                a,b = named[t,base],named[t,port]
                row = dict(panel=panel,target=t,base=base,port=port)
                row.update({'d_'+k:b[k]-a[k] for k in keys})
                row['joint_gain'] = int(all(row['d_'+k]<0 for k in (keys[0],keys[2],keys[3])))
                comparison.append(row)
    for name,rows in [('scores',summary),('step4',matched),('trajectory',trajectory),
                      ('network',network),('comparisons',comparison),
                      ('cpu5',cpu_rows),('cpu_trajectory',cpu_trace)]:
        write_table(output/(name+'.csv'),rows)
    print(f'{len(summary)} timed, {len(matched)} matched step 4, {len(trajectory)} states')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    score_all(a.root,a.output)
