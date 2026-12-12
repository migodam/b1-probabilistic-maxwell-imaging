"""Local, post-seal score. Never transferred to the GPU or used during training."""
from verify2 import *
from evaluate import Measured,encode,metrics,flat,read as read_csv

def describe(r,c,x,p):
    rows=r['history']
    stop=next(e for e in rows if e['n']==12 and e['event']=='stop')
    all_done=[e for e in rows if 'fit' in e]
    checked=[e for e in all_done if e['n']==24 and e['eligible']]
    cand=[e for e in checked if e.get('phase')!='seed']
    seed=[e for e in checked if e.get('phase')=='seed']
    details=next((q for q in rows if q['event']=='envelope'),{})
    data={name:details.get(name) for name in ('base','cap','tv_width','tv_scale','tv_seed','warm_mass','coarse_error')}
    directions=[e for e in rows if e['n']==24 and e['event']=='direction' and e.get('phase')!='seed']
    def median(k):
        values=[e[k] for e in directions if k in e]
        return float(np.median(values)) if values else None
    opts=r['options']
    accepted=[e for e in cand if e['accepted']]
    assert accepted[-1]['id']==r['best']['id']
    validate=max(e['resmax'] for e in all_done)
    return dict(fit=r['best']['fit'],objective=r['best']['objective'],prior=r['best']['prior'],
                selected=r['best']['id'],best_s=r['best']['wall'],stop=r['stop'],wall=r['wall'],
                overrun=max(0,r['wall']-210),cpu=r['cpu'],incl_write=c['end']-c['start'],coarse_s=stop['wall'],
                coarse_stop=stop['reason'],seed_s=seed[-1]['wall']-stop['wall'] if seed else 0,
                first_eligible_s=cand[0]['wall'],setup_s=sum(e['seconds'] for e in rows if e['event']=='prepare'),
                completed_24=len(checked),seed_audits=len(seed),candidate_audits=len(cand),
                seed_accepted=sum(e['accepted'] for e in seed)-int(bool(seed)),accepted=len(accepted)-1,
                audit_24_s=sum(e['audit_seconds'] for e in checked),all_audit_s=sum(e['audit_seconds'] for e in all_done),
                train_max=validate,reciprocity=max(e.get('reciprocal_max') or 0 for e in all_done),
                peak=x.max(),mass=x.sum(),nonzero=np.count_nonzero(x),at_cap=r['best'].get('at_cap'),
                amplitude=opts.get('amplitude'),tv=opts.get('tv'),angular=opts.get('angular'),
                roughness=sum((np.diff(x,axis=k)**2).sum() for k in range(3)),median_deg_open=median('angle_open'),
                median_deg_physical=median('angle_native'),median_rel_open=median('relative_change_open'),
                source_sum_max=max((e.get('source_gradient_rel',0) for e in directions),default=0),
                source_rms_median=median('source_metric_rms'),
                n_lu=sum(e['kind']=='LU' for e in checked),n_fft=sum(e['kind']=='FFT' for e in checked),
                **data,**readout_info(p))

def fine_row(m,t,a,p,summary):
    root=OUT/'48'/t/a
    s,tones=m.score(root,fine=True)
    cfg=j(root/'receipt.json')
    with np.load(p/'prediction.npz') as z,np.load(root/'prediction.npz') as zf:
        full=encode(z['keys'])
        ext=encode(zf['keys'])
        q=full.argsort()
        ind=q[np.searchsorted(full[q],ext)]
        assert np.array_equal(z['keys'][ind],zf['keys'])
        difference=score(zf['waveform'],z['waveform'][ind])
    assert len(tones)==3
    return dict(rel24=summary['out_tp_rel'],rel48=s['out_tp_rel'],shift_over24=difference,
                rms24=summary['out_tp_rms'],rms48=s['out_tp_rms'],wall48=cfg['wall'],
                residual48=max(h['original_vie_residual_max'] for h in cfg['metadata']),
                **{str(z['f_MHz']):z['rel'] for z in tones})

def trace_rows(m,t,nominal):
    keys,waves,cfg=trace(t)
    ix=m.group=='out_tp'
    raw=m.raw[ix]
    query=encode(m.keys[ix])
    ids=encode(keys)
    order=ids.argsort()
    idx=order[np.searchsorted(ids[order],query)]
    assert np.array_equal(keys[idx],m.keys[ix])
    x0={}
    for k,e in enumerate(cfg['checkpoints']):
        a=e['arm']
        if a not in x0:
            with np.load(OUT/t/a/'sealed.npz') as z:x0[a]=z['proposals'].astype(float)
        x=x0[a][e['id']]
        pred=waves[k,idx]
        row={**e,**metrics(pred,raw),**nominal(x),**dict(peak=x.max(),mass=x.sum(),nonzero=np.count_nonzero(x))}
        for f in (7500,7750,8000):
            use=m.keys[ix,0]==f
            row[str(f)]=score(pred[use],raw[use])
        yield row

def timing():
    rows=[]
    for task,stage in [('nativeRun','native'),('pilotRun','pilot'),('officialRun','official')]:
        with (CACHE/(task+'.log')).open() as f:
            start={}
            for line in f:
                z=line.split()
                if not z:continue
                if task=='nativeRun' and len(z)==4 and z[1]=='completed':
                    rows.append(dict(stage=stage,job='Native_'+z[0],seconds=float(z[2]),status=int(z[3])))
                if z[0]=='start':start[z[1]]=float(z[2])
                if z[0]=='end':rows.append(dict(stage=stage,job=z[1],seconds=float(z[3]),status=int(z[2]),
                                                start=start[z[1]]))
    assert len([e for e in rows if not e['status'] and e['stage']=='official'])==26
    assert len([e for e in rows if not e['status'] and e['stage']=='native'])==2
    assert len([e for e in rows if not e['status'] and e['stage']=='pilot'])==6
    write('processes',rows)

def summarize():
    verify_all()
    timing()
    # No held fields, geometry or previous score tables are read above this line.
    from fresnel_geometry_score import TARGETS as NAMES,FRAMES,nominal_fraction,_voxel_metrics,_section
    previous=[]
    for filename,origin in [('historical','V8'),('summary','P2-v2')]:
        for r in read_csv(SRC/'evidence'/(filename+'.csv')):
            previous.append(dict(origin=origin,**{k:r[k] for k in ('phase','target','arm','fit','wall','out_tp_rel',
                                  'cross_only_rel','out_pp_rel','in_pp_rel','in_tp_rel','real_contrast_relative_l2',
                                  'iou_in_box','inside_pure_real_permittivity_rmse',
                                  'outside_pure_real_permittivity_rms_over_air')}))
    write('history',previous)
    archives={}
    summary=[];curves=[];sections=[];bands=[];checks=[];fine=[];angles=[];probes=[]
    private_timing=[];legacy_paths=[]
    for t in TARGETS:
        name=NAMES[t]
        m=Measured(t)
        geometry=FRAMES[name]
        rho=geometry['epsilon']-1.
        truth=nominal_fraction(name,24,160.)
        archives[t+'_ref']=rho*truth
        def voxel(x):return _voxel_metrics(x.astype(float),rho,truth,(160./24)**3)
        points=[dict(target=name,**row) for row in trace_rows(m,t,voxel)]
        checks.extend(points)
        trace_meta=j(OUT/'trace'/t/'trace.json')
        private_timing.append(dict(target=name,trace_s=trace_meta['elapsed'],setup_s=sum(trace_meta['setup']),
                             solves_s=sum(e['seconds'] for e in points),n=len(points),
                             replay_s=j(OUT/'pilot_replay'/t/'audit.json')['elapsed']))
        probe=j(CACHE/'probe'/t/'receipt.json')
        for e in j(CACHE/'probe'/t/'mass.json'):
            quant=e['weighted_quantile']
            matching=next(r for r in probe['history'] if r['n']==24 and r.get('id')==e['id'] and r['accepted'])
            probes.append(dict(target=name,**flat(e),wall=matching['wall'],fit=matching['fit'],run_s=probe['wall'],
                               run_cpu=probe['cpu'],**dict(zip(('q50','q75','q85','q90','q95','q99'),quant))))
        for a in ARMS:
            who=dict(target=name,phase='second',arm=a)
            p=OUT/t/a
            r=j(p/'receipt.json')
            cfg=j(p/'manifest.json')
            with np.load(p/'sealed.npz') as z:
                x=z['chi'].astype(float)
                proposals=z['proposals']
            archives[f'{t}_second_{a}']=x
            if a=='Native':
                full=[q for q in r['history'] if q['n']==24 and q.get('accepted')]
                path=proposals[[q['id'] for q in full]].astype(float)
                archives[t+'_native_path']=path
                with np.load(SRC/'evidence'/'materials.npz') as old:
                    v8=old[t+'_archive_dbim_continuation']
                    prior=old[t+'_first_Native']
                archives[t+'_old_v8']=v8
                archives[t+'_old_native']=prior
                for k,(state,event) in enumerate(zip(path,full)):
                    pred=next((u['rel'] for u in points if u['arm']=='Native' and u['index']==k),None)
                    legacy_paths.append(dict(target=name,step=k,id=event['id'],wall=event['wall'],fit=event['fit'],
                            tp=pred,to_v8=score(state,v8),to_first=score(state,prior),**voxel(state)))
            s,tones=m.score(p)
            angles.extend(m.directions(p,who))
            bands.extend(dict(**who,**rec) for rec in tones)
            row=dict(**who,**describe(r,cfg,x,p),**s,**voxel(x))
            terminal=next(e for e in points if e['arm']==a and e['final'])
            assert abs(row['out_tp_rel']-terminal['rel'])<1e-5
            assert row['selected']==terminal['id'] and row['accepted']==terminal['index']
            if a in CORE:fine.append(dict(**who,**fine_row(m,t,a,p,s)))
            summary.append(row)
            for ax,coordinate in enumerate(geometry['slices_mm']):
                frac,section,ground=_section(name,x,160.,ax,coordinate)
                archives[t+f'_ref{ax}']=rho*frac
                archives[t+f'_line{ax}']=ground
                sections.append(dict(**who,axis='xyz'[ax],mm=coordinate,
                                      **_voxel_metrics(section,rho,frac,(160./24)**2)))
            count=-1
            for e in r['history']:
                if e['n']==24 and e.get('accepted') and e.get('phase')!='seed':count+=1
                raw=flat(e)
                raw['substage']=raw.pop('phase','original' if e['n']==24 else 'coarse')
                extra={}
                if e['n']==24 and 'fit' in e:
                    v=proposals[e['id']].astype(float)
                    extra=voxel(v)
                    extra.update(max_chi=v.max(),mass_chi=v.sum())
                curves.append(dict(**who,accept_index=count,**raw,**extra))
            print(name,a,*(round(row[k],6) for k in ('fit','out_tp_rel','real_contrast_relative_l2','iou_in_box','wall')))
    for key,rows in [('summary',summary),('trace',checks),('training',curves),('slices',sections),('spectrum',bands),
                     ('fine48',fine),('directions',angles),('probe',probes),('trace_time',private_timing)]:
        write(key,rows)
    write('native_path',legacy_paths)
    np.savez_compressed(EVID/'materials.npz',**archives)
    pairs(summary,previous,checks)

def pairs(summary,previous,checks):
    rel=['fit','out_tp_rel','out_pp_rel','in_tp_rel','in_pp_rel','cross_only_rel','real_contrast_relative_l2',
         'iou_in_box','inside_pure_real_permittivity_rmse','outside_pure_real_permittivity_rms_over_air','wall']
    output=[];matched=[]
    for name in ['TwoCubes','CubeSpheres']:
        index={e['arm']:e for e in summary if e['target']==name}
        ref=next(e for e in previous if e['target']==name and e['phase']=='archive' and e['arm']=='dbim_continuation')
        index['V8']=ref
        for a,baselines in [('Port-Cayley',['V8','Native','LM','Cayley','Port-CIE','NoCap','NoTV','NoGroup','Plain']),
                            ('Port-CIE',['V8','Native','LM','Soft-CIE']),('LM',['V8','Native'])]:
            for b in baselines:
                row=dict(target=name,method=a,reference=b)
                for key in rel:row[key]=float(index[a][key])-float(index[b][key])
                output.append(row)
                if b in ('Native','V8'):continue
                common=lambda method:{e['index']:e for e in checks if e['arm']==method and e['target']==name
                                      and e['phase']=='bounded'}
                ra,rb=common(a),common(b)
                for k in sorted(ra.keys()&rb.keys()):
                    matched.append(dict(target=name,method=a,reference=b,index=k,left_id=ra[k]['id'],right_id=rb[k]['id'],
                                  left_wall=ra[k]['wall'],right_wall=rb[k]['wall'],delta_fit=ra[k]['fit']-rb[k]['fit'],
                                  delta_tp=ra[k]['rel']-rb[k]['rel'],left_tp=ra[k]['rel'],right_tp=rb[k]['rel']))
    write('differences',output);write('matched',matched)
if __name__=='__main__':summarize()

