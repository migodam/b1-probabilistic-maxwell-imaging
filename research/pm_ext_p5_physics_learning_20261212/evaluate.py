"""Offline scoring. No parent truth is touched before all P5 volumes and waves are sealed."""
from common import *
from infer import all_jobs,resultpath
from contract import TARGETS
import csv,json
from scipy.ndimage import label
from scipy.stats import chi2
from score import material_metrics,material_reference,wave_metrics,rel_l2,upper_triangle
from acquire import rotate_z
from audit_results import support_floor

def write_csv(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (EVIDENCE/name).open('w') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n')
        w.writeheader(); w.writerows(rows)

def structure(name,x,fine):
    est=x.repeat(2,0).repeat(2,1).repeat(2,2)
    def count(z):
        sizes=np.bincount(label(z>=.30)[0].ravel())[1:]
        return int(sum(sizes>=8))
    centers=(np.arange(24)+.5-12)*1.25/24
    u=np.stack(np.meshgrid(centers,centers,centers,indexing='ij'),axis=-1)
    a=dict(components=count(est),truth_components=count(fine),peak=float(x.max()),
           voxel_iou_shift=support_floor(fine,x,.30)[1])
    if name in ('graded_shell','hollow_cube'):
        if name=='hollow_cube':
            q=rotate_z(u-[-.013,.021,-.017],.17)
            mask=np.all(np.abs(q)<[.245,.240,.263],axis=-1)
        else:
            q=rotate_z(u-[-.024,.021,-.025],.31)
            mask=np.sum(((q-[.101,-.034,.032])/[.154,.181,.133])**2,axis=-1)<1
        a.update(void_fill=float((est[mask]>=.3).mean()),void_mean=float(est[mask].mean()),
                 void_truth=float((fine[mask]>=.3).mean()))
    if name=='eccentric_core_shell':
        q=fine>3.9
        a.update(core_mean=float(est[q].mean()),core_gt=float(fine[q].mean()),
                 core_iou=float(np.sum(q & (est>=2.95))/np.sum(q | (est>=2.95))))
    return a

def measure(row,x,h1,h2,truth):
    name=row['target']; snr=row['snr']
    proj=truth['x_projected']; fine=truth['x_fine']
    result=dict(row)
    result.update(material_metrics(x,proj,fine,material_reference(proj,fine)))
    result.update(structure(name,x,fine))
    ok=True
    for group,forecast in [('h1',h1),('h2',h2)]:
        y=truth[f'{group}_{snr}']
        result.update(wave_metrics(group,forecast,y,truth[group+'_clean'],truth[group+'_blank'],
                                   float(truth[f'{group}_sigma_{snr}'])))
        m=result[group+'_count']
        assert m=={'h1':768,'h2':240}[group]
        result[group+'_raw_rel']=rel_l2(*([forecast,y] if group=='h1' else [upper_triangle(forecast),upper_triangle(y)]))
        limit=float(np.sqrt(chi2.ppf(.995,2*m)/(2*m)))
        result[group+'_limit']=limit
        result[group+'_pass']=int(result[group+'_sigma']<=limit)
        ok &= bool(result[group+'_pass'])
    result['double_pass']=int(ok)
    result['beats_blank_both']=int(max(result[g+'_contrast_relative'] for g in ('h1','h2'))<1.)
    return result

def validate():
    seal=json.loads((EVIDENCE/'prediction_seal.json').read_text())
    paths=[resultpath(*j) for j in all_jobs()]
    assert seal['complete'] and len(set(seal['files']))==84 and seal['endpoints']==len(seal['records'])==120
    assert set(seal['files'])=={p.name for p in paths}
    assert len({(r['target'],r['snr'],r['arm'],r['budget']) for r in seal['records']})==120
    for p in paths:
        assert p.is_file() and p.with_suffix('.json').is_file()
    return seal['records']

def score_all():
    rows=validate()
    scores=[]; fronts=[]; jobs=[]
    for name,snr,arm in all_jobs():
        p=resultpath(name,snr,arm)
        meta=json.loads(p.with_suffix('.json').read_text())
        jobs.append(dict(target=name,snr=snr,arm=arm,wall_s=meta['job_wall_s'],cpu_s=meta['job_cpu_s'],
                         failures=len(meta['failures']),**meta['frontend']))
    for row in rows:
        name=row['target']; snr=row['snr']; arm=row['arm']; q=row['budget']+'_'
        with np.load(resultpath(name,snr,arm)) as z,np.load(SRC/'vault'/f'{name}.npz') as truth:
            item=measure(row,z[q+'x'],z[q+'h1'],z[q+'h2'],truth)
            scores.append(item)
            if arm.startswith('A_'):
                with np.load(resultpath(name,snr,'A')) as ideal:
                    delta=dict(target=name,snr=snr,arm=arm)
                    for j,(v,w) in enumerate(zip(z['trajectory'],ideal['trajectory'])):
                        delta[f'step_{j}']=rel_l2(v,w)
                    for key in ['x','fit','h1','h2']:
                        a,b=z[q+key],ideal[q+key]
                        if key in ('h2','fit'): a,b=upper_triangle(a),upper_triangle(b)
                        delta[key+'_rel_to_ideal']=rel_l2(a,b)
                    fronts.append(delta)
    write_csv('scores.csv',scores)
    write_csv('frontend_trajectory.csv',fronts)
    write_csv('jobs.csv',jobs)
    parent=[]
    with (PARENT/'evidence'/'highres_3d_scores.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['snr_db']) not in SNRS or r['method'] not in ('pm_one_stage','vvna_passive_cov'): continue
            item=dict(target=r['target'],snr=int(r['snr_db']),arm=r['method'],budget=r['budget'])
            for k in ['rel_l2','fine_rel_l2','target_interior_rel_l2','background_rms','iou_30','volume_ratio','h1_sigma','h2_sigma',
                      'h1_contrast_relative','h2_contrast_relative','charged_seconds','seconds','train_coded_wave_sigma','cpu_seconds',
                      'h1_blank_sigma','h2_blank_sigma','total_mvp','prediction_seconds','stage1_seconds','stage1_wall_s_allocated_cv']:
                item[k]=float(r[k])
            item.update(charged_s=item['charged_seconds'],fit_sigma=item['train_coded_wave_sigma'],stop=r['stop'])
            parent.append(item)
    assert len(parent)==48
    write_csv('historical.csv',parent)
    table=[]; pairs=[]
    for snr in SNRS:
        for arm,bs in [(a,['six','polish'] if a in ('A','B','C') else ['six']) for a in ARMS]+[(a,['fast','full']) for a in ('pm_one_stage','vvna_passive_cov')]:
            for b in bs:
                group=[r for r in scores+parent if (r['snr'],r['arm'],r['budget'])==(snr,arm,b)]
                assert len(group)==6
                stats=dict(snr=snr,arm=arm,budget=b)
                for k in ['rel_l2','fine_rel_l2','iou_30','target_interior_rel_l2','background_rms','volume_ratio',
                          'h1_sigma','h2_sigma','h1_contrast_relative','h2_contrast_relative','fit_sigma',
                          'inference_s','prior_s','refine_s','predict_s','charged_s','charged_cpu_excl_loading','cal_s']:
                    if k in group[0]: stats[k]=float(np.nanmedian([r[k] for r in group]))
                if 'double_pass' in group[0]:
                    stats.update({k:sum(r[k] for r in group) for k in ['h1_pass','h2_pass','double_pass','beats_blank_both']})
                table.append(stats)
    index={(r['target'],r['snr'],r['arm'],r['budget']):r for r in scores+parent}
    for r in scores:
        if r['arm'] not in ('A','B'): continue
        base=index[r['target'],r['snr'],'C',r['budget']]
        direct=index[r['target'],r['snr'],'pm_one_stage','fast']
        gains={k:r[k]-base[k] for k in ['rel_l2','iou_30','fine_rel_l2','h1_sigma','h2_sigma','charged_s']}
        better=gains['rel_l2']<0 and gains['iou_30']>0
        pred=gains['h1_sigma']<0 and gains['h2_sigma']<0
        rate=direct['charged_s']/r['charged_s']
        pairs.append(dict(target=r['target'],snr=r['snr'],arm=r['arm'],budget=r['budget'],**gains,
                          both_image=int(better),both_waves=int(pred),four_improve=int(better and pred),
                          historical_pm_fast_ratio=rate,joint=int(better and r['double_pass'] and rate>=2 and r['steps']==6)))
    write_csv('summary.csv',table); write_csv('pairs.csv',pairs)
    print('Number of P5 forecasts',len(scores),'paired sum of joint passes',sum(r['joint'] for r in pairs))
if __name__=='__main__':
    t0,p0=wall(),cpu()
    score_all()
    print('Scoring time (wall, CPU)',wall()-t0,cpu()-p0)
