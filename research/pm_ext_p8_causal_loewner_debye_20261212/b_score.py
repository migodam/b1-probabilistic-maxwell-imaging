"""Offline scoring only. The fitting process does not import this module."""
import json,csv,argparse
import numpy as np
from b_model import FREQ, BASE, CASES, HERE, RUN, contract, debye
from score import wave_metrics, upper_triangle, rel_l2, rms

OUT=HERE/'evidence'
METHODS=['const','ind','debye']
def write(name,rows):
    if TARGET != RUN: name=name.replace('b_', 'b_extra_',1)
    with (OUT/name).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=dict.fromkeys(k for r in rows for k in r),lineterminator='\n')
        w.writeheader(); w.writerows(rows)

def expand(x):
    for axis in (-1,-2,-3):x=np.repeat(x,2,axis=axis)
    return x

def material(eps,t,u,mask,roi,pure):
    v=expand(eps)
    contrast=lambda est,actual:rel_l2(est-BASE,actual-BASE)
    result=dict(mat12=contrast(eps[:4],t[:4]),mat24=contrast(v[:4],u[:4]),
                mat12_h2=contrast(eps[4],t[4]),mat24_h2=contrast(v[4],u[4]),
                interior=contrast(v[:4,mask],u[:4,mask]),special=contrast(v[:4,roi],u[:4,roi]),
                background_rms=rms(v[:4,pure]-BASE),real_l2=contrast(eps[:4].real,t[:4].real),
                loss_l2=rel_l2(eps[:4].imag,t[:4].imag))
    for threshold in (.15,.30,.45):
        hat=np.abs(v[1]-BASE)>=BASE*threshold
        ref=np.abs(u[1]-BASE)>=BASE*threshold
        idx=round(100*threshold)
        result[f'iou{idx}']=(hat&ref).sum()/(hat|ref).sum()
        result[f'vol{idx}']=hat.sum()/ref.sum()
        if idx==30:
            unit=(1.25*299792458e3/(3e9*np.sqrt(BASE)*24))**3
            result.update(ref_mm3=unit*ref.sum(),est_mm3=unit*hat.sum())
    return result

def cost(case,method):
    loc=TARGET/'trace'/f'{case}_{method}'
    m=json.loads(loc.with_suffix('.json').read_text())
    logs=[json.loads(l) for l in loc.with_suffix('.jsonl').read_text().splitlines()]
    agg=lambda k:sum(a.get(k,0) for a in m['train_ledgers'])
    p=m['prediction_checks']
    vals=[a['max_original_residual'] for z in logs for a in z['audits']]
    checks=[a['audit']['max_original_residual'] for a in p]
    assert max(vals+checks)<=3e-6
    assert sum(len(z['frequency_indices']) for z in logs)==72
    return dict(wall_s=m['wall_s'],cpu_s=m['cpu_s'],prediction_s=m['prediction_s'],
                prediction_cpu_s=m['prediction_cpu_s'],total_wall=m['wall_s']+m['prediction_s'],
                total_cpu=m['cpu_s']+m['prediction_cpu_s'],stop=m['stop'],attempts=m['candidates'],
                accepted=m['accepted'],failed=m['failed'],slots=m['attempted_frequency_slots'],
                field_rebuilds=agg('original_audit_calls'),forward_rhs=agg('forward_solve_rhs'),green_rhs=agg('green_apply_rhs'),
                jacobians=agg('jacobian_calls'),pred_rhs=sum(x['ledger'].get('forward_solve_rhs',0) for x in p),
                max_vie=max(vals+checks),max_s=max(x['audit']['main_spectral_norm_s'] for x in p),
                last_lambda=logs[-1]['lambda_in'],last_drop=logs[-1].get('drop',''))

def main():
    seal=json.loads((TARGET/'sealed.json').read_text())
    assert seal['complete'] and set(seal['files'])=={f'predictions/{c}_{m}.npz' for c in CASES for m in METHODS}
    with np.load(RUN/'legal/design.npz') as x: codes=x['codes']
    results,grid,params,extra,byfrequency=[],[],[],[],[]
    for case in CASES:
        with np.load(RUN/'vault'/f'{case}.npz') as file: v={k:file[k] for k in file}
        with np.load(RUN/'legal'/f'{case}.npz') as file:
            raw,sig=file['coded_70'],float(file['coded_sigma_70'])
        s=sig*np.sqrt(2)
        t,u=[np.stack([debye(v[k],f) for f in FREQ]) for k in ('theta12','theta24')]
        mask,roi,pure=v['mask24'],v['roi24'],v['fraction24']==0
        gamma=contract.load_states(codes,FREQ[4],v['tolerance'])
        h12=contract.held_probe_response(v['fine_s'][-1],gamma)
        h12proj=contract.held_probe_response(v['coarse_s'][-1],gamma)
        def held(name,value):
            return wave_metrics(name,value,v[name+'_70'],v[name+'_clean'],v[name+'_blank'],sig)
        base=dict(case=case,signal_h1=rms(v['h1_clean']-v['h1_blank'])/s,
                  signal_h2=rms(upper_triangle(v['h2_clean']-v['h2_blank']))/s,
                  project_h12_clean_sigma=rms(h12proj-h12)/s,
                  project_train_clean_sigma=rms(upper_triangle(v['coarse_coded']-v['coded_clean']))/s,
                  const_material_floor=rel_l2(t[:4].mean(axis=0)-BASE,t[:4]-BASE),
                  projection_mat24=rel_l2(expand(t[:4])-BASE,u[:4]-BASE),
                  target_vox=mask.sum(),roi_vox=roi.sum(),bg_vox=pure.sum())
        for h in ('h1','h2'):base.update(held(h,v['coarse_'+h]))
        grid.append(base)
        for m in METHODS:
            with np.load(TARGET/'predictions'/f'{case}_{m}.npz') as file: z={k:file[k] for k in file}
            eps=z['eps']
            row=dict(case=case,method=m,train_sigma=rms(upper_triangle(z['coded']-raw))/s,
                     train_clean_sigma=rms(upper_triangle(z['coded']-v['coded_clean']))/s,
                     h12_clean_sigma=rms(z['h12']-h12)/s)
            for h in ('h1','h2'):
                row.update(held(h,z[h]))
                assert row[h+'_count']=={'h1':768,'h2':240}[h]
                cleanerr=z[h]-v[h+'_clean']
                row[h+'_abs_rms']=rms(upper_triangle(cleanerr) if h=='h2' else cleanerr)
            for i,f in enumerate(FREQ):
                stat=dict(case=case,method=m,f_GHz=f,mat12=rel_l2(eps[i]-BASE,t[i]-BASE),
                          coded_clean_sigma=rms(upper_triangle(z['coded'][i]-v['coded_clean'][i]))/s if i<4 else row['h2_clean_sigma'],
                          h_clean_sigma=rms(z['h1'][i]-v['h1_clean'][i])/s if i<4 else row['h12_clean_sigma'])
                byfrequency.append(stat)
            row.update(material(eps,t,u,mask,roi,pure),**cost(case,m))
            results.append(row)
            if m=='ind':extra.append(dict(case=case,**held('h2',z['h2_flat'])))
            if m!='debye':continue
            np.testing.assert_allclose(eps,[debye(z['theta'],f) for f in FREQ],rtol=2e-12)
            for k,name in enumerate(('epsilon_inf','delta','sigma')):
                b=BASE if k==0 else 0
                est=z['theta'][k]
                ref=v['theta12'][k]
                fine=v['theta24'][k]
                up=expand(est)
                params.append(dict(case=case,field=name,l2=rel_l2(est-b,ref-b),
                                    fine_l2=rel_l2(up-b,fine-b),interior=rel_l2(up[mask]-b,fine[mask]-b),
                                    bg_rms=rms(up[pure]-b),true_special=fine[roi].mean(),
                                    est_special=up[roi].mean(),rmse_special=rms((up-fine)[roi]),
                                    true_peak=fine.max(),estimated_peak=est.max()))
    med=[]
    for method in METHODS:
        subset=[r for r in results if r['method']==method]
        med.append(dict(method=method,**{k:np.median([r[k] for r in subset]) for k in subset[0] if k not in ['case','method','stop','last_drop']}))
    write('b_scores.csv',results);write('b_medians.csv',med);write('b_grid.csv',grid)
    write('b_parameters.csv',params);write('b_flat.csv',extra);write('b_frequency.csv',byfrequency)
    for r in results+med:
        print(r.get('case','med'),r['method'],*[f'{r[k]:.4f}' for k in ['train_sigma','h1_sigma','h2_sigma','h12_clean_sigma','mat12','mat24','iou30','vol30','total_wall']])
TARGET=RUN
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--extra',action='store_true')
    if parser.parse_args().extra:TARGET=RUN/'extra'
    main()
