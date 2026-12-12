"""Score the 60 solver extensions separately from the frozen primary table."""
from core import *
import csv
from score import pair_metrics,extra_material
from design import HOLDOUT_SIGMA
from evaluate import material_metrics,holdout_metrics
from score_window import save_csv, Holdouts
from collections import Counter
from itertools import product


def run(work,output):
    out=work/'extended'
    ext=json.loads((out/'extended_seal.json').read_text())
    legal=read(work/'public.npz')
    planned=[p for p in jobs(legal['objects']) if p[3]==24]
    assert [key(*p[1:]) for p in planned]==ext['files'] and len(planned)==60
    score=read(work/'scoring.npz')
    cfg=json.loads((work/'config.json').read_text())
    model=build_model(cfg,legal)
    hold=Holdouts(cfg,read(work/'prediction_geometry.npz'))
    replay={'max_h1_abs':0.,'max_h2_abs':0.,'max_s_abs':0.,'max_train_abs':0.}
    volume=float(np.prod(np.diff(legal['axes'],axis=1)[:,0]))
    rows=[]
    with (output/'objects.csv').open() as x,(output/'empty_pad.csv').open() as y:
        old={r['observation_id']:r for r in list(csv.DictReader(x))+list(csv.DictReader(y))}
    for i,target,snr,k,b,arm in planned:
        name=key(target,snr,k,b,arm)
        values=read(out/(name+'.npz'))
        before=old[name]
        row=json.loads(str(values['receipt']))
        assert row['observation_id']==name
        x=values['x']
        s=z_to_s(model.forward(x)[0])[0]
        with np.load(work/'predictions'/(name+'.npz'),allow_pickle=False) as saved:
            gamma=legal['gamma'][saved['code_ids']]
        h1,h2=hold.waves(np.ascontiguousarray(x,dtype=np.float64).tobytes())
        for key0,a,b0 in [('max_h1_abs',h1,values['h1']),('max_h2_abs',h2,values['h2']),
                          ('max_s_abs',s,values['S']),('max_train_abs',load(s,ACTIVE4,gamma)[0],values['pred'])]:
            replay[key0]=max(replay[key0],float(np.max(abs(a-b0))))
            np.testing.assert_allclose(a,b0,rtol=1e-9,atol=1e-12)
        ref=score['truth'][i].ravel()
        fine=x.reshape(6,6,6).repeat(2,0).repeat(2,1).repeat(2,2).ravel()
        truefine=score['truth_fine'][i].ravel()
        row.update(material_metrics(x,ref,volume))
        row.update(extra_material(x,ref,volume))
        row.update({'fine_'+m:v for m,v in {**material_metrics(fine,truefine,volume/8),
                                             **extra_material(fine,truefine,volume/8)}.items()})
        for label in ('h1','h2'):
            g=upper if label=='h2' else np.asarray
            row.update(holdout_metrics(label,values[label],score,i,triangle=label=='h2'))
            pair_metrics(row,label,g(values[label]),g(score[label+'_raw'][i]),g(score[label+'_clean'][i]),
                         g(score[label+'_empty']),np.sqrt(2)*HOLDOUT_SIGMA)
        tr=values['trace']
        row['objective']=float(np.min(tr[:,1]))
        row['objective_last10_fraction']=1-row['objective']/float(np.min(tr[:-9,1]))
        for metric in ('rel_l2','fine_rel_l2','iou_30','h1_noisy_contrast_relative','h2_noisy_contrast_relative',
                       'h1_clean_contrast_relative','h2_clean_contrast_relative','fit_s','objective','decision_s'):
            row['at45_'+metric]=float(before[metric])
        row['acquisition_ok']=(before['acquisition_ok']=='True')
        row['end_to_end_s']=float(before['charged_s'])+row['fit_s']+row['predict_s']
        row['objective_drop_vs45']=1-row['objective']/row['at45_objective']
        rows.append(row)
    save_csv(output/'extended.csv',rows)
    independent=sorted(set(x['target'] for x in rows))
    by={(x['target'],x['snr'],x['arm']):x for x in rows}
    signs=np.array(list(product((-1,1),repeat=len(independent))))
    result=[]
    tags=['rel_l2','h1_noisy_contrast_relative','h2_noisy_contrast_relative','iou_30','fine_rel_l2',
          'h1_clean_contrast_relative','h2_clean_contrast_relative']
    for arm in ('random','empty','empty_pad','oracle'):
        for prefix,cap in (('at45_',45),('',90)):
            effects=[]
            joint=[]
            for target in independent:
                pair=[]
                for snr in SNRS:
                    c=by[target,snr,'cl'];ref=by[target,snr,arm]
                    pair.append([(ref[prefix+m]-c[prefix+m]) if m=='iou_30' else np.log(c[prefix+m]/ref[prefix+m]) for m in tags])
                effects.append(pair)
                joint.append(bool(np.max(np.array(pair)[:,:3])<=np.log1p(.05) and np.max(np.array(pair)[:,3])<=.02))
            d=np.mean(np.array(effects),axis=1)
            m=d.mean(0)
            result.append(dict(ref_arm=arm,cap=cap,pass5=sum(joint),l2_wins6=int((d[:,0]<0).sum()),
                               exact_p=float(np.mean(signs@d[:,0]/6<=m[0]+1e-14)),iou_loss=m[3],
                               **{f'{tag}_ratio':np.exp(m[j]) for j,tag in enumerate(tags) if tag!='iou_30'}))
    save_csv(output/'extended_contrasts.csv',result)
    summary=dict(wave_replay=replay,runs=len(rows),prefix_n_min=min(r['prefix_n'] for r in rows),timed_out=sum(r['fit_late'] for r in rows),
                 max_prefix_relative=max(r['prefix_objective_max_rel'] for r in rows),
                 max_state_residual=max(r['max_residual'] for r in rows),stops=dict(Counter(r['stop'] for r in rows)),
                 total_calls=sum(r['fit_calls'] for r in rows),run_s=ext['run_s'],workers=ext['workers'],
                 sum_fit_s=sum(r['fit_s'] for r in rows),sum_fit_cpu_s=sum(r['fit_cpu_s'] for r in rows),
                 sum_prediction_s=sum(r['predict_s'] for r in rows),median_fit_s=float(np.median([r['fit_s'] for r in rows])),
                 median_objective_drop_vs45=float(np.median([r['objective_drop_vs45'] for r in rows])),
                 median_last10_improvement=float(np.median([r['objective_last10_fraction'] for r in rows])))
    write_json(output/'extended_audit.json',summary)
    print(summary)
    for r in result:
        print(r['ref_arm'],r['cap'],*[round(r[k],6) for k in ('rel_l2_ratio','h1_noisy_contrast_relative_ratio',
            'h2_noisy_contrast_relative_ratio','iou_loss','exact_p','l2_wins6','pass5')])

if __name__=='__main__':
    run(WORK if len(sys.argv)==1 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
