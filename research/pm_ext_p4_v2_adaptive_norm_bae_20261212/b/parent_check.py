"""Post-seal equivalence check against the original bridge.fit_arm on 12 original packets."""
from common import *
from run import legal,output
from concurrent.futures import ProcessPoolExecutor
import argparse

def relative(a,b):
    return float(np.linalg.norm(np.ravel(a)-np.ravel(b))/max(np.linalg.norm(b),1e-20))

def init():
    global base,packets,setup
    tick=wall()
    packets={k:read(ED/'fit_packets'/(k+'.npz')) for k in ('paired_16','switch_error_16')}
    p=packets['paired_16']
    base=EmptyCalibratedModel(model(1.),p['z_empty_fine']-p['z_empty_coarse'])
    setup=wall()-tick

def one(r):
    token,i,scene=r['token'],r['i'],r['scene']
    case='paired_16' if scene=='exact' else 'switch_error_16'
    parent=packets[case]
    q=legal(token,1)
    assert str(parent['objects'][i])==r['object_id']
    for key,v in q.items():
        if key=='freq':
            assert v[0]==1.
        elif key in ('active','codes'):
            np.testing.assert_array_equal(v,parent[key])
        elif key=='gamma':
            np.testing.assert_array_equal(v[0],parent['gamma_characterized'][i])
        elif key in ('target_raw','empty_standard_raw'):
            np.testing.assert_array_equal(v[0],parent[key][i])
        else:
            np.testing.assert_array_equal(v[0],parent[key])
    same=bridge.fit_arm(base,parent,i,'native_5plus1',max_nfev=45,max_seconds=12.)
    fit=read(output(token,1,'v8'))
    receipt=json.loads(fit['receipt'].item())
    raw=dict(token=token,object_id=r['object_id'],case=case,worker=os.getpid(),identical_input=True,
         target_sigma_real=float(parent['target_sigma_real']),model_sigma_real=float(parent['model_sigma_real']),
         calibration_sigma_real=float(parent['calibration_sigma_real']),fit_sigma_real=same['fit_sigma_real'],
         nfev=same['nfev'],main_nfev=receipt['nfev'],stop=same['stop'],main_stop=receipt['stop'],
         seconds=same['seconds'],cpu=same['process_cpu_seconds'],setup=setup,in_budget=same['in_budget'],
         prefix_fallback=same['prefix_fallback'],x_rel=relative(fit['x'],same['x']),S_rel=relative(fit['S'][0],same['S']),
         train_rel=relative(fit['prediction'][0],same['prediction']))
    print('checked',case,i,raw['x_rel'],raw['seconds'],flush=True)
    return raw

def run(workers):
    if sys.platform=='linux':os.nice(10)
    t=wall()
    assert json.loads((OUT/'seal.json').read_text())['n']==216
    assert json.loads((OUT/'seal8.json').read_text())['n']==36
    tasks=[q for q in json.loads((OUT/'vault/mapping.json').read_text()) if q['scene'] in ('exact','legacy')]
    assert len(tasks)==12
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
            rows=list(pool.map(one,tasks))
    else:
        init();rows=list(map(one,tasks))
    current=list(csv.DictReader((OUT/'results/b_objects.csv').open(encoding='utf8')))
    archived=list(csv.DictReader((E/'evidence/e_closed75_phasor_endpoints.csv').open(encoding='utf8')))
    for q in rows:
        a=next(r for r in archived if r['object_id']==q['object_id'] and r['case']==q['case'])
        b=next(r for r in current if int(r['token'])==q['token'] and r['arm']=='v8' and r['budget']=='work45' and r['nfreq']=='1')
        for field in ('fit_sigma_real','target_sigma_real','calibration_sigma_real'):
            assert float(a[field])==q[field]
        q.update(archived_nfev=a['nfev'],archived_seconds=a['seconds'],archived_stop=a['stop'],
            archived_fallback=a['prefix_fallback'],archived_rel_l2=a['rel_l2'],main_rel_l2=b['rel_l2'],
            archived_h1_sigma=a['h1_noisy_rms_over_sigma'],archived_h2_sigma=a['h2_noisy_rms_over_sigma'],
            main_h1_sigma=b['h1_noisy_sigma'],main_h2_sigma=b['h2_noisy_sigma'])
    elapsed=wall()-t
    for q in rows:q['check_batch_wall']=elapsed
    write_csv(OUT/'results/b_parent_check.csv',rows)
    print('audit closed',len(rows),elapsed,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',choices=[1,2,3],type=int,default=1)
    run(ap.parse_args().workers)
