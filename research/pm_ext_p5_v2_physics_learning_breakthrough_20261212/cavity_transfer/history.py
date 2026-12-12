"""Exposed objects only. Compare to prior restricted three-axis runs after current predictions have closed."""
from grade import *
def run():
    meta,p,_=sealed()
    assert read_json(BASE/'summary.json')['score_epoch_s']>=meta['forecast_at_epoch_s']
    assert read_json(BASE/'verification.json')['count']==60
    prior=Path(os.getenv('PM_TF_HISTORY',OUTPUT.parent/'cavity_moments'))
    s=read_json(prior/'seal.json')
    assert s['prediction_seal'] and s['ids'][:6]==OLD and s['arms']==['C0','N','D','B']
    z=read_npz(prior/'predictions.npz')
    ref=protected()
    rows=[]
    for i,obj in enumerate(OLD):
        assert np.array_equal(p['h2_code'][i],z['h2_code'][i])
        t=ref['truth_fine'][i]
        low=ref['truth'][i]
        def measure(v,j):
            def mats(x,y):
                valid=y>=.35;covered=x>=.35
                return np.linalg.norm(x-y)/np.linalg.norm(y),np.sum(valid&covered)/np.sum(valid|covered)
            f1,f2=mats(v['u'][i,j],t)
            r1,r2=mats(v['x'][i,j],low)
            h1=rms(v['h1'][i,j]-ref['h1_raw'][i])/(np.sqrt(2.)*HOLDOUT_SIGMA)
            h2=rms(upper(v['h2'][i,j]-ref['h2_raw'][i]))/(np.sqrt(2.)*HOLDOUT_SIGMA)
            return dict(fine_rel_l2=f1,fine_iou=f2,rel_l2=r1,iou=r2,h1=h1,h2=h2)
        for j,arm in enumerate(s['arms']):
            idx=meta['arms'].index(arm if arm in ('C0','N') else 'B')
            check=measure(p,idx)
            old=measure(z,j)
            changed={k:check[k]-old[k] for k in old}
            same=arm in ('C0','N')
            rows.append(dict(object_id=obj,reference=arm,new_arm=meta['arms'][idx],same_algorithm=same,
                **old,**{'diff_'+k:v for k,v in changed.items()},max_voxel=np.max(abs(z['u'][i,j]-p['u'][i,idx])),
                max_h1=np.max(abs(z['h1'][i,j]-p['h1'][i,idx])),max_h2=np.max(abs(z['h2'][i,j]-p['h2'][i,idx]))))
    save_csv(BASE/'history.csv',rows)
    print('Exposed-only comparison with independent previous runs',len(rows))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
