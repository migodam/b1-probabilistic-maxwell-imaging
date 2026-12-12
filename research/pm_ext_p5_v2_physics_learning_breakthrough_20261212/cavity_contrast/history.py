"""Optional, post-score comparison against archived prior endpoints. Never used in a solve."""
from grade import *
def run():
    metadata,p,_=sealed()
    assert read_json(BASE/'summary.json')['score_epoch_s']>=metadata['forecast_at_epoch_s']
    prior=Path(os.getenv('PM_CC_HISTORY',ROOT_DIR/'.artifacts'/BASE.parent.name/'cavity_response'))
    assert read_json(prior/'seal.json')['prediction_seal']
    rows=[]
    with np.load(prior/'predictions.npz',allow_pickle=False) as r:
        assert list(r['ids'])==OLD
        for i,obj in enumerate(OLD):
            for a,b in [('C0','C0'),('P','B'),('N','F')]:
                j=metadata['arms'].index(a);k=list(r['arms']).index(b)
                row=dict(object_id=obj,arm=a,history_arm=b)
                for field in ('x','u','h1','h2'):
                    row[field+'_max_gap']=float(np.max(abs(p[field][i,j]-r[field][i,k])))
                rows.append(row)
    save_csv(BASE/'history.csv',rows)
    print('REFERENCE',len(rows),{k:max(r[k] for r in rows) for k in list(rows[0])[3:]})
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
