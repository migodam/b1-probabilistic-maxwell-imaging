"""Only for post-seal comparison. Verify two independent C0 reconstructions and count threshold errors."""
from direct import *
from collections import Counter

def run():
    other=Path(os.getenv('P5R_OUT',OUT.parent))
    primary=read_json(other/'seal.json')
    supplement=read_json(OUT/'seal.json')
    assert primary['prediction_seal'] and supplement['prediction_seal']
    assert primary['lock']['beta']==1. and supplement['lock']['beta']==0.
    with np.load(other/'predictions.npz',allow_pickle=False) as a,np.load(OUT/'predictions.npz',allow_pickle=False) as b:
        assert list(a['ids'])==list(b['ids'])==IDS
        i=list(a['arms']).index('C0')
        j=list(b['arms']).index('C0')
        diff={k:float(np.max(abs(a[k][:,i]-b[k][:,j]))) for k in ('x','u','h1','h2')}
        volumes=b['u']
    with np.load(DATA/'sealed.npz',allow_pickle=False) as f:truth=f['truth_fine']
    with (HERE/'trajectory.csv').open() as f:trace=list(csv.DictReader(f))
    results=[]
    for i,obj in enumerate(IDS):
        for j,arm in enumerate(ARMS):
            t=truth[i]>=.35;x=volumes[i,j]>=.35
            trials=[t for t in trace if t['arm']==arm and t['object_id']==obj]
            records=Counter()
            for step in trials:
                if step['stage']=='details':records[f"detail_{step['attempt']}_{step['accepted']}"]+=1
                if step['stage']=='mean':records[f"mean{step['n']}_{step['accepted']}"]+=1
            take=lambda key:records[key]
            results.append(dict(object_id=obj,arm=arm,tp=int((t&x).sum()),fp=int((x&~t).sum()),fn=int((t&~x).sum()),
                            mean6_ok=take('mean6_True'),mean12_ok=take('mean12_True'),
                            first_ok=take('detail_0_True'),first_reject=take('detail_0_False'),
                            quarter_ok=take('detail_1_True'),quarter_reject=take('detail_1_False')))
    save_csv(HERE/'audit_pair.csv',results)
    out=dict(epoch_s=epoch(),max_C0_replay_difference=diff)
    write_json(HERE/'audit_pair.json',out)
    print(out)
if __name__=='__main__':run()
