"""Record the rules using only developer materials. No target reads or target-driven decisions."""
from ports import *
import datetime
def freeze():
    p=E/'lock.json'
    assert not p.exists()
    for idx in range(1,6):assert (J/f'val/dev{idx}/summary.csv').is_file()
    pairs=[]
    for i in (4,5):
        case=J/f'val/dev{i}/val0000_70_A.npz'
        with np.load(case) as d:pairs.append(dict(d))
    for k in ('coarse_x','coarse_fit','coarse_h1','coarse_h2'):
        assert np.array_equal(pairs[0][k],pairs[1][k])
    assert np.array_equal(pairs[0]['history'][:8],pairs[1]['history'][:8])
    policy=json.loads((E/'dev5.json').read_text())
    write_json(E/'policy.json',policy)
    write_json(p,dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        policy=policy,model='final200',training=dict(train=200,val=25,steps=1500,batch=8,every=30,device='mps',seed=5121202),
        arms=['C','INIT','A','CAL','RAW'],endpoints=['seed','six','coarse','fine'],primary='fine',
        controls=['PM','Fisher'],snrs=[70,80],rule='All arms on a given target and SNR use the same backend, assigned only by capacity. No transfer of material estimates.',
        backend=['mps','cuda'],selection='mean validation relative material error minus 0.25 mean coarse IoU at each eligible checkpoint',
        limits=dict(rel_l2=.30,iou_30=.70,h1=9,h2=12,t=80,ratio=3),alert='fit_sigma > 2.5 or peak >= 5.49',
        cohorts=dict(train=200,val=25,ood=5),development=['dev1','dev2','dev3','dev4','dev5']))
if __name__=='__main__':freeze()
