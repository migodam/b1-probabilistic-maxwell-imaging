"""Fixed coordinate-only comparison. No data, results or parameter search."""
from pathlib import Path
import json,csv,time
here=Path(__file__).resolve().parent
arms=['C0','N','L','B']
ids=[f'{prefix}_3d_{i+1:02}' for prefix in ('pmpc09','p5lf') for i in range(6)]
policy={k:[k,0. if k=='C0' else 8.,0. if k=='C0' else 1.,False] for k in arms}
plan=dict(ids=ids,condition='p4_k20_s75_r2_l1',seeds=list(range(14583200,14583206)),
          common_steps_each=6,detail_steps=3,beta=0.,budget=210.,reserve=30.,threshold=.35,
          arms=arms,policy=policy,schedule=[arms[i%4:]+arms[:i%4] for i in range(12)],
          damping=[8.,2.,.5],inr=dict(steps=64,seed=5121264,nparams=3745,width=48),
          polar_arms=['L','B'],polar_upper=4./(1.+4./3.),prior_factor=1./3.,
          curvature='(1+m/3)**4',holdout_rms=.0002,primary='B-C0',
          comparisons=['N-C0','L-C0','B-C0','B-N','B-L','N-L'])
assert all((here/f).is_file() for f in ['CLAIM_ZH.md','FREEZE_ZH.md','observations.csv'])
with (here/'observations.csv').open() as stream:
    rows=list(csv.DictReader(stream))
assert len({v['observation_id'] for v in rows})==len(rows)==36
assert [x['object_id'] for x in rows if x['condition']==plan['condition']]==ids
assert [int(x['seed']) for x in rows if x['condition']==plan['condition'] and x['seed']]==plan['seeds']
p=here/'LOCK.json'
if p.exists():
    old=json.loads(p.read_text())
    t=old.pop('created_utc_s')
    assert old==plan
else:
    t=plan['created_utc_s']=time.time()
    with p.open('x') as file:json.dump(plan,file,indent=2)
print('FROZEN',t,arms)
