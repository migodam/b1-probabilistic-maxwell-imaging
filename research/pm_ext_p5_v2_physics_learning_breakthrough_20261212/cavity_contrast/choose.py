"""Exact deterministic ranking of the six planned policies. No formal measurements."""
from pathlib import Path
import csv,json,statistics,time
HERE=Path(__file__).resolve().parent
grid={f'L{p}'+('full' if a==1. else 'half'):(float(p),a) for p in (8,2,32) for a in (1.,.5)}
cases=tuple(f'{p}_{j:02}' for p in ('dev','fresh') for j in range(4))
def rank(table,name):
    all_ok=dual=morph=0
    valid=True
    ratios=[]
    for case in cases:
        row=table[case,name];ref=table[case,'C0']
        assert (float(row['penalty']),float(row['amplitude']))==grid[name]
        valid &= row['valid']==ref['valid']=='True'
        a=lambda k:float(row[k])
        b=lambda k:float(ref[k])
        good_wave=a('h1')<b('h1') and a('h2')<b('h2')
        good_shape=all(a(k+'_l2')<=b(k+'_l2') and a(k+'_iou')>=b(k+'_iou') for k in ('coarse','fine'))
        dual+=int(good_wave);morph+=int(good_shape);all_ok+=int(good_wave and good_shape)
        for k in ('h1','h2','fine_l2','fine_iou'):
            obj=lambda val:(1.-val if k=='fine_iou' else val)+1e-12
            ratios.append(obj(a(k))/obj(b(k)))
    return dict(name=name,valid=valid,all=all_ok,dual=dual,morphology=morph,
                worst=max(ratios),geometric=statistics.geometric_mean(ratios))
def key(r):
    return (-r['all'],-r['dual'],-r['morphology'],r['worst'],r['geometric'],list(grid).index(r['name']))
def decide():
    with (HERE/'development.csv').open() as f:raw=list(csv.DictReader(f))
    table={(r['case'],r['name']):r for r in raw}
    assert len(raw)==len(table)==56 and set(table)=={(o,a) for o in cases for a in ('C0',*grid)}
    results=[rank(table,name) for name in grid]
    order=sorted([r for r in results if r['valid']],key=key)
    assert order,'No development candidate met validity criteria'
    best=order[0]['name'];p,a=grid[best]
    policy=dict(C0=['C0',0.,0.,False],P=['P',8.,.25,False],N=['B',p,a,False],
                Z=['Z',p,0.,True],D=['D',p,a,True],B=['B',p,a,True])
    if (p,a)!=(8.,1.):policy['F']=['B',8.,1.,False]
    arms=list(policy)
    ids=[f'{t}_3d_{i+1:02}' for t in ('pmpc09','p5cc') for i in range(6)]
    schedule=[arms[i%len(arms):]+arms[:i%len(arms)] for i in range(12)]
    lock=dict(ids=ids,condition='p4_k20_s75_r2_l1',seeds=list(range(13847100,13847106)),beta=0.,
          common_steps_each=6,detail_steps=3,budget=210.,reserve=30.,threshold=.35,arms=arms,
          schedule=schedule,selected=best,policy=policy)
    path=HERE/'LOCK.json'
    if path.exists():
        frozen=json.loads(path.read_text())
        assert all(frozen[k]==v for k,v in lock.items())
    else:
        assert (HERE/'PLAN_ZH.md').exists() and (HERE/'CLAIM_ZH.md').exists()
        lock['created_utc_s']=time.time()
        path.write_text(json.dumps(lock,indent=2)+'\n')
        with (HERE/'selection.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(results)
    print('SELECTED',best,arms)
    for r in results:print(r)
if __name__=='__main__':decide()
