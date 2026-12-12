"""Predeclared order on the eight independent validation objects. No formal input paths."""
from pathlib import Path
import json,csv,statistics,time
HERE=Path(__file__).resolve().parent
choices=('V64','V8','M64','M8','H')
grids={'V64':(64.,.25),'V8':(8.,.25),'M64':(64.,1.),'M8':(8.,1.),'H':(None,.25),'F':(None,1.)}
ids=tuple(f'{pre}_{i:02}' for pre in ('dev','fresh') for i in range(4))

def criteria(table,name):
    valid=True
    c=f=d=m=0
    ratios=[]
    for obj in ids:
        new=table[obj,name];old=table[obj,'C0']
        valid &= new['valid']==old['valid']=='True'
        a=lambda key:float(new[key])
        b=lambda key:float(old[key])
        waves=a('h1')<b('h1') and a('h2')<b('h2')
        fine=a('fine_l2')<=b('fine_l2') and a('fine_iou')>=b('fine_iou')
        coarse=a('coarse_l2')<=b('coarse_l2') and a('coarse_iou')>=b('coarse_iou')
        c+=int(waves and fine and coarse)
        f+=int(waves and fine)
        d+=int(waves)
        m+=int(fine and coarse)
        for key in ('h1','h2','fine_l2','fine_iou','coarse_l2'):
            score=lambda val:1.-val if key=='fine_iou' else val
            ratios.append((score(a(key))+1.e-12)/(score(b(key))+1.e-12))
    return dict(name=name,valid=valid,all=c,dual_fine=f,dual=d,morphology=m,
                worst=max(ratios),geometric=statistics.geometric_mean(ratios))
def rank(row):
    return (-row['all'],-row['dual_fine'],-row['dual'],-row['morphology'],row['worst'],row['geometric'],choices.index(row['name']))

def decide():
    with (HERE/'development.csv').open() as f:raw=list(csv.DictReader(f))
    table={(r['case'],r['name']):r for r in raw}
    assert len(raw)==len(table)==56
    assert set(table)=={(k,n) for k in ids for n in ('C0',*grids)}
    for name,pair in grids.items():
        for obj in ids:
            row=table[obj,name]
            assert (None if row['tau']=='fixed' else float(row['tau']),float(row['theta']))==pair
    rows=[criteria(table,n) for n in (*choices,'F')]
    allowed=sorted([r for r in rows if r['valid'] and r['name'] in choices],key=rank)
    best=allowed[0]['name']
    tau,theta=grids[best]
    if tau is None:w=next(r['name'] for r in allowed if grids[r['name']][0] is not None and grids[r['name']][1]==theta)
    else:w='F' if theta==1. else 'H'
    policy=dict(C0=['C0',None,1.],F=['F',None,1.],Z=['Z',tau,theta],D=['D',tau,theta],B=['B',tau,theta])
    if w!='F':policy['W']=['B',*grids[w]]
    arms=list(policy)
    schedule=[arms[i%len(arms):]+arms[:i%len(arms)] for i in range(6)]
    lock=dict(condition='p4_k20_s75_r2_l1',beta=0.,common_steps_each=6,penalty=8.,detail_steps=3,
              max_steps=3,budget=210.,reserve=30.,threshold=.35,arms=arms,schedule=schedule,
              selected=best,contrast=w,policy=policy)
    path=HERE/'LOCK.json'
    if path.exists():
        frozen=json.loads(path.read_text())
        assert frozen['selected']==best and frozen['policy']==policy and frozen['arms']==arms
        assert all(lock[k]==frozen[k] for k in lock)
    else:
        assert (HERE/'PLAN_ZH.md').exists()
        lock['created_utc_s']=time.time()
        path.write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n')
        with (HERE/'selection.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print('Policy',best,'counterfactual',w,flush=True)
    for row in rows:print(row)
if __name__=='__main__':decide()
