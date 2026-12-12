"""Analyze only non-test development evidence. Never import the benchmark scorer."""
from ports import *
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def collect():
    runs=[];checkpoints=[];metrics=[]
    for name in ['pilot20','mid50','final200']:
        src=J/'models'/name
        if not (src/'clock.json').exists():continue
        cost=json.loads((src/'clock.json').read_text())
        vals=rows(src/'validation.csv')
        assert len(vals)==cost['val']
        for key in ['rel_l2','iou']:
            for label,count in [('all',len(vals)),('common',5)]:
                cost[label+'_'+key]=float(np.mean([float(v[key]) for v in vals[:count]]))
        runs.append(cost)
        checkpoints.extend(dict(name=name,**r) for r in rows(src/'training.csv'))
        metrics.extend(dict(name=name,**r) for r in vals)
    write_csv(E/'learning.csv',runs)
    write_csv(E/'learning_curves.csv',checkpoints)
    write_csv(E/'learning_val.csv',metrics)
    variants=[]
    for i in range(1,6):
        tag='dev'+str(i)
        src=J/'val'/tag
        detail=json.loads(next(src.glob('*.json')).read_text())
        for d in rows(src/'summary.csv'):
            variants.append(dict(tag=tag,model=detail['machine']['model'],**d))
    write_csv(E/'development.csv',variants)
if __name__=='__main__':collect()
