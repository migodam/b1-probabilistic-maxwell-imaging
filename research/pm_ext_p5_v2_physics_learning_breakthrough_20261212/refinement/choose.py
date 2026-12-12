"""One policy from independent validation only. Never optimize over replay or confirmation."""
from prefix import *
from datetime import datetime,timezone
import statistics
from validation import evaluate
Z=here/'evidence'
def choose():
    evaluate()
    rows=list(csv.DictReader((Z/'validation.csv').open()))
    values=[]
    for op,mode in [(0,'scaled'),(1,'fixed'),(1,'scaled')]:
        for n in (3,5,7):
            subset=[]
            for i in (1,3,5,7,9,0,2):
                device='cuda' if i%2 else 'mps'
                variant=f"m{op*100:03d}_{mode if i%2 else 'scaled'}_7"
                matched=[r for r in rows if r['backend']==device and r['run']==variant and int(r['idx'])==i and int(r['end'])==n]
                if len(matched)!=1:raise ValueError((device,i,variant,n,len(matched)))
                subset.extend(matched)
            row=dict(mapping=op,mode=mode,steps=n)
            for k in ('max_norm','fit','l2','coarse','fine','iou','h1','h2','cost'):
                a=[float(r[k]) for r in subset]
                row[k]=statistics.mean(a)
                row[k+'_80']=statistics.mean(a[:5])
                row[k+'_70']=statistics.mean(a[5:])
            row['waves']=sum(float(r['max_norm'])<=1 for r in subset)
            row['joint']=sum(int(r['success']) for r in subset)
            values.append(row)
    learned=[r for r in values if r['mapping']==1]
    lo=min(r['l2'] for r in learned)
    hi=max(r['coarse'] for r in learned)
    for r in values:
        r['excess']=max(0.,(r['l2']-lo)/.015-1.,(hi-r['coarse'])/.025-1.)
    slack=min(r['excess'] for r in learned)
    keep=[r for r in learned if r['excess']<=slack+1.e-11]
    best=min(r['max_norm'] for r in keep)
    pool=[r for r in keep if r['max_norm']<=best*1.025]
    chosen=min(pool,key=lambda r:(r['steps'],r['max_norm'],r['mode']))
    for r in values:r['chosen']=int(chosen is r)
    write_csv(Z/'selection.csv',values)
    n=chosen['steps']
    meta=dict(prefix=asdict(policy()),arms={'old':['C','P','L','A','CAL','RAW'],'new':['C','P','L','A'],'stress':['A']},
        plan=dict(fraction=1.,mode=chosen['mode'],trials=n,points=[k for k in (3,5) if k<n]),
        selection=chosen,primary=f'n{n}',independent_validation=[1,3,5,7,9,0,2],
        units='6 exposed and 6 separate new materials, paired 70/80, 5 exposed OOD compounds',
        estimates='all independent, rounded 2^-28, H1 and H2 never in solve',
        limits=dict(rel_l2=.30,iou_30=.70,H1=9,H2=12,seconds=80,ratio=3,alarm=2.5,saturation=5.49),
        state_tol=1e-5,readout='physical 24^3 forecast of the retained state',
        closed_at_utc=datetime.now(timezone.utc).isoformat())
    f=Z/'decision.json'
    if f.exists():
        a=json.loads(f.read_text())
        assert all(a[k]==v for k,v in meta.items() if k!='closed_at_utc')
    else:write_json(f,meta)
    print('chosen',chosen)
if __name__=='__main__':choose()
