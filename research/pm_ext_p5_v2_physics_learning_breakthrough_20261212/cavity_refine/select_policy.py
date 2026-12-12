"""Select only on the eight independent procedural samples, then freeze before loading the public benchmark."""
from pathlib import Path
import statistics,json,csv,time
HERE=Path(__file__).resolve().parent
def rows(path):
    with (HERE/path).open() as f:return list(csv.DictReader(f))
def f(r,k):return float(r[k])
def loss(r):return f(r,'h1')*f(r,'h2')*(1.-f(r,'iou'))
def summarize(data,field,v):
    choices=[x for x in data if x['arm']=='B' and float(x[field])==v]
    control=[x for x in data if x['arm']=='C' and (field=='penalty' or float(x[field])==v)]
    assert len(control)==len(choices)==4
    assert all(c['case']==b['case'] for c,b in zip(control,choices))
    res=dict(value=v,dual=sum(all(f(b,k)<f(c,k) for k in ['h1','h2']) for c,b in zip(control,choices)),
         iou=sum(f(b,'iou')>=f(c,'iou') for c,b in zip(control,choices)),
         loss=statistics.geometric_mean([loss(r) for r in choices])**(1./3.),
         relative=statistics.geometric_mean([loss(b)/loss(c) for c,b in zip(control,choices)])**(1./3.))
    if field=='beta':
        allrows=[r for r in data if float(r['beta'])==v]
        res['mean_l2']=statistics.median(f(r,'l2mean') for r in control)
        res['numerical']=all(f(r,'max_kkt')<=1e-5 and f(r,'mass')<1e-9 and f(r,'charged_s')<210 for r in allrows)
    return res

def choose():
    first=[summarize(rows('development.csv'),'penalty',v) for v in (8.,64.)]
    penalty=min(first,key=lambda r:(-r['dual'],-r['iou'],r['relative']))['value']
    assert penalty==8.
    second=[summarize(rows('development2.csv'),'beta',v) for v in (0.,1.)]
    allowed=[r for r in second if r['numerical'] and r['mean_l2']<=1.1*second[0]['mean_l2']]
    beta=min(allowed,key=lambda r:(-r['dual'],-r['iou'],r['loss']))['value']
    config=dict(arms=['C','D','B']+(['C0'] if beta>0. else []),condition='p4_k20_s75_r2_l1',budget=210.,readout_reserve=30.,
                common_steps_each=6,detail_steps=3,beta=beta,penalty=penalty,first=first,second=second,
                guide='B Fourier SiLU shared INR and D trilinear, same 12-cubed PEC')
    lock=HERE/'LOCK.json'
    if lock.exists():
        before=json.loads(lock.read_text())
        del before['frozen_epoch_s']
        assert config==before
    else:
        assert (HERE/'FREEZE_ZH.md').is_file()
        config['frozen_epoch_s']=time.time()
        lock.write_text(json.dumps(config,ensure_ascii=False,indent=2))
    print(json.dumps(config,ensure_ascii=False,indent=2))
if __name__=='__main__':choose()
