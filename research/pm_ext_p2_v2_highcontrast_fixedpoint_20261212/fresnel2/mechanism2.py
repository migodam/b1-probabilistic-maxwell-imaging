"""Timing, matched-step and direction diagnostics for preselected comparisons."""
import numpy as np
from verify2 import TARGETS,ARMS,OUT,read,write,j,verify_all

PAIRS=(('Port-Cayley','Cayley'),('Port-CIE','Soft-CIE'),('Port-Cayley','LM'),('Port-CIE','LM'),
       ('Port-Cayley','NoTV'),('Port-Cayley','NoGroup'),('Port-Cayley','NoCap'),('Port-Cayley','Plain'))
FULL=PAIRS+(('Port-Cayley','Native'),('Port-CIE','Native'),('LM','Native'))
def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20))
def angle(a,b):
    a=a.ravel();b=b.ravel()
    return float(np.degrees(np.arccos(np.clip((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1.,1.))))
def diagnostics():
    verify_all()
    materials=[];views=[]
    all_rows=read('directions')
    for t,nm in zip(TARGETS,('TwoCubes','CubeSpheres')):
        data={}
        for a in ARMS[1:]:
            p=OUT/t/a
            r=j(p/'receipt.json')
            h=[q for q in r['history'] if q.get('phase')=='bounded']
            with np.load(p/'sealed.npz') as z:
                arr=z['proposals'].astype(float)
                states=[arr[q['id']] for q in h if q.get('accepted')]
            direct=next(q for q in h if q.get('event')=='direction')
            first=next(q for q in h if q.get('event')=='trial')
            data[a]=(states,direct,first,arr[first['id']])
        for a,b in PAIRS:
            aa,da,fa,xa=data[a]
            bb,db,fb,xb=data[b]
            common=min(len(aa),len(bb))-1
            diff=relative(aa[0],bb[0])
            if b not in ('NoCap','Plain'):assert diff==0.
            if b not in ('NoCap','Plain','NoGroup'):
                assert abs(da['source_metric_rms']-db['source_metric_rms'])<1e-7
            assert common>=1
            split_at=next((j for j,(x,y) in enumerate(zip(aa,bb)) if not np.array_equal(x,y)),None)
            materials.append(dict(target=nm,arm=a,reference=b,start=diff,first_different_accepted=split_at,first_trial=relative(xa,xb),
                    first_trial_angle=angle(xa-aa[0],xb-bb[0]),left_passed=fa['accepted'],right_passed=fb['accepted'],
                    first_accepted=relative(aa[1],bb[1]),first_accept_angle=angle(aa[1]-aa[0],bb[1]-bb[0]),
                    gradient_angle_open=da['angle_open'],gradient_relative_open=da['relative_change_open'],
                    source_rms_left=da['source_metric_rms'],source_rms_right=db['source_metric_rms'],
                    final=relative(aa[-1],bb[-1]),common=common,at_common=relative(aa[common],bb[common])))
        for a,b in FULL:
            for coord,total in [('TP-Tx',81),('Rx',36)]:
                def slice0(key):
                    chosen=[r for r in all_rows if r['target']==nm and r['arm']==key and r['kind']==coord]
                    assert len(chosen)==total and sum(int(e['n']) for e in chosen)==6561
                    assert abs(sum(float(e['fraction_of_total_error']) for e in chosen)-1.)<1e-9
                    return {(r['az'],r['polar']):float(r['relative']) for r in chosen}
                aa,bb=slice0(a),slice0(b)
                assert set(aa)==set(bb)
                keys=sorted(aa)
                delta=np.array([aa[k]-bb[k] for k in keys])
                views.append(dict(target=nm,arm=a,reference=b,kind=coord,n=total,
                      lower=int((delta<0).sum()),equal=int((delta==0).sum()),higher=int((delta>0).sum()),
                      median=np.median(delta),q10=np.quantile(delta,.1),q90=np.quantile(delta,.9),
                      minimum=delta.min(),maximum=delta.max()))
    write('proposal_effects',materials)
    write('direction_pairs',views)

if __name__=='__main__':diagnostics()

