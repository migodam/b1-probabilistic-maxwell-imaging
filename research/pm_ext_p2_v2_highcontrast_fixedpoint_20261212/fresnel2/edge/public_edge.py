"""Check published quantities with NumPy and the public material functions."""
from pathlib import Path
import csv,json,hashlib
from collections import defaultdict
import numpy as np
from anchor import quadratic,coefficients,verify
HERE=Path(__file__).resolve().parent
E=HERE/'evidence'
CASES={'TwoCubes':('target-01',1.35),'CubeSpheres':('target-03',1.6)}
def rows(name):
    with (E/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def one(items,**vals):
    out=[r for r in items if all(r[k]==v for k,v in vals.items())]
    assert len(out)==1,(vals,len(out))
    return out[0]
def validate():
    verify()
    checks=defaultdict(float)
    def check(label,a,b,tol=1.e-8):
        diff=abs(float(a)-float(b))
        assert diff<tol,(label,a,b)
        checks[label]=max(checks[label],diff)
    def mat(q,x,ref,rho):
        d=x-ref
        frac=ref/rho
        est=x>=.5
        interior=frac>=1-1.e-12
        background=frac<=1.e-12
        common=frac[est].sum()
        check('IoU',common/(frac.sum()+est.sum()-common),q['iou_in_box'])
        check('contrast',np.linalg.norm(d)/np.linalg.norm(ref),q['real_contrast_relative_l2'])
        if interior.any():check('interior',np.sqrt((d[interior]**2).mean()),q['inside_pure_real_permittivity_rmse'])
        if background.any():check('background',np.sqrt((x[background]**2).mean()),q['outside_pure_real_permittivity_rms_over_air'])
    traces=rows('trace');ledger=rows('training');results=rows('summary');clock=rows('clock')
    assert len(clock)==len(results)==8 and len(rows('slices'))==24 and len(rows('checkpoints'))==len(traces)
    order=sorted(clock,key=lambda s:float(s['start']))
    assert all(float(q['end'])<=float(p['start']) for q,p in zip(order,order[1:]))
    with np.load(E/'materials.npz') as z:
        assert len(z.files)==26
        for r in results:
            name,a=r['target'],r['arm']
            t,rho=CASES[name]
            x=z[t+'_second_'+a];ref=z[t+'_ref']
            assert x.shape==(24,24,24) and np.isfinite(x).all() and x.min()>=0 and x.max()<=7
            mat(r,x,ref,rho)
            for k,v in enumerate('xyz'):
                row=one(rows('slices'),target=name,arm=a,axis=v)
                index=int(np.floor((float(row['mm'])+80)*24/160))
                mat(row,np.take(x,index,axis=k),z[t+'_ref'+str(k)],rho)
            c=one(clock,target=name,arm=a)
            s=z[t+'_start']
            cfg=coefficients(z[t+'_warm'],s,float(c['coarse']),0. if a=='NoUniform' else 16.)
            for k,v in cfg.items():check('calibration',v,c[k])
            energy,_,_=quadratic(s.ravel(),cfg,np)(x.ravel())
            for field in ('interior','trust','uniform'):check('prior',energy[field+'_term'],r[field],1.e-7)
            base=.5*(5.e-5*(x*x).sum()+1.e-3*sum((np.diff(x,axis=k)**2).sum() for k in range(3)))/x.size
            raw=8.e-7*np.sum(x/(.04+x))
            check('total prior',base+raw+sum(energy.values()),r['prior'],1.e-7)
            events=[e for e in ledger if e['target']==name and e['arm']==a and e['phase']=='bounded'
                    and e['eligible']=='True']
            accepted=[e for e in events if e['accepted']=='True']
            assert min(events,key=lambda e:float(e['objective']))['id']==r['id']==accepted[-1]['id']
            assert float(r['wall'])<210 and all(float(e['wall'])<210. for e in events)
            assert max(float(r[k]) for k in ('train_max','readout_max'))<1.e-5
            assert len(accepted)==int(r['index'])+1
            assert all(float(a0['objective'])>float(b['objective']) for a0,b in zip(accepted,accepted[1:]))
            early=[q for q in traces if q['target']==name and q['arm']==a]
            assert [int(q['index']) for q in early]==[k for k in range(len(accepted)) if k in (0,1,3,6,10,len(accepted)-1)]
            for q in early:
                e=accepted[int(q['index'])]
                check('chosen time',q['wall'],e['wall'])
                check('chosen value',q['objective'],float(e['fit'])**2/2+float(e['prior']))
                assert q['id']==e['id']
            check('last TP',early[-1]['out_tp_rel'],r['out_tp_rel'])
            for group,length in [('cross_only',13),('in_pp',1),('in_tp',1),('out_tp',3),('out_pp',3)]:
                items=[v for v in rows('spectrum') if v['target']==name and v['arm']==a and v['group']==group]
                assert len(items)==length
                num=sum(int(q['n'])*float(q['rms'])**2 for q in items)
                den=sum(int(q['n'])*(float(q['rms'])/float(q['rel']))**2 for q in items)
                check('pooled waves',np.sqrt(num/den),r[group+'_rel'])
    for q in rows('paired'):
        method=one(results,target=q['target'],arm='Port-Cayley')
        check('primary difference',float(method['out_tp_rel'])-float(q['baseline_tp']),q['out_tp_rel'])
    for q in rows('matched'):
        left=one(traces,arm='Port-Cayley',index=q['index'],target=q['target'])
        right=one(traces,arm=q['comparison'],index=q['index'],target=q['target'])
        check('same index',float(left['out_tp_rel'])-float(right['out_tp_rel']),q['delta_tp'])
    for k,v in json.loads((E/'provenance.json').read_text()).items():
        if (HERE/k).is_file():assert hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v
    print('Verified',len(results),'fits and',len(traces),'readouts')
    print(json.dumps(checks,indent=1))
if __name__=='__main__':validate()

