"""Validate every fit and every requested prediction before opening local labels."""
import sys,csv,json
import numpy as np
from pathlib import Path
from packet_edge import CACHE,EVID,select,sha,HERE
from anchor import quadratic,coefficients
from verify2 import SOURCE,training,from_physical,keyed,j,checkseal,checkread,score,independent_readout
from evaluate import Measured,flat,readout_info,read as readcsv
OUT=CACHE/'official'
CASES={'target-01':'TwoCubes','target-03':'CubeSpheres'}
ARMS=('Port-Cayley','LM','Cayley','NoUniform')
def put(stem,records):
    with (EVID/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader();w.writerows(records)
def jobs(p,r,a):
    valid=[q for q in r['history'] if q.get('phase')=='bounded' and q.get('accepted')]
    assert valid[-1]['id']==r['best']['id']
    for i,e in enumerate(valid):
        last=i==len(valid)-1
        if i in (0,1,3,6,10) or last:
            yield (p if last else p.parent/(a+'@'+str(i))),i,e,last
def fitcheck(t,a):
    p=OUT/t/a
    checkseal(p/'fit_seal.json')
    cfg=j(p/'manifest.json')
    assert cfg['hashes']==j(EVID/'provenance.json')=={k:sha(v) for k,v in select().items()}
    assert cfg['arm']==a and ('T4' in cfg['device']['gpu'] or 'L4' in cfg['device']['gpu'])
    r=j(p/'receipt.json');h=r['history'];opt=r['options']
    assert r['target']==t and r['arm']==('Port-Cayley' if a=='NoUniform' else a)
    assert opt['fine']==12 and opt['budget']==210 and opt['angular']==opt['tv']==opt['amplitude']==0
    assert not opt['pilot'] and r['best']['wall']<210.
    assert all(u['wall']<=v['wall'] for u,v in zip(h,h[1:]))
    residual={(z['n'],z['id']):np.array(z['original']) for z in j(p/'residuals.json')}
    for q in h:
        if 'fit' not in q:continue
        c=residual[(q['n'],q['id'])]
        assert c.shape==(5 if q['n']==12 else 13,117)
        assert np.isfinite(c).all() and c.min()>=0 and c.max()==q['resmax']<=1.e-5
        if q['accepted']:assert q['wall']<210 and q['eligible']
    with np.load(p/'sealed.npz') as z:
        arr=z['proposals'].astype(float)
        x=z['chi'].astype(float)
        field=z['fit_wave']
        assert arr.min()>=0 and arr.max()<=7 and np.isfinite(arr).all()
        assert np.array_equal(arr[r['best']['id']],x)
    seed=[q['id'] for q in h if q.get('phase')=='seed' and q.get('accepted')]
    assert len(seed)==4
    calib=arr[seed]
    coarse=[q for q in h if q['n']==12 and q.get('accepted')][-1]
    props=coefficients(calib[0],calib[-1],coarse['fit'],0. if a=='NoUniform' else 16.)
    rec=next(q for q in h if q['event']=='anchor')
    assert all(np.isclose(rec[k],v,atol=1e-12,rtol=1.e-8) for k,v in props.items())
    prior=quadratic(calib[-1].ravel(),props,np)
    trials=[q for q in h if q.get('phase')=='bounded' and q.get('eligible')]
    assert np.array_equal(arr[trials[0]['id']],calib[-1])
    assert min(trials,key=lambda q:q['objective'])['id']==r['best']['id']
    for q in trials:
        v=arr[q['id']]
        terms,_,_=prior(v)
        assert all(np.isclose(q[k],z,atol=5.e-8,rtol=2.e-5) for k,z in terms.items())
        raw=.5*(opt['ridge']*np.sum(v*v)+opt['smooth']*sum(np.sum(np.diff(v,axis=k)**2) for k in range(3)))/v.size
        raw+=opt['lzero']*np.sum(v/(v+opt['sigma']))
        assert abs(raw+sum(terms.values())-q['prior'])<1.e-7
        assert abs(.5*q['fit']**2+q['prior']-q['objective'])<1.e-11
    k,y,_=training(t)
    assert abs(score(from_physical(field,k),y)-r['best']['fit'])<1.e-9
    return cfg,r,calib,props
def check():
    stamps=[];links=[];mapping=[];clock=[]
    registered=j(OUT/'edge_manifest.json')
    for t in CASES:
        seed=None
        for a in ARMS:
            p=OUT/t/a
            cfg,r,calib,props=fitcheck(t,a)
            if seed is None:seed=calib
            assert np.array_equal(seed,calib)
            assert registered[t+'/'+a]==sha(p/'fit_seal.json')
            for folder,index,record,last in jobs(p,r,a):
                checkread(folder,record['id'])
                keyed(folder,t,False)
                links.append(dict(target=CASES[t],arm=a,index=index,id=record['id'],final=last,
                                  material=sha(p/'sealed.npz'),readout=sha(folder/'readout_seal.json')))
            stamps.append((cfg['start'],cfg['end']))
            clock.append(dict(target=CASES[t],arm=a,gpu=cfg['device']['gpu'].splitlines()[-1],start=cfg['start'],
                              end=cfg['end'],body=r['wall'],cpu=r['cpu'],pick=r['best']['wall'],stop=r['stop'],**props))
            mapping.extend(dict(target=CASES[t],arm=a,**z) for z in independent_readout(p,t))
    stamps.sort()
    assert all(b<=c for (_,b),(c,_) in zip(stamps,stamps[1:]))
    assert len({r['gpu'].split(',')[0] for r in clock})==1
    seals={}
    for f in OUT.rglob('*_seal.json'):
        checkseal(f)
        seals[str(f.relative_to(OUT))]=dict(hash=sha(f),files=j(f))
    assert len(seals)==8+len(links)
    (EVID/'seals.json').write_text(json.dumps(seals,indent=1)+'\n')
    put('checkpoints',links);put('instrument',mapping);put('clock',clock)
    print('verified',len(stamps),len(links),len(seals))
def summary():
    check()
    from fresnel_geometry_score import FRAMES,nominal_fraction,_section,_voxel_metrics
    table=[];points=[];training_rows=[];slices=[];angles=[];tones=[];materials={}
    old=readcsv(HERE.parent/'evidence/summary.csv')
    for t,name in CASES.items():
        meas=Measured(t)
        truth=nominal_fraction(name,24,160.)
        rho=FRAMES[name]['epsilon']-1
        materials[t+'_ref']=rho*truth
        for a in ARMS:
            p=OUT/t/a
            r=j(p/'receipt.json')
            h=r['history']
            with np.load(p/'sealed.npz') as z:
                material=z['chi'].astype(float)
                arr=z['proposals'].astype(float)
            who=dict(target=name,arm=a)
            scale=next(q for q in h if q['event']=='anchor')
            materials[t+'_second_'+a]=material
            boot=next(q for q in h if q.get('phase')=='bounded' and q.get('accepted'))
            materials[t+'_start']=arr[boot['id']]
            first=next(e for e in h if e.get('phase')=='seed' and e.get('accepted'))
            materials[t+'_warm']=arr[first['id']]
            for q in h:
                training_rows.append(dict(**who,**flat(q)))
            for candidate,i,e,last in jobs(p,r,a):
                values,by_freq=meas.score(candidate)
                local=arr[e['id']]
                rec=dict(**who,index=i,wall=e['wall'],id=e['id'],final=last,fit=e['fit'],objective=e['objective'],
                    prior=e['prior'],peak=local.max(),mass=local.sum(),trust=e['trust_term'],uniform=e['uniform_term'],
                    interior=e['interior_term'],nonzero=np.count_nonzero(local),**values,
                    **_voxel_metrics(local,rho,truth,(160/24)**3),**readout_info(candidate))
                points.append(rec)
                if not last:continue
                assert np.array_equal(local,material)
                tones.extend(dict(**who,**entry) for entry in by_freq)
                angles.extend(meas.directions(p,who))
                row=dict(**rec,phase='second',stop=r['stop'],elapsed=r['wall'],cpu=r['cpu'],
                    amplitude=scale['amplitude'],separation=scale['separation'],scale=scale['scale'],
                    core=scale['uniform'],train_max=max(q.get('resmax',0) for q in h),
                    reciprocal_max=max(q.get('reciprocal_max') or 0 for q in h),
                    audit_seconds=sum(q.get('audit_seconds',0) for q in h))
                table.append(row)
                print(name,a,*(round(row[k],6) for k in ('fit','out_tp_rel','real_contrast_relative_l2','iou_in_box','elapsed')))
                for ax,coordinate in enumerate(FRAMES[name]['slices_mm']):
                    f,section,line=_section(name,local,160.,ax,coordinate)
                    materials[t+'_ref'+str(ax)]=rho*f
                    materials[t+'_line'+str(ax)]=line
                    slices.append(dict(**who,axis='xyz'[ax],mm=coordinate,**_voxel_metrics(section,rho,f,(160/24)**2)))
    prior=readcsv(HERE.parent/'evidence/history.csv')
    compare=[];paired_steps=[];coverage=[]
    for name in CASES.values():
        rows={r['arm']:r for r in table if r['target']==name}
        rows['prior Port-Cayley']=next(r for r in old if r['target']==name and r['arm']=='Port-Cayley')
        rows['V8']=next(r for r in prior if r['target']==name and r['arm']=='dbim_continuation' and r['origin']=='V8')
        left=rows['Port-Cayley']
        for label,right in rows.items():
            if label=='Port-Cayley':continue
            if label in ARMS:
                def stepmap(a):return {r['index']:r for r in points if r['arm']==a and r['target']==name}
                z,y=stepmap('Port-Cayley'),stepmap(label)
                for i in sorted(set(z)&set(y)):
                    paired_steps.append(dict(target=name,comparison=label,index=i,tp_left=z[i]['out_tp_rel'],
                              tp_right=y[i]['out_tp_rel'],delta_tp=z[i]['out_tp_rel']-y[i]['out_tp_rel'],
                              delta_fit=z[i]['fit']-y[i]['fit'],left_wall=z[i]['wall'],right_wall=y[i]['wall']))
                for kind in ('TP-Tx','Rx'):
                    def ang(a):return {(e['az'],e['polar']):e['relative'] for e in angles
                        if e['target']==name and e['arm']==a and e['kind']==kind}
                    first,other=ang('Port-Cayley'),ang(label)
                    assert set(first)==set(other) and len(first)==(81 if kind=='TP-Tx' else 36)
                    values=np.array([first[k]-other[k] for k in first])
                    coverage.append(dict(target=name,reference=label,kind=kind,n=len(values),
                           lower=int((values<0).sum()),median=float(np.median(values))))
            obs=('fit','out_tp_rel','out_pp_rel','real_contrast_relative_l2','iou_in_box')
            compare.append(dict(target=name,reference=label,
                  **{k:float(left[k])-float(right[k]) for k in obs},baseline_tp=float(right['out_tp_rel'])))
    for t,name in CASES.items():
        shared=[r for r in points if r['target']==name and r['index']==0]
        assert len(shared)==4 and max(q['out_tp_rel'] for q in shared)-min(q['out_tp_rel'] for q in shared)<1.e-5
    for key,records in [('summary',table),('training',training_rows),('trace',points),('spectrum',tones),('slices',slices),
                        ('directions',angles),('paired',compare),('matched',paired_steps),('coverage',coverage)]:
        put(key,records)
    np.savez_compressed(EVID/'materials.npz',**materials)
    times=[]
    for line in (CACHE/'edgeRun.log').read_text().splitlines():
        z=line.split()
        if z and z[0]=='end':times.append(dict(task=z[1],returncode=z[2],seconds=z[3]))
    assert len([q for q in times if q['returncode']=='0'])==10
    put('processes',times)
if __name__=='__main__':
    if sys.argv[1:] == ['score']:summary()
    elif sys.argv[1:] == ['check']:check()
    elif sys.argv[1:] == ['status']:
        for t in CASES:
            for a in ARMS:
                if (OUT/t/a/'fit_seal.json').is_file():
                    cfg,r,_,prop=fitcheck(t,a)
                    print(t,a,r['wall'],r['stop'],r['best']['fit'],prop)
    else:raise SystemExit('Use status, check or score')

