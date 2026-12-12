"""Audit secondary-device controls before GT opens. Score only after the primary seal."""
from ports import *
import argparse
def controls():
    group=J/'hardware_cuda'
    arms=json.loads((E/'lock.json').read_text())['arms']
    for name in TARGETS[:1]:
        for sn in (70,80):
            for arm in arms:yield group,group/f'{name}_{sn}_{arm}.npz','cuda'
    for name in TARGETS[1:5]:
        for sn in (70,80):
            yield J/'hardware_mps',J/'hardware_mps'/f'{name}_{sn}_C.npz','mps'
def audit():
    manifest=[];bits=[]
    lock=json.loads((E/'lock.json').read_text())
    for group,p,backend in controls():
        rec=json.loads(p.with_suffix('.json').read_text())
        assert rec['backend']==backend and rec['policy']==lock['policy'] and rec['machine']['model']==lock['model']
        assert p.stem==f"{rec['name']}_{rec['snr']}_{rec['arm']}"
        assert set(rec['endpoints'])==set(lock['endpoints'])
        maxerr=max(v['pde'] for vs in rec['audit'] for v in vs)
        assert maxerr<=1.e-5
        assert all(t['pde']<=1.e-5 and (t['kind']=='transport' or not t['accept'] or t['loss']<t['before']) for t in rec['steps'])
        with np.load(p) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            assert z['history'].shape==(11,1728)
            for st,q in rec['endpoints'].items():
                x=z[st+'_x'];m=z[st+'_material']
                assert m.min()>=0 and m.max()<=5.5 and x.min()>=0 and x.max()<=5.5
                if len(m)==24:assert np.max(abs(x-mean12(m)))<1.e-11
                else:assert np.array_equal(m,x)
                assert q['readout_error']<=1.e-5
                for field,shape in [('fit',(4,24,4,4)),('h1',(4,24,2,4)),('h2',(24,4,4))]:
                    assert z[st+'_'+field].shape==shape
            if rec['arm']=='CAL':
                with np.load(group/p.name.replace('_CAL.','_A.')) as ref:
                    assert set(z.files)==set(ref.files)
                    for k in z.files:
                        bits.append(dict(snr=rec['snr'],field=k,relative=rel(z[k],ref[k]),
                           bit=int(z[k].dtype==ref[k].dtype and z[k].tobytes()==ref[k].tobytes())))
        manifest.append(dict(backend=backend,name=p.name,arm=rec['arm'],n_points=len(rec['endpoints']),
           job_s=rec['job_s'],job_cpu=rec['job_cpu'],pde=maxerr,hardware=rec['machine']['hardware'],torch=rec['machine']['torch']))
    assert len(manifest)==18 and len(bits)>0
    write_csv(E/'additional_jobs.csv',manifest)
    write_csv(E/'calibration_additional.csv',bits)
    write_json(E/'additional_seal.json',dict(complete=True,count=len(manifest),points=sum(m['n_points'] for m in manifest),
                                                controls=[m['name'] for m in manifest]))
    print('Supplementary checks',len(manifest),'jobs',len(bits),'A vs CAL arrays',sum(r['bit'] for r in bits),'bit equal')
def score_all():
    from offline import check,getcsv,score
    check()
    assert json.loads((E/'additional_seal.json').read_text())['points']==72
    name=TARGETS[0];rows=[]
    primary=getcsv(E/'scores.csv')
    rows.extend(r for r in primary if r['target']!=name and r['stage']=='fine' and r['arm'] in ('A','C','INIT','CAL','RAW'))
    assert len(rows)==50 and all(r['device']=='cuda' for r in rows)
    with np.load(SRC/'vault'/f'{name}.npz') as truth:
        for _,path,back in controls():
            if back!='cuda':continue
            d=json.loads(path.with_suffix('.json').read_text())
            with np.load(path) as z:
                x=score(name,d['snr'],d['arm'],'fine',truth,*[z['fine_'+k] for k in ('x','material','h1','h2')],
                      dict(device='cuda',hardware=d['machine']['hardware'],**d['endpoints']['fine']))
                r,=[r for r in primary if r['target']==name and r['stage']=='full' and r['arm']=='PM' and int(r['snr'])==d['snr']]
                x['speed_ratio']=float(r['charged_s'])/x['charged_s']
                x.update(speed3=int(x['speed_ratio']>=3),speed5=int(x['speed_ratio']>=5),time80=int(x['charged_s']<=80))
                x['structure']=1
                x['joint']=x['joint4']*x['speed3']*x['time80']
                rows.append(x)
    assert len(rows)==60 and len({r['hardware'] for r in rows})==1
    write_csv(E/'cuda_scores.csv',rows)
    summary=[]
    for sn in (70,80):
        for a in ['C','INIT','A','CAL','RAW']:
            g=[r for r in rows if r['arm']==a and int(r['snr'])==sn]
            assert len(g)==6
            v=dict(snr=sn,arm=a)
            for k in ['rel_l2','iou_30','native_iou','h1_sigma','h2_sigma','charged_s','speed_ratio','fit_sigma','forecast_s',
                      'layer_s','refine_s','fine_s','prox_s','bps_net_s','state_calls','green_rhs']:
                v[k]=float(np.median([float(t[k]) for t in g]))
            for k in ('imaging','waves','joint4','thermal','joint','speed3','speed5','time80'):v[k]=sum(int(t[k]) for t in g)
            summary.append(v)
            if a=='A':print(v)
    write_csv(E/'cuda_summary.csv',summary)
def receive(file):
    import zipfile
    dest=J/'hardware_cuda'
    dest.mkdir(exist_ok=True)
    allow={p.name for _,p,b in controls() if b=='cuda'}
    allow|={k.replace('.npz','.json') for k in allow}
    with zipfile.ZipFile(file) as z:
        assert len(z.namelist())==20 and {Path(k).name for k in z.namelist()}==allow
        for key in z.namelist():
            p=dest/Path(key).name
            assert not p.exists()
            p.write_bytes(z.read(key))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['receive','audit','score'])
    p.add_argument('file',nargs='?')
    args=p.parse_args()
    if args.action=='receive':receive(args.file)
    elif args.action=='audit':audit()
    else:score_all()
