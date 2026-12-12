"""Seal verification, independent physical selection and held-out evaluation. Never sent online."""
import csv,hashlib,json,math,sys,tarfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/'.artifacts'/HERE.parent.name/'synthetic2'
SRC=HERE.parent/'synthetic'
sys.path.insert(0,str(SRC))
from offline import conservative,overlap_metrics,overlap_data,model_scores,save_csv
from contract import ACTIVE,take_upper

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def waves(S,coeff):
    # Independent implementation using a solve for the incident waves on the passive ports.
    hidden=np.setdiff1d(np.arange(16),ACTIVE)
    r=S[np.ix_(ACTIVE,hidden)]
    w=S[np.ix_(hidden,hidden)]
    z=np.linalg.solve(np.eye(12)-coeff[:,:,None]*w,coeff[:,:,None]*r.T)
    return take_upper(S[np.ix_(ACTIVE,ACTIVE)]+r@z)
def verify(tag):
    root=ART/tag
    info=json.loads((ART/(tag+'_mapping.json')).read_text())
    assert sha(ART/(tag+'.tgz'))==info['archive']
    with tarfile.open(ART/(tag+'.tgz')) as arch:
        for m in arch:
            assert m.isfile() and not any(s in m.name for s in ['vault','evaluate.py','score.py','ref32'])
            assert hashlib.sha256(arch.extractfile(m).read()).hexdigest()==info['files'][m.name]
    seal=json.loads((root/'sealed.json').read_text())
    assert seal['complete'] and set(seal['cases'])==set(info['inputs'])
    for p,h in seal['files'].items():assert sha(root/p)==h,p
    for p,h in seal['source_sha256'].items():
        assert info['files'][str((HERE/p).relative_to(ROOT))]==h,p
    start=ART/'train'/tag
    base=ART.parent/'acquisition'/'legal'
    with np.load(base/'design.npz') as design,np.load(start/'design.npz') as t:
        assert set(t.files)=={'gamma','background_s'}
        for k in t.files:assert np.array_equal(t[k],design[k])
        codes=design['gamma'][:4]
        S0=design['background_s'][:4]
        bg=[waves(s,b) for s,b in zip(S0,codes)]
    ver=[]
    for ident,d in info['inputs'].items():
        original=base/(d['target']+'.npz')
        anon=start/(ident+'.npz')
        assert sha(original)==d['original_sha256'] and sha(anon)==d['anonymous_sha256']
        with np.load(original) as y,np.load(anon) as a:
            assert set(a.files)=={'coded_70','coded_sigma_70'}
            for k in a.files:assert np.array_equal(y[k],a[k])
            observations=np.stack([take_upper(z) for z in a['coded_70']])
        den=np.linalg.norm(observations-bg)
        for m in ['common',*seal['methods']]:
            name=ident+'_'+m
            f=root/'runs'/name
            assert all('runs/'+name+e in seal['files'] for e in ['.json','.npz'])
            rec=json.loads(f.with_suffix('.json').read_text())
            assert rec['method']==m and rec['ident']==ident and rec['data_sha']==sha(anon)
            assert rec['design_sha']==sha(start/'design.npz')
            hd=rec['history']
            with np.load(f.with_suffix('.npz')) as b:
                assert len(hd)==len(b['scat'])==len(b['params'])==len(b['residuals'])
                assert np.allclose(b['residuals'].max((1,2)),[r['max_residual'] for r in hd])
                assert np.max(b['residuals'])<=1e-5
                assert all(r['i']==j for j,r in enumerate(hd))
                assert np.all(np.diff([r['seconds'] for r in hd])>=0)
                if m=='common':
                    assert rec['shared_s']==0
                    shared=rec['arm_s']
                    source={int(z[3]):(z[1],np.array(z[2],dtype=np.float32)) for z in rec['kept']}
                    assert len(source)==5
                    continue
                assert rec['shared_s']==shared
                origins={int(h['branch']):h for h in hd if h['stage']=='middle' and h['step']==0}
                assert set(origins)==set(source)
                for branch,(family,params) in source.items():
                    h=origins[branch]
                    assert h['family']==family
                    assert np.array_equal(b['params'][h['i'],:len(params)],params)
                assert all(r.get('max_aux',0)<=1e-5 for r in rec['stages'])
                ref_n=rec['params_grid'][-1]
                eligible=[r for r in hd if r['nf']==4 and r['n']==ref_n]
                j=min((h['train'],h['i']) for h in eligible)[1]
                assert j==int(b['selected'])==rec['selected']
                # Check all four-frequency fine-grid candidates, including rejected steps.
                errors=[]
                for h in eligible:
                    S=b['scat'][h['i']]
                    yhat=np.stack([waves(s,c) for s,c in zip(S,codes)])
                    errors.append(np.linalg.norm(yhat-observations)/den)
                replay=np.array(errors)
                discrepancy=float(np.max(abs(replay/[h['train'] for h in eligible]-1)))
                assert discrepancy<2e-6
                for context,wall in [('full',float('inf'))]+([('wall'+str(seal['prefix']),seal['prefix'])] if seal['prefix'] and rec['paid_s']>seal['prefix'] else []):
                    valid=[k for k,h in enumerate(eligible) if h['seconds']<=wall]
                    if not valid:
                        ver.append(dict(ident=ident,target=d['target'],method=m,budget=context,status='no_eligible'))
                        continue
                    pred='predictions/'+context+'/'+name+'.npz'
                    assert pred in seal['files'],pred
                    with np.load(root/pred) as v:
                        h=eligible[min(valid,key=lambda k:eligible[k]['train'])]
                        ix=int(v['selected'])
                        assert h['i']==ix
                        assert np.array_equal(v['params'],b['params'][ix,:len(v['params'])])
                        assert np.max(v['rcols'])<=1e-5 and v['network_replay']<3e-5
                        assert v['x'].min()>=-1e-7 and v['x'].max()<=12.0001
                        assert v['h1'].size==768 and v['h2'].shape==(24,4,4)
                        assert np.isfinite(v['h1']).all() and np.isfinite(v['h2']).all()
                        gap=replay[eligible.index(h)]-min(replay[k] for k in valid)
                        assert gap<1e-6
                        ver.append(dict(ident=ident,target=d['target'],method=m,budget=context,status='ok',index=ix,
                             n_eligible=len(valid),same_initial=len(source),max_relative=discrepancy,replay_excess=gap,train_max=b['residuals'].max(),
                             auxiliary_max=max([0.,*[r.get('max_aux',0.) for r in rec['stages']]]),
                             prediction_max=float(v['rcols'].max()),network_replay=float(v['network_replay'])))
    pub=HERE/tag
    pub.mkdir(exist_ok=True)
    save_csv(pub/'audit.csv',ver)
    (pub/'sealed.json').write_bytes((root/'sealed.json').read_bytes())
    return info,seal

def score(tag):
    info,seal=verify(tag)
    root,pub=ART/tag,HERE/tag
    tables={24:[],32:[]}
    logs=[]; stages=[]
    for ident,d in info['inputs'].items():
        name=d['target']
        refs={}
        for g in tables:
            base=ART.parent/'acquisition'
            if g==32:base=base/'ref32'
            with np.load(base/'vault'/(name+'.npz')) as z:
                refs[g]={k:z[k] for k in z.files if k=='x_fine' or k.startswith(('h1','h2'))}
        for m in ['common',*seal['methods']]:
            key=ident+'_'+m
            desc=json.loads((root/'runs'/(key+'.json')).read_text())
            for s in desc['stages']:stages.append(dict(target=name,ident=ident,method=m,**s))
            for rec in desc['history']:
                r=dict(rec)
                nrm=r.pop('normalized')
                logs.append(dict(target=name,ident=ident,**r,**{'f'+str(i):v for i,v in enumerate(nrm)}))
            if m=='common':
                shared=desc
                continue
            for context in ['full']+(['wall'+str(seal['prefix'])] if seal['prefix'] else []):
                use=context
                if context!='full' and desc['paid_s']<=seal['prefix']:use='full'
                path=root/'predictions'/use/(key+'.npz')
                if not path.exists() and context!='full':
                    print('NO ELIGIBLE',context,key)
                    continue
                with np.load(path) as b:
                    j=int(b['selected'])
                    record=desc['history'][j]
                    x=b['x']
                    # For comparison to the archived study, use an exact volume projection.
                    x12=conservative(x,12)
                    z=dict(x=x12,h1=b['h1'],h2=b['h2'])
                    n=len(x)
                    for g,vault in refs.items():
                        y=vault['x_fine']
                        ref12=overlap_data(conservative(y,12),y)
                        data=model_scores(z,vault,ref12)
                        native=overlap_metrics(x,overlap_data(conservative(y,n),y))
                        wall=desc['paid_s']
                        tags=dict(target=name,ident=ident,method=m,grid=g,budget=context,n=n,selected=j,
                            stage=record['stage'],family=record['family'],branch=record['branch'],accepted=record['accepted'],
                            peak=x.max(),support=int((x>0).sum()),train_delta=record['train'],train_sigma=record['sigma'],
                            paid_s=wall,shared_s=desc['shared_s'],arm_s=desc['arm_s'],cpu_s=desc['cpu_s']+shared['cpu_s'],
                            late_s=max(0.,wall-seal['prefix']) if context!='full' else 0.,chosen_s=record['seconds'],
                            prediction_s=float(b['seconds']),stop=desc['stages'][-1]['stop'],systems=desc['linear_systems']+shared['linear_systems'],
                            fft_rhs=desc['fft_rhs']+shared['fft_rhs'],full_state_eval=len(desc['history'])+len(shared['history']))
                        data.update({'native_'+k:v for k,v in native.items()})
                        tables[g].append(dict(**tags,**data))
                    print(context,name,m,record['family'],round(record['train'],4),*[round(tables[24][-1][k],4) for k in ('rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative')],round(wall,2))
    for g,rows in tables.items():save_csv(pub/f'scores{g}.csv',rows)
    save_csv(pub/'history.csv',logs)
    save_csv(pub/'stages.csv',stages)
if __name__=='__main__':
    score(sys.argv[1])
