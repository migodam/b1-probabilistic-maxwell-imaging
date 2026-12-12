"""Read-only consistency audit using only NumPy and the retained files. --index refreshes the derived tables."""
from pathlib import Path
import csv,hashlib,json,argparse
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
DATA=HERE.parent/'kernel'/'data'
SRC=HERE/'parent'
ARMS=['closed','mixed','cal']
CASES=[f'pmpc09_3d_{k:02}' for k in range(1,7)]

def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def tab(name,data):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def assert_close(a,b):
    np.testing.assert_allclose(a,b,atol=5.e-12,rtol=2.e-9)
def rel(x,y):
    return np.linalg.norm(x-y)/np.linalg.norm(y)
def rms(x):
    return np.linalg.norm(x)/np.sqrt(x.size)
def quality(x,ref):
    # 5 and 12 are coprime.
    a=x.reshape([5]*3)
    b=ref.copy()
    for j in range(3):
        a=a.repeat(12,axis=j)
        b=b.repeat(5,axis=j)
    u,v=a>=.30,b>=.30
    return dict(rel=rel(a,b),inside=rel(a[v],b[v]),bg_rms=rms((a-b)[~v]),
        volume=u.sum()/v.sum(),IoU=np.sum(u&v)/np.sum(u|v))

def source_hash():
    files=sorted(SRC.glob('*.npz'))+[DATA/p for p in ['parents.npz','codes.npy','fixtures.json','calibration.json','observations.csv']]
    files+=[DATA.parent/p for p in ['engine.py','inversion.py','fixtures.py','rwg.py','rwg_kernel.cpp']]
    return [dict(file=str(p.relative_to(HERE.parent)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]

def material_spectrum(labels,arms):
    # Independent common-refinement projection and graph-Laplacian solver.
    q=np.eye(12)[np.arange(60)//5].reshape(5,12,12).mean(axis=1)
    identity=np.eye(125).reshape(5,5,5,125)
    d=np.vstack([np.diff(identity,axis=j).reshape(-1,125) for j in range(3)])
    w,u=np.linalg.eigh(d.T@d)
    h=u[:,np.round(w,11)>=4].T
    assert len(h)==84
    v=load(OUT/'refit_predictions.npz')
    data=[]
    norm=np.linalg.norm
    for arm in arms:
        archive=load(SRC/(arm+('_pred.npz' if arm=='cal' else '_main_pred.npz')))
        for i,obj in enumerate(CASES):
            x0=np.einsum('ix,jy,kz,xyz->ijk',q,q,q,labels['fine'][i],optimize=True).ravel()
            for penalty in ['archived','both','ridge','gradient','none']:
                x=archive['x'][i] if penalty=='archived' else v[f'{arm}_{i+1:02}_n6_noise_{penalty}_x']
                data.append(dict(arm=arm,object=obj,penalty=penalty,gradient_amplitude=norm(d@x)/norm(d@x0),
                    high_amplitude=norm(h@x)/norm(h@x0),high_error=norm(h@(x-x0))/norm(h@x0)))
    return data

def run(index=False):
    labels=load(DATA/'parents.npz')
    terms=load(OUT/'components.npz')
    factors=load(OUT/'factor_arrays.npz')
    tangents=load(OUT/'tangent_arrays.npz')
    volume=load(OUT/'volume_arrays.npz')
    assert list(labels['objects'])==CASES
    original=[];held_reference={};noise_reference=None
    names={r['observation_id'] for r in rows(DATA/'observations.csv')}
    for arm in ARMS:
        base=load(SRC/f'{arm}_legal.npz')
        assert list(base['ids'])==CASES
        score=load(SRC/f'{arm}_score.npz')
        fit=load(SRC/(arm+('_pred.npz' if arm=='cal' else '_main_pred.npz')))
        large=load(SRC/f'{arm}_grid8.npz')
        train=load(OUT/f'{arm}_train.npz')
        h5=load(OUT/f'{arm}_reference5.npz')['held']
        empty=score['held_empty']
        held_reference[arm]=[empty,h5,score['held'],large['held']]
        assert_close(train['g6_noise'],base['y'])
        assert_close(train['g6_clean'],score['target'])
        noise=base['y']-score['target']
        assert_close(train['g5_noise']-train['g5_clean'],noise)
        assert_close(large['y']-large['target'],noise)
        if noise_reference is not None:assert_close(noise_reference,noise)
        noise_reference=noise
        for j,obj in enumerate(CASES):
            key=f'{arm}_{j+1:02}'
            fit_id=f'{obj}/p6/{arm}/n6_k20_3GHz/fit'
            held_id=fit_id[:-3]+'held'
            assert fit_id in names and held_id in names
            for readout,obs,obs8,b,p,q in [('A',score['target'][j],large['target'][j],base['blank'],fit['pred'][j],train['g5_clean'][j]),
                                          ('H',score['held'][j],large['held'][j],empty,fit['held'][j],h5[j])]:
                old=volume[key+'_'+readout]
                assert_close(old[:5],np.stack([b,q,obs,obs8,p]))
                for n,w in [(6,obs),(8,obs8)]:
                    d=terms[key+f'_n{n}_'+readout]
                    assert_close(d,np.stack([w-b,q-w,p-q,p-w]))
                    energy=np.vdot(d[1],d[1]).real+np.vdot(d[2],d[2]).real+2*np.vdot(d[1],d[2]).real
                    assert abs(energy-np.vdot(d[3],d[3]).real)<1.e-12
            diff=fit['held'][j]-score['held'][j]
            actual=np.concatenate([diff.real,diff.imag])/.0002
            for v in ['_tsvd_0.5','_tsvd_1','_tsvd_2','_gradient_terms']:
                assert rel(factors[key+v].sum(0),actual)<2.e-8
            s=tangents[arm+f'_truth6_{j+1:02}_sa']
            assert np.sum(s>s[0]*400*np.finfo(float).eps)==156
            if 'spectra' in score:assert np.linalg.norm(s-score['spectra'][j])/np.linalg.norm(s)<1.e-9
            original.append(dict(arm=arm,object=obj,fit_id=fit_id,held_id=held_id,
                **quality(fit['x'][j],labels['fine'][j]),fit_clean=rel(fit['pred'][j]-base['blank'],score['target'][j]-base['blank']),
                hidden=rel(fit['held'][j]-empty,score['held'][j]-empty),hidden_abs=rms(diff),
                hidden_signal=rms(score['held'][j]-empty),
                raw_sigma=rms(fit['held'][j]-score['raw'][j])/(np.sqrt(2)*.0002)))
    physics=rows(OUT/'tangents.csv')
    for r in physics:
        if r['anchor'] in ('truth6','projection5'):
            expect=156 if r['anchor']=='truth6' else 125
            assert int(r['active_machine'])==int(r['full_machine'])==expect
            assert int(r['chart_machine'])==156
            assert max(float(r[k]) for k in ['network_rel','A_on_full_null','H_on_full_null'])<1.e-10
    for method,pred_file,table,task_count in [('physical','refit_predictions.npz','refit_scores.csv',180),
                                               ('relaxed','bounds_predictions.npz','bounds.csv',54)]:
        trials=rows(OUT/table)
        pred=load(OUT/pred_file)
        if method=='relaxed':trials=[r for r in trials if r['bound']=='relaxed']
        assert len(trials)==len({r['key'] for r in trials})==task_count
        assert len(pred)==3*task_count
        for r in trials:
            x=pred[r['key']+'_x'];h=pred[r['key']+'_hidden']
            assert x.min()>=(0. if method=='physical' else -.30) and x.max()<=4.
            j=CASES.index(r['object'])
            for k,v in quality(x,labels['fine'][j]).items():assert_close(float(r[k]),v)
            zero,*refs=held_reference[r['arm']]
            for k,ref in zip(['H5','H6','H8'],refs):
                if method=='relaxed' and k!='H6':continue
                assert_close(float(r[k if method=='physical' else 'hidden']),rel(h-zero,ref[j]-zero))
            if method=='physical':assert_close(float(r['matched_rel']),float(r['H'+r['n']]))
    spatial=material_spectrum(labels,ARMS)
    if index:
        tab('material_spectrum.csv',spatial)
        tab('source_sha256.csv',source_hash())
        tab('archive_scores.csv',original)
    assert source_hash()==rows(OUT/'source_sha256.csv')
    for a,b in zip(rows(OUT/'archive_scores.csv')+rows(OUT/'material_spectrum.csv'),original+spatial,strict=True):
        for k,v in b.items():
            if isinstance(v,str):assert a[k]==v
            else:assert_close(float(a[k]),v)
    for arm in ARMS:
        vals=[r for r in original if r['arm']==arm]
        print(arm,*(f'{k}={np.median([r[k] for r in vals]):.7f}' for k in ['rel','IoU','hidden']))
    print('Verified 18 original endpoints, 180 physical refits, 54 diagnostic relaxations, spectra and vector identities.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--index',action='store_true')
    run(p.parse_args().index)
