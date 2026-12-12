"""Lightweight, independent numerical checks on released arrays. No CUDA, no original Fresnel waveforms."""
from pathlib import Path
import csv,os,json
for key in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
from numpy.linalg import norm
D=Path(__file__).resolve().parent
A=D.parents[1]/'.artifacts'/D.name
def read(name):return list(csv.DictReader((D/name).open()))
def check(result,value,tag):
    if not np.isclose(float(result),float(value),atol=3e-6,rtol=1e-6):
        raise ValueError((tag,result,value))
def wave():
    s=read('results/forward.csv')
    assert len(s)==36
    for r in s:
        assert int(r['pass_both'])==int(max(float(r[k]) for k in ['physical','loaded'])<1e-8)
    for m in ['DR','AA24-Z','block-Z','block-I']:
        rows=sorted([r for r in s if r['method']==m],key=lambda x:(x['case'],x['matched']))
        assert len(rows)==4 and all(int(r['pass_both']) for r in rows)
        print(m,*(r['steps'] for r in rows))
    s=read('cavity/evidence/spectra.csv')
    assert len(s)==1080
    assert all(float(r['dr'])<1.0 and float(r['dr'])<=float(r['normdr'])+1e-10 for r in s)
    for r in s:
        if r['role']=='hidden':
            for k in ('born','cie6','cie10','cie60'):
                assert float(r[k])>=float(r[k+'_bound'])-1e-10
def resonator():
    for group,expected in [('formal',72),('coded',36),('cover',36),('order',54),('refined',45),('transfer',108),('depth',12),('large',15)]:
        q=A/'cavity'/group
        paths=json.loads(((q.parent if group=='formal' else q)/'sealed.json').read_text())
        assert len(paths)==expected
        for f in paths:
            p=q/f
            with np.load(p) as a:
                chosen=int(a['idx'])
                if 'xs' in a:assert np.array_equal(a['x'],a['xs'][chosen])
                x=a['x']
                assert np.isfinite(x).all() and x.min()>=-1e-8 and x.max()<=12.000001
            h=list(csv.DictReader(p.with_suffix('.csv').open()))
            best=min(float(r['train']) for r in h if float(r['sec'])<=90)
            check(h[chosen]['train'],best,f)
            assert float(h[chosen]['sec'])<=90.
        print(group,expected,'time-eligible physical minima')
    count=0
    for f in ['scores','four_scores','order_scores','cover_scores','refined_scores','transfer_scores','depth_scores','large_scores']:
        for r in read('cavity/evidence/'+f+'.csv'):
            gate=float(r['rel'])<.50 and float(r['iou'])>.50 and max(float(r['H1']),float(r['H2']))<.30
            assert gate==bool(int(r['pass']))
            count+=1
    print(count,'paired cavity evaluations')
    # Check new random materials using the raw loaded scattering circuit and its direct modal equivalent.
    import sys
    sys.path.insert(0,str(D/'cavity'))
    from cover import Cover,upper
    from model import Fit,H0,FREQ
    c=Cover()
    opened=Fit(np.zeros((6,16,16)))
    mats=np.load(D/'cavity/evidence/transfer_estimates.npz')
    for r in read('cavity/evidence/transfer_scores.csv'):
        if r['reference']!='24' or r['method'] not in ('Global','Decode'):continue
        n=r['case']
        x=mats['Cover_'+n+'_'+r['method']]
        z=(x@opened.v).reshape(opened.k,opened.k)
        t,h,res=c.direct(opened.lam,z,H0)
        assert res<1e-8
        from model import S0,GAIN
        s=upper(S0*np.eye(4)+GAIN*t)
        with np.load(A/'cavity/transfer/Cover/24/offline'/(n+'.npz')) as a:
            ref=a['x']
            check(norm(x-ref)/norm(ref),r['rel'],n)
            check(norm(h[:-1]-a['H'][:-1])/norm(a['H'][:-1]-a['hb'][:-1]),r['H1'],n)
            check(norm(s[-1]-a['S'][-1])/norm(a['S'][-1]-a['b'][-1]),r['H2'],n)
            check(norm(s[:-1]-a['sn'][:-1])/norm(a['sn'][:-1]-a['b'][:-1]),r['fitn'],n)
    print('36 reconstructed circuits reproduce the measured-space metrics')
def replication():
    from model import basis,aggregate,measure,FREQ,BASE
    from cover import Cover,upper
    s=read('cavity/evidence/replication_scores.csv')
    assert len(s)==288
    root=BASE/'replication'
    assert len(json.loads((root/'sealed.json').read_text()))==144
    phi,lam=basis(36)
    v=aggregate(phi,12).reshape(12**3,-1)
    c=Cover()
    for r in s:
        if r['reference']!='24':continue
        tag=r['case']+'_'+r['method']
        hist=list(csv.DictReader((root/'fits'/(tag+'.csv')).open()))
        with np.load(root/'fits'/(tag+'.npz')) as z:
            x=z['x'].ravel();idx=int(z['idx'])
        assert int(r['selected'])==idx
        assert float(hist[idx]['train'])==min(float(h['train']) for h in hist if float(h['sec'])<=90.)
        base=BASE/('replication' if r['cohort']=='replica' else 'transfer')
        with np.load(base/'Cover/24/offline'/(r['case']+'.npz')) as z:
            y=z['xs'].ravel()
            u=x.reshape(12,12,12).repeat(2,0).repeat(2,1).repeat(2,2).ravel()
            check(norm(u-y)/norm(y),r['fine_rel'],tag)
            check(((y>=.3)&(u>=.3)).sum()/((y>=.3)|(u>=.3)).sum(),r['fine_iou'],tag)
            S,H,_=measure(FREQ,lam,(x@v).reshape(len(lam),-1))
            S,H,err=c.physical(S,H)
            assert err<1e-8
            S=upper(S)
            check(norm(H[:-1]-z['H'][:-1])/norm(z['H'][:-1]-z['hb'][:-1]),r['H1'],tag)
            check(norm(S[-1]-z['S'][-1])/norm(z['S'][-1]-z['b'][-1]),r['H2'],tag)
            check(norm(S[:-1]-z['sn'][:-1])/norm(z['sn'][:-1]-z['b'][:-1]),hist[idx]['train'],tag)
    print('144 coded-wave 12^3 estimates against unprojected 24^3 materials')
def registry():
    all_ids=set()
    for group in ('cavity','acquisition'):
        for r in read(group+'/observations.csv'):
            tag=r.get('observation_id',r.get('observation'))
            assert tag and tag not in all_ids
            all_ids.add(tag)
            name,key=r['path'].split('#')
            with np.load(A/group/name) as z:assert key.split('[')[0] in z.files
    assert len(all_ids)==567
    print(len(all_ids),'registered observation paths and array keys')
def open_domain():
    for g in ('formal','cross16'):
        assert json.loads((A/'synthetic'/g/'sealed.json').read_text())['complete']
    t=read('synthetic/formal/scores24.csv')
    rows=[r for r in t if r['budget']=='wall180']
    assert len(t)==288 and len(rows)==72
    for r in rows:
        n,m=r['target'],r['method']
        key=n+'_'+m
        with np.load(A/'synthetic/formal/predictions/wall180'/(key+'.npz')) as p, np.load(A/'acquisition/vault'/(n+'.npz')) as z:
            x=p['x'].astype(float);y=z['x_fine'].astype(float)
            ref=y.reshape(12,2,12,2,12,2).mean((1,3,5))
            check(norm(x-ref)/norm(ref),r['rel_l2'],key)
            big=x.repeat(2,axis=0).repeat(2,axis=1).repeat(2,axis=2)
            check(norm(big-y)/norm(y),r['fine_rel_l2'],key)
            pred=big>=.30;target=y>=.30
            check(np.sum(pred&target)/np.sum(pred|target),r['iou_30'],key)
            for h in ('h1','h2'):
                a,b,c=p[h],z[h+'_70'],z[h+'_blank']
                if h=='h2':
                    ii,jj=np.triu_indices(a.shape[-1])
                    a,b,c=[v[...,ii,jj] for v in (a,b,c)]
                check(norm(a-b)/norm(b-c),r[h+'_contrast_relative'],key)
        assert float(r['wall_at_choice'])<=180.
    print(len(rows),'180-second estimates, direct fine-grid volume and unseen wave checks')
def measured():
    z=np.load(D/'fresnel/evidence/materials.npz')
    rows=read('fresnel/evidence/summary.csv')
    assert len(rows)==26
    for r in rows:
        t,eps={'TwoCubes':('target-01',2.35),'CubeSpheres':('target-03',2.6)}[r['target']]
        ref=z[t+'_ref'].astype(float);occ=ref/(eps-1.)
        key=t+'_'+r['phase']+'_'+r['arm']
        x=z[key].astype(float).reshape(ref.shape)
        check(norm(x-ref)/norm(ref),r['real_contrast_relative_l2'],key)
        hit=x>=.50
        common=(hit*occ).sum()
        check(common/(hit.sum()+occ.sum()-common),r['iou_in_box'],key)
    print(len(rows),'nominal Fresnel material checks, raw measurements intentionally excluded')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O')
    registry();wave();resonator();replication();open_domain();measured()

