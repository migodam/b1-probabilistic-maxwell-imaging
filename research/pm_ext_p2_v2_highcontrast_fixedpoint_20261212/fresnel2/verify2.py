"""Postflight receipts. None of the functions in this file open measured TP or geometry labels."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
from packet2 import D,SRC,ROOT,CACHE,SOURCE,TARGETS,sha,collect
from selection import CORE,ARMS,variant,points
sys.path.insert(0,str(SRC))
from evaluate import j,checkseal,readout_info,Calibration,independent_readout,checkread,norm

OUT=CACHE/'official'
EVID=D/'evidence'
PILOT=CACHE/'pilot'

def write(stem,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (EVID/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader();w.writerows(rows)
def js(stem,data):
    (EVID/(stem+'.json')).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
def read(stem):
    with (EVID/(stem+'.csv')).open() as f:return list(csv.DictReader(f))
def training(t):
    with np.load(SOURCE/f'{t}_fit.npz') as z:
        k=z['keys'];wave=z['waveform']
    group=(k[:,1]//40+(k[:,2]-30)//15)%9
    order=np.argsort(k[:,0],kind='stable')
    k,wave,group=(x[order] for x in (k,wave,group))
    omit=np.isin(group,(1,5))
    assert len(np.unique(k[omit,1:3],axis=0))==18
    assert len(np.unique(k[~omit,1:3],axis=0))==63
    return k,wave,omit
def from_physical(wave,k):
    cal=Calibration.load(SOURCE/'calibration.json')
    out=np.empty_like(wave)
    for f in np.unique(k[:,0]):
        m=k[:,0]==f
        out[m]=cal.by_frequency[int(f)].map_wave(wave[m],k[m,4])
    return out
def score(a,b):return float(norm(a-b)/norm(b))
def quantile(x,q):
    w=x[x>0].astype(float)
    w.sort()
    return float(np.interp(q,np.cumsum(w)/w.sum(),w))
def valid_path(p):
    checkseal(p/'fit_seal.json')
    cfg=j(p/'manifest.json')
    stage=cfg['step']
    hashes={k:sha(v) for k,v in collect(stage).items()}
    assert cfg['hashes']==hashes==j(CACHE/(stage+'.json'))
    assert 'T4' in cfg['device']['gpu']
    r=j(p/'receipt.json');h=r['history']
    target,arm=r['target'],r['arm']
    best=r['best'];opt=r['options']
    pilot=stage=='pilot'
    assert (opt.get('pilot',False) is True)==pilot
    assert opt['budget']==(130 if pilot else 210)
    assert best['wall']<opt['budget'] and best['id']>=0
    assert all(a['wall']<=b['wall'] for a,b in zip(h,h[1:]))
    residual={(s['n'],s['id']):np.asarray(s['original']) for s in j(p/'residuals.json')}
    with np.load(p/'sealed.npz') as z:
        proposals=z['proposals'].astype(float)
        material=z['chi'].astype(float)
        fit=z['fit_wave']
        for x in (proposals,z['coarse']):
            assert np.all(np.isfinite(x)) and x.min()>=0 and x.max()<=7.
    assert np.array_equal(material,proposals[best['id']])
    active=[q for q in h if q['n']==24 and q.get('phase')!='seed' and q.get('eligible')]
    assert abs(min(q['objective'] for q in active)-best['objective'])<1e-10
    assert [q for q in active if q['accepted']][-1]['id']==best['id']
    for e in h:
        if 'fit' not in e:continue
        n=e['n']
        a=residual[(n,e['id'])]
        assert a.shape==(5 if n==12 else 13,117)
        assert np.isfinite(a).all() and a.min()>=0 and a.max()==e['resmax'] and a.max()<=1e-5
        if e.get('accepted'):assert e['eligible'] and e['wall']<opt['budget']
        if n!=24:continue
        x=proposals[e['id']]
        dx=[np.diff(x,axis=k) for k in (0,1,2)]
        physical=.5*(opt['ridge']*(x*x).sum()+opt['smooth']*sum((v*v).sum() for v in dx))/x.size
        if arm!='Native':physical+=opt['lzero']*(x/(x+opt['sigma'])).sum()
        if e.get('phase')=='bounded':
            bounds=next(k for k in h if k['event']=='envelope')
            epsilon=bounds['tv_width']
            tv=sum((np.sqrt(d*d+epsilon**2)-epsilon).sum() for d in dx)
            physical+=bounds['tv_scale']*tv
            assert x.max()<=bounds['cap']+1e-6
            assert abs(e['tv_energy']/tv-1)<2e-5
        assert abs(physical-e['prior'])<1e-7,(p,e,physical)
        assert abs(.5*e['fit']**2+e['prior']-e['objective'])<1e-10
    if arm!='Native':
        mask=[e for e in h if e.get('phase')=='seed' and e.get('accepted')]
        assert len(mask)==4,(p,len(mask))
        start,seed=(proposals[e['id']] for e in (mask[0],mask[-1]))
        params=next(k for k in h if k['event']=='envelope')
        base=quantile(seed,.9)*min(1,start.sum()/seed.sum())
        assert abs(params['base']/base-1)<1e-5
        cap=min(7,base*opt['amplitude']) if opt['amplitude']>0 else 7
        assert abs(params['cap']/cap-1)<1e-5
        assert np.max(abs(proposals[active[0]['id']]-np.minimum(seed,params['cap'])))<1e-6
        assert params['coarse_error']==[x['fit'] for x in h if x['n']==12 and x.get('accepted')][-1]
        assert abs(params['tv_scale']-.5*opt['tv']*params['coarse_error']**2/params['tv_seed'])<1e-12
        assert max(x.get('source_gradient_rel',0.) for x in h)<1.e-4
    k,y,held=training(target)
    keep=~held if pilot else np.ones(len(k),bool)
    pred=from_physical(fit,k[keep])
    assert abs(score(pred,y[keep])-best['fit'])<1e-10
    return r,cfg

def pilot_checks(replay):
    choice=j(PILOT/'choice.json')
    grid=np.asarray(choice['grid'])
    assert np.array_equal(grid,[.8,1.,1.25])
    errors=np.empty((3,2));rows=[]
    for j0,t in enumerate(TARGETS):
        k,y,held=training(t)
        if replay:
            p=OUT/'pilot_replay'/t
            checkseal(p/'pilot_seal.json')
            with np.load(p/'audit.npz') as z:
                raw=z['wave'];res=z['res']
            assert raw.shape==(3,len(y)) and res.shape==(3,13,36) and np.max(res)<=1e-5
        for i,c in enumerate(grid):
            p=PILOT/t/str(c)
            r,cfg=valid_path(p)
            assert choice['refs'][t+'/'+str(c)]==sha(p/'fit_seal.json')
            errors[i,j0]=r['best']['validation']
            params=next(q for q in r['history'] if q['event']=='envelope')
            d=dict(target=t,scale=c,fit=r['best']['fit'],validate=r['best']['validation'],stop=r['stop'],
                  time=r['wall'],CPU=r['cpu'],audit=r['best']['wall'],base=params['base'],cap=params['cap'],
                  n_fit=int((~held).sum()),n_validate=int(held.sum()))
            if replay:
                pred=from_physical(raw[i],k)
                d.update(replay_fit=score(pred[~held],y[~held]),replay_validation=score(pred[held],y[held]),
                         replay_worst=float(np.max(res[i])))
                assert abs(d['replay_fit']-d['fit'])<1e-5 and abs(d['replay_validation']-d['validate'])<1e-5
            rows.append(d)
    assert np.array_equal(errors,np.asarray(choice['errors']))
    worst=(errors/errors.min(axis=0)).max(axis=1)
    ok=np.flatnonzero(worst<=1.03)
    pick=grid[ok[0] if len(ok) else np.argmin(worst)]
    assert choice['scale']==pick and np.array_equal(worst,choice['max_ratio'])
    js('choice',choice);write('pilot',rows)
    return float(pick)

def trace(t):
    p=OUT/'trace'/t
    checkseal(p/'trace_seal.json')
    cfg=j(p/'trace.json')
    assert cfg['code']==sha(D/'official.py')
    with np.load(p/'trace.npz') as z:keys=z['keys'];waves=z['wave'];res=z['residuals']
    with np.load(SOURCE/f'{t}_predict_keys.npz') as z:request=z['keys']
    assert np.array_equal(keys,request[(request[:,0]>=7500)&(request[:,4]==1)])
    ref=list(points(OUT,t))
    assert len(ref)==len(cfg['checkpoints'])
    assert waves.shape==(len(ref),6561) and np.isfinite(waves).all()
    assert res.shape==(len(ref),3,36) and np.min(res)>=0 and np.max(res)<=1e-5
    for i,e in enumerate(cfg['checkpoints']):
        assert all(e[k]==v for k,v in ref[i].items())
        p=OUT/t/e['arm']
        assert e['material_hash']==sha(p/'sealed.npz')
        e['resmax']=float(res[i].max())
        if e['final']:
            with np.load(p/'prediction.npz') as z:
                k=z['keys'];hold=(k[:,0]>=7500)&(k[:,4]==1)
                assert np.array_equal(keys,k[hold])
                e['relative_to_main']=score(waves[i],z['waveform'][hold])
                assert e['relative_to_main']<1e-5
    return keys,waves,cfg

def spectral_check(targets=TARGETS):
    spectra={};audit=[]
    for t in targets:
        p=OUT/t/'Port-Cayley'
        aux=OUT/'verification'/t/'Port-Cayley'
        checkseal(aux/'diagnostic_seal.json')
        checkseal(aux/'links_seal.json')
        info=j(aux/'diagnostic.json')
        details=j(aux/'links.json')
        assert info['target']==details['observation_code']==t
        assert info['source_arm_hash']==details['material']==sha(p/'sealed.npz')
        assert details['training']==sha(p/'fit_seal.json')
        assert details['predictions']==sha(p/'prediction.npz')
        assert details['selected']==j(p/'receipt.json')['best']['id']
        assert info['f_MHz']==details['f']==7250
        assert (info['rhs0'],info['tx_az'],info['tx_polar'])==(27,0,30)
        k,y,_=training(t)
        tone=k[:,0]==7250
        with np.load(p/'sealed.npz') as z:chi=z['chi'].ravel();orig=z['fit_wave'][tone]
        positive=np.flatnonzero(chi)
        assert len(positive)==info['nonzero'] and 3*len(positive)==info['dimension']
        with np.load(aux/'active.npz') as z:
            subset=z['indices'];i=z['fit_index'];pred=z['prediction'];res=z['original_residuals']
            assert np.array_equal(subset,positive) and np.array_equal(i,np.flatnonzero(tone))
            assert score(pred,orig)<1e-5 and details['replay']<1e-5
            assert res.shape==(117,) and max(res)==details['residual_max']<=1e-5
        mask=(k[tone,1]==0)&(k[tone,2]==30)
        assert mask.sum()==27
        wave=from_physical(orig,k[tone])
        info.update(fit_MHz=score(wave,y[tone]),fit_source=score(wave[mask],y[tone][mask]))
        for key,v in info.items():
            if key.endswith('_rel') or key in ('green_rel','physical_res'):
                assert 0<=v<1e-5,(key,v)
            if key.endswith('_leakage') or key.endswith('_masked_jv'):assert v==0.
        with np.load(aux/'spectrum.npz') as z:
            assert len(z.files)==6
            for side in ('open','loaded'):
                for kind in ('Born','CIE','DR_support'):
                    label=side+'_'+kind
                    w=z[label]
                    assert w.shape==(info['dimension'],) and np.isfinite(w).all()
                    rho=float(np.max(abs(w)))
                    assert abs(info[side+'_rho_'+kind]-rho)<1e-10
                    info[side+'_outside_'+kind]=int(np.count_nonzero(abs(w)>1+1e-10))
                    spectra[t+'_'+label]=w
        audit.append({**info,**details})
    if targets==TARGETS:
        write('radii',audit)
        np.savez_compressed(EVID/'eigenvalues.npz',**spectra)
    return audit

def keyed(p,t,fine):
    with np.load(SOURCE/(t+'_predict_keys.npz')) as z:k=z['keys']
    if fine:k=k[(k[:,0]>=7500)&(k[:,4]==1)]
    with np.load(p/'prediction.npz') as z:
        assert np.array_equal(k,z['keys']),(p,'prediction key sequence')
        for label in (['waveform'] if fine else ['physical','noleak','waveform']):
            a=z[label]
            assert a.shape==(len(k),) and np.all(np.isfinite(a)) and np.iscomplexobj(a)
def forward_check(targets=TARGETS):
    curves=[];endpoints=[]
    for t in targets:
        p=OUT/t/'Port-Cayley'
        aux=OUT/'verification'/t/'Port-Cayley'
        info=j(aux/'diagnostic.json')
        q=OUT/'forward'/t
        checkseal(q/'forward_seal.json')
        meta=j(q/'forward.json')
        assert meta['spectrum']==sha(aux/'spectrum.npz')
        assert meta['material']==sha(p/'sealed.npz')==info['source_arm_hash']
        assert meta['methods']==['Born','CIE','DR_support']
        assert (meta['max_steps'],meta['cutoff'])==(512,1.e8)
        assert len(meta['records'])==6
        k,y,_=training(t)
        kept=k[:,0]==7250
        k=k[kept];y=y[kept]
        src=np.unique(k[:,1:3],axis=0)
        cal=Calibration.load(SOURCE/'calibration.json').by_frequency[7250]
        assert cal.conjugate_model
        with np.load(p/'sealed.npz') as z:
            fit=z['fit_wave'][kept]
            active=np.flatnonzero(z['chi'])
        with np.load(q/'forward.npz') as z:
            assert np.array_equal(z['active'],active)
            for i in (0,40,80):
                tag='s'+str(i)
                idx=z[tag+'_fit_index']
                assert np.array_equal(idx,np.flatnonzero((k[:,1:3]==src[i]).all(axis=1)))
                ref=z[tag+'_ref']
                current=z[tag+'_current']
                assert len(current)==3*len(active)
                assert score(ref,fit[idx])<1e-5
                observed=y[idx]
                reference_pp=score(cal.gain_pp*ref.conj(),observed)
                for side in ('open','loaded'):
                    key=tag+'_'+side
                    entry=next(r for r in meta['records'] if r['key']==key)
                    assert entry['src']==i and entry['rx']==len(idx)
                    assert entry['amp']==(0. if side=='open' else info['d'])
                    assert max(entry[name] for name in ['original','loaded_defect','DR_inverse_check'])<=1.e-9
                    residual=z[key+'_metrics']
                    wave=z[key+'_predictions']
                    terminal=z[key+'_jlast']
                    for h,method in enumerate(meta['methods']):
                        n=entry['last'][h]
                        assert 1<=n<=512
                        r=residual[h,:n+1]
                        w=wave[h,:n+1]
                        assert np.isfinite(r).all() and np.isfinite(w).all() and np.min(r)>=0
                        assert max(r[:-1,0])<1.e8 and (r[-1,0]>=1.e8 or n==512)
                        assert abs(r[0]-1.).max()<1.e-10
                        assert np.isnan(residual[h,n+1:]).all() and np.isnan(wave[h,n+1:]).all()
                        wave_errors=np.linalg.norm(w-ref,axis=1)/norm(ref)
                        assert np.allclose(wave_errors,r[:,2],rtol=1.e-10,atol=1.e-12)
                        assert np.isclose(score(terminal[h],current),r[-1,1],rtol=1.e-10,atol=1.e-12)
                        actual=np.linalg.norm(cal.gain_pp*w.conj()-observed,axis=1)/norm(observed)
                        assert abs(actual[0]-1)<1.e-10
                        basic=dict(target=t,source=i,side=side,method=method)
                        def first(a):
                            good=np.flatnonzero(a<1.e-5)
                            return int(good[0]) if len(good) else None
                        radius=info[side+'_rho_'+method] if i==0 else None
                        endpoints.append(dict(**basic,tx_az=int(src[i,0]),tx_polar=int(src[i,1]),n_pp=len(idx),d=entry['amp'],
                                rho=radius,steps=n,stop='ceiling' if r[-1,0]>=1.e8 else 'limit',
                                residual=r[-1,0],current=r[-1,1],pp_error=r[-1,2],fit=actual[-1],reference_fit=reference_pp,
                                first_residual=first(r[:,0]),first_current=first(r[:,1]),first_pp=first(r[:,2]),
                                residual_min=r[:,0].min(),peak=r[:,0].max(),original=entry['original'],
                                defect=entry['loaded_defect'],inverse=entry['DR_inverse_check'],
                                batch_s=entry['seconds'],target_s=meta['elapsed']))
                        for it,line in enumerate(r):
                            curves.append(dict(**basic,step=it,residual=line[0],current=line[1],pp_error=line[2],fit=actual[it]))
    if targets==TARGETS:
        write('forward_summary',endpoints);write('forward',curves)
    return endpoints

def verify_all():
    coef=pilot_checks(True)
    clocks=[];instruments=[]
    registered=j(OUT/'seals.json')
    for t in TARGETS:
        baseline=None
        for a in ARMS:
            p=OUT/t/a
            assert registered[t+'/'+a]==sha(p/'fit_seal.json')
            r,cfg=valid_path(p)
            assert cfg.get('variant','Native')==a and r['target']==t
            if a!='Native':
                for k,x in variant(a,coef).items():
                    assert (r['arm'] if k=='arm' else r['options'][k])==x
                selected=[q['id'] for q in r['history'] if q.get('phase')=='seed' and q.get('accepted')]
                with np.load(p/'sealed.npz') as z:states=z['proposals'][selected]
                if baseline is None:baseline=states
                assert np.array_equal(baseline,states),(p,'shared calibration diverged')
            checkread(p,r['best']['id'])
            keyed(p,t,False)
            instruments.extend(dict(target=t,arm=a,**row) for row in independent_readout(p,t))
            clocks.append(dict(target=t,arm=a,fit=r['best']['fit'],wall=r['wall'],cpu=r['cpu'],
                          pick=r['best']['wall'],stop=r['stop'],device=cfg['device']['gpu'].splitlines()[-1],
                          start=cfg['start'],end=cfg['end'],elapsed=cfg['end']-cfg['start']))
            if a in CORE:
                fine=OUT/'48'/t/a
                checkseal(fine/'fine_seal.json')
                keyed(fine,t,True)
                s=j(fine/'receipt.json')
                assert s['original']==sha(p/'sealed.npz')
                assert [q['frequency_MHz'] for q in s['metadata']]==[7500,7750,8000]
                assert max(q['original_vie_residual_max'] for q in s['metadata'])<=1e-5
        trace(t)
    clocks.sort(key=lambda r:r['start'])
    assert all(r['end']<=s['start'] for r,s in zip(clocks,clocks[1:]))
    spectral_check()
    forward_check()
    for kind in ('diagnostic','forward'):
        extra={k:sha(v) for k,v in collect(kind).items()}
        assert j(CACHE/(kind+'.json'))==extra
    seals={}
    for f in CACHE.rglob('*_seal.json'):
        if f.relative_to(CACHE).parts[0] not in ('official','probe','pilot'):continue
        checkseal(f)
        seals[str(f.relative_to(CACHE))]=dict(hash=sha(f),files=j(f))
    write('clock',clocks);write('instrument',instruments)
    js('seals',seals)
    js('provenance',{phase:j(CACHE/(phase+'.json')) for phase in ('probe','native','pilot','official','diagnostic','forward')})
    print('verified',len(clocks),len(seals))

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':verify_all()
    elif mode=='pilot':print('scale',pilot_checks(False))
    elif mode=='status':
        for t in TARGETS:
            for arm in ARMS:
                p=OUT/t/arm
                if (p/'fit_seal.json').exists():
                    r,c=valid_path(p);print(t,arm,r['best']['fit'],r['wall'],r['stop'])
    else:raise ValueError(mode)
