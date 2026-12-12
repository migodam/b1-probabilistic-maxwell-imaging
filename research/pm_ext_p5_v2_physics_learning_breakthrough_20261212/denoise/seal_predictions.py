"""No reference arrays are opened. Require every measurement, endpoint and raw-wave audit."""
from online import name
from anchor import *
import time
from datetime import datetime,timezone
from collections import Counter
from functools import lru_cache
E4=here5/'evidence'

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def jobs():
    plan=read(E4/'lock.json')
    assert plan['coarse']==asdict(policy())
    selected=[u for u in csv.DictReader((E4/'selection.csv').open()) if u['chosen']=='1']
    assert len(selected)==1 and all(int(selected[0][k])==v for k,v in plan['selection'].items())
    assert plan['diagnostics']==dict(G='geometry',I='self',L='phase')
    assert plan['arms']==dict(old=['A','C','CAL','RAW'],new=['A','C'],offset=['A','C'],shift=['A','C'],stress=['A'])
    for group,arms in plan['arms'].items():
        for i in range(5 if group=='stress' else 6):
            for db in ([70] if group=='stress' else [70,80]):
                for arm in arms:
                    code=f'{group}{i:02d}_{db}_{arm}'
                    yield dict(group=group,idx=i,target=name(group,i),snr=db,arm=arm,task=code),store5/'results'/group/(code+'.npz')
def utilities(ids,plan):
    return (['coarse','base','U']+list(plan['diagnostics']) if ids['arm']=='A' and ids['group']!='stress'
            else ['coarse','base','U'])
def verify():
    lock=read(E4/'lock.json')
    s=read(E4/'seal.json')
    batch=list(jobs())
    assert s['complete'] and s['jobs']==len(batch)==125 and s['lock']==lock
    assert s['files']==[str(p.relative_to(store5)) for ids,p in batch]
    assert s['forecasts']==sum(len(utilities(ids,lock)) for ids,p in batch)
    for ids,p in batch:
        assert p.is_file() and p.with_suffix('.json').is_file() and read(p.with_suffix('.json'))['lock']==lock
    return batch,lock

def costs(d,k):
    b=d['block']['endpoints']['n'+str(d['lock']['selection']['block'])];c=d['coarse']['endpoints']['coarse']
    q=dict(layer_s=c['layer_s'],refine_s=c['refine_s'],coarse_s=c['online_s'],weights_s=d['weights_s'],
           input_s=d['measurement_s'],bps_net_s=c['bps_net_s'],prox_s=c['prox_s'],coarse_qp_s=c['qp_s'],
           device=d['backend'],hardware=d['machine']['hardware'],calibration_s=d['coarse']['frontend']['calibration_s'],
           gross_s=d['total_s'],dispatch_s=d['dispatch_s'],primary_with_diagnostics_s=d['full_primary_s'],
           grid=12 if k=='coarse' else 24,block_s=b['raw_s']+d['base_setup_s'] if k!='coarse' else 0.,
           native_s=0.,prior_s=0.,dual_s=0.,mapping_s=0.,qp_s=0.,linear_s=0.,physics_s=0.)
    if k=='coarse':
        q.update(charged_s=c['charged_s']+q['input_s']+q['weights_s'],fit_sigma=c['fit_sigma'],
                 forecast_s=c['forecast_s'],accepted=c['accepted'],pde=c['readout_error'])
    elif k=='base':
        q.update(charged_s=d['common_s']+b['forecast_s'],fit_sigma=b['fit'],
                 forecast_s=b['forecast_s'],accepted=b['accepted'],pde=b['readout_error'])
    else:
        branch=d['branches'][k]
        a=next(iter(branch['endpoints'].values()))
        tr=branch['trials']
        expected=d['common_s']+branch['setup_s']+a['native_s']+a['forecast_s']
        assert abs(branch['charged_s']-expected)<1.e-7
        q.update(charged_s=expected,fit_sigma=a['fit'],forecast_s=a['forecast_s'],accepted=a['accepts'],
          pde=a['readout_error'],native_s=a['native_s']+branch['setup_s'],
          prior_s=sum(t['prior_s'] for t in tr),dual_s=sum(t['dual_s']+t.get('repair',{}).get('dual_s',0) for t in tr))
    if k!='coarse':
        q.update(physics_s=b['physics_s']+(a['physics_s'] if k!='base' else 0.),
                 linear_s=b['linear_s']+(sum(t['linear_s']+t.get('repair_linear_s',0) for t in tr) if k!='base' else 0.),
                 mapping_s=b['mapping_s']+q['prior_s'],qp_s=b['qp_s']+q['dual_s'])
    q.update(online_s=q['charged_s']-q['forecast_s'],fine_s=q['block_s']+q['native_s'],
             coarse_physics_s=c['forward_s'],coarse_linear_s=c['schur_jac_s'],coarse_rhs=c['green_rhs'],
             block_rhs=b['solver_rhs'] if k!='coarse' else 0,native_rhs=0 if k in ('coarse','base') else branch['green_rhs'],
             forecast_rhs=(c if k=='coarse' else b if k=='base' else a)['forecast_rhs'])
    assert abs(q['online_s']-q['input_s']-q['weights_s']-q['coarse_s']-q['fine_s'])<1e-6
    assert 0.<q['charged_s']<=q['gross_s']+1.e-6 and q['gross_s']<=q['dispatch_s']+1.e-6
    return q
def same(pack,other,k,ident,cal):
    line=dict(**ident,stage=k,**cal)
    keys=['input','coarse_history']+([] if k=='coarse' else ['block_history'])+(['U_history','U_anchor'] if k=='U' else [])
    keys+=[k+'_'+j for j in ('fit','x','material','h1','h2')]
    for key in keys:
        value,ref=pack[key],other[key]
        label=key[len(k)+1:] if key.startswith(k+'_') and not key.endswith('history') else key
        line[label+'_bit']=int(value.dtype==ref.dtype and value.tobytes()==ref.tobytes())
        line[label+'_rel']=rel(value,ref)
        if key.endswith('history'):line[label+'_worst']=max(rel(i,j) for i,j in zip(value,ref))
    line['all_bits']=int(all(v for k,v in line.items() if k.endswith('_bit')))
    return line
def check_task(ids,p,lock,trials,front,forecasts,trace):
    d=read(p.with_suffix('.json'))
    assert all(ids[k]==d[k] for k in ids) and d['lock']==lock
    c=d['coarse'];b=d['block'];arm=ids['arm']
    assert c['policy']==lock['coarse'] and c['arm']==arm and c['backend']==d['backend']
    assert len(c['audit'])==1 and all(q['nb']==4 for q in c['audit'][0])
    nb=lock['selection']['block']
    assert len(b['steps'])==nb and len(b['states'])==nb+1
    assert all(t['loss']<t['before'] for t in c['steps'] if t['accept'])
    assert set(d['branches'])==set(utilities(ids,lock)[2:])
    pd=[a['pde'] for a in c['audit'][0]]+[a['error'] for a in b['states']]
    singular=[a['singular'] for a in b['states']]
    assert max(q['mass'] for q in b['states'])<1.e-11
    assert abs(d['common_s']-(d['weights_s']+d['measurement_s']+d['base_setup_s']+
         c['endpoints']['coarse']['online_s']+b['endpoints']['n'+str(d['lock']['selection']['block'])]['raw_s']))<1.e-6
    for q in c['steps']:trace.append(dict(**ids,grid='12',**q))
    with np.load(p,allow_pickle=False) as pack:
        assert all(np.isfinite(pack[k]).all() for k in pack.files)
        assert pack['input'].shape==(4,24,4,4)
        assert pack['coarse_history'].shape==(8,12**3)
        assert np.array_equal(pack['coarse_x'].ravel(),pack['coarse_history'][-1])
        v=pack['block_history']
        assert v.shape==(1+nb,12**3) and np.array_equal(v[0],pack['coarse_history'][-1])
        assert np.array_equal(v[-1],pack['base_x'].ravel()) and 0.<=v.min()<=v.max()<=5.5
        last=b['states'][0]['loss']
        for i,t in enumerate(b['steps'],1):
            assert t['before']==last and t['loss']==b['states'][i]['loss']
            assert t['accept']==(t['loss']<(1.-1.e-11)*last)
            if t['accept']:last=t['loss']
            else:assert np.array_equal(v[i-1],v[i])
            trace.append(dict(**ids,grid='24 constrained',**t))
        for k,br in d['branches'].items():
            hist=pack[k+'_history']
            l=lock['selection']['step']
            assert len(br['trials'])==l
            mode=lock['diagnostics'].get(k,'self' if arm=='C' else 'physics')
            assert br['prior']==mode
            h=pack[k+'_anchor']
            assert h.shape==(24**3,) and 0.<=h.min()<=h.max()<=5.5
            if mode=='self':assert np.array_equal(h,hist[0].ravel())
            assert abs(br['anchor_shift']-np.linalg.norm(h-hist[0].ravel()))<1.e-8
            assert hist.shape==(1+l,24,24,24) and 0.<=hist.min()<=hist.max()<=5.5
            assert np.array_equal(hist[0],pack['base_material']) and np.array_equal(hist[-1],pack[k+'_material'])
            prev=last
            for i,t in enumerate(br['trials'],1):
                assert t['trial']==i and t['before']==prev and t['accept']==(t['after']<(1.-1.e-11)*prev)
                assert abs(np.sum(h-hist[0].ravel())-t['mass'])<1.e-8 and t['qr']<2.e-10 and t['probe']<2.e-10 and t['norm_error']<2.e-10
                assert t['after_q']<=t['before_q'] and t['relative_gap']>-1.e-7
                for key in ['audit','repair_audit']:
                    if t.get(key) is not None:
                        z=t[key];pd.append(z['error']);singular.append(z['singular'])
                if t['audit'] is not None:
                    assert t['audit']['loss']==t.get('provisional',t['after'])
                assert ('corrected' in t)==(t['provisional']>=(1.-1.e-11)*prev)
                if 'corrected' in t:
                    assert t['repair']['after_q']<=t['repair']['before_q'] and t['repair']['relative_gap']>-1e-7
                    assert abs(t['repair_qr']['norm_error'])<2.e-10 and t['repair_qr']['qr']<2.e-10
                    assert t['corrected']==t['repair_audit']['loss'] and t['after']==min(t['corrected'],t['provisional'])
                else:assert t['after']==t['provisional']
                if t['accept']:prev=t['after']
                else:assert np.array_equal(hist[i-1],hist[i])
                trials.append(dict(**ids,stage=k,**{a:v for a,v in t.items() if not isinstance(v,dict)},
                    nfree=t['free'],relative_motion=rel(hist[i],hist[i-1]),prior=br['prior']))
            a=next(iter(br['endpoints'].values()))
            assert abs(np.sqrt(prev/NC)*S70/d['sigma']-a['fit'])<1.e-6
        for k in utilities(ids,lock):
            q=costs(d,k);pd.append(q['pde'])
            x,f=pack[k+'_x'],pack[k+'_material']
            assert x.shape==(12,)*3 and f.shape==(q['grid'],)*3
            assert 0<=x.min()<=x.max()<=5.5 and 0<=f.min()<=f.max()<=5.5
            assert np.max(np.abs(x-(mean12(f) if k!='coarse' else f)))<1.e-11
            assert pack[k+'_h1'].shape==(4,24,2,4) and pack[k+'_h2'].shape==(24,4,4)
            assert pack[k+'_fit'].shape==(4,24,4,4)
            ff=np.linalg.norm(data_vec(pack[k+'_fit']-pack['input']))*S70/(d['sigma']*np.sqrt(NC))
            assert abs(ff-q['fit_sigma'])<1.e-6
            forecasts.append(dict(**ids,stage=k,**q))
        assert set(d['raw_anchors'])==({'U','G'} if arm=='A' and ids['group']!='stress' else set())
        for k,ad in d['raw_anchors'].items():
            pd.extend([ad['readout_error'],ad['audit']['error']])
            singular.append(ad['audit']['singular'])
            assert pack[k+'_raw_h1'].shape==(4,24,2,4) and pack[k+'_raw_h2'].shape==(24,4,4)
            assert pack[k+'_raw_fit'].shape==(4,24,4,4)
            val=data_vec(pack[k+'_raw_fit']-pack['input'])
            assert abs(np.linalg.norm(val)*S70/(d['sigma']*np.sqrt(NC))-ad['fit_sigma'])<1.e-6
            assert abs(float(val@val)-ad['audit']['loss'])<1.e-8*max(1.,ad['audit']['loss'])
        if arm in ('CAL','RAW'):
            path=p.parent/(p.stem.rsplit('_',1)[0]+'_A.npz')
            with np.load(path) as other:
                for k in ['coarse','base','U']:front.append(same(pack,other,k,ids,c['frontend']))
    assert max(pd)<=lock['thresholds']['pde'] and max(singular)<=1.+1.e-6
    return dict(**ids,**d['machine'],pde=max(pd),max_s=max(singular),
         full_primary_s=d['full_primary_s'],gross_s=d['total_s'],cpu_s=d['cpu_s'],
         dispatch_s=d['dispatch_s'],dispatch_cpu_s=d['dispatch_cpu_s'])
def main():
    batch=list(jobs());lock=read(E4/'lock.json')
    assert len(batch)==125 and len(set(p for _,p in batch))==125
    assert all(p.exists() and p.with_suffix('.json').exists() for _,p in batch)
    rows=[];tr=[];tr0=[];end=[];front=[];machine={};inner=[];transport=[]
    t0,c0=time.perf_counter(),time.process_time()
    for ids,p in batch:
        nap=(time.process_time()-c0)/.26-(time.perf_counter()-t0)
        if nap>.025:time.sleep(nap)
        r=check_task(ids,p,lock,tr,front,end,tr0)
        d=read(p.with_suffix('.json'))
        for t in d['coarse']['quadratics']:inner.append(dict(**ids,grid='12',**t))
        for t in d['block']['steps']:inner.append(dict(**ids,grid='24 restricted',**t))
        s12=d['coarse']['endpoints']['coarse']['fit_sigma']
        s24=float(np.sqrt(d['block']['states'][0]['loss']/NC)*S70/d['sigma'])
        transport.append(dict(**ids,fit12=s12,fit24=s24,rise=int(s24>s12)))
        s=(ids['group'],ids['target'],ids['snr'])
        cfg=tuple(r[k] for k in ('backend','hardware','torch','numpy','platform'))
        assert machine.setdefault(s,cfg)==cfg
        rows.append(r)
    assert len(front)==72 and len(end)==519 and len(end)==sum(len(utilities(ids,lock)) for ids,p in batch)
    for n,rr in [('jobs',rows),('quadratics',inner),('transport',transport),('forecasts',end),('native_steps',tr),('prefix_steps',tr0),('front',front)]:
        write_csv(E4/(n+'.csv'),rr)
    seal=dict(complete=True,jobs=len(batch),raw_anchors=96,forecasts=len(end),lock=lock,
              files=[str(p.relative_to(store5)) for _,p in batch],time_utc=now())
    target=E4/'seal.json'
    if not target.exists():write_json(target,seal)
    else:assert dict(read(target),time_utc=seal['time_utc'])==seal
    print('closed',len(batch),'jobs,',len(end),'forecast states',flush=True)
if __name__=='__main__':main()
