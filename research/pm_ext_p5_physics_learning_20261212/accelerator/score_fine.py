"""Offline fixed-material readout. Validate both cloud seals before any holdout access."""
from pathlib import Path
import sys,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import validate, write_csv, wave_metrics, TARGETS, SRC, ART, EVIDENCE, np
from common import write_json
def packet(path,snr):
    forecasts={}
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['meta']))
        assert meta['complete'] and len(meta['audit'])==90
        ledgers=[json.loads(str(z[f'ledger_{i}'])) for i in range(5)]
        meta.update(ledgers=ledgers,snr=snr)
        for name in TARGETS:
            for arm in ('A','B','C'):
                k=f'{name}_{snr}_{arm}'
                res=np.stack([z[k+'_res_'+str(i)] for i in range(5)])
                assert res.shape==(5,18) and np.isfinite(res).all() and np.max(res)<=1e-5
                h1=np.stack([z[k+'_'+str(i)] for i in range(4)])
                h2=z[k+'_4']
                assert h1.shape==(4,24,2,4) and h2.shape==(24,4,4) and np.isfinite(h1).all() and np.isfinite(h2).all()
                trail=[r for r in meta['audit'] if r['key']==k]
                assert len(trail)==5 and [r['ghz'] for r in trail]==[2.4,3.,3.6,4.2,4.6]
                assert np.allclose([r['error'] for r in trail],res.max(1),rtol=1e-12,atol=1e-14)
                forecasts[name,str(snr),arm]=(h1,h2,float(res.max()),sum(r['s'] for r in trail))
    return forecasts,meta
def main(paths):
    validate()
    assert len(paths)==2
    forecasts={}; metas=[]
    for snr,path in zip([70,80],paths):
        part,meta=packet(path,snr)
        forecasts.update(part);metas.append(meta)
        print(snr,meta['gpu'],meta['s'],'s',len(part),'pairs')
    assert len(forecasts)==36
    write_json(EVIDENCE/'fine_readout.json',metas)
    coarse={(r['target'],r['snr'],r['arm']):r for r in csv.DictReader((EVIDENCE/'scores.csv').open())
            if r['budget']=='six'}
    rows=[]
    for (name,s,arm),(h1,h2,res,t) in forecasts.items():
        c=coarse[name,s,arm]
        item=dict(target=name,snr=s,arm=arm,max_state=res,seconds=t)
        with np.load(SRC/'vault'/f'{name}.npz') as truth:
            for g,wave in [('h1',h1),('h2',h2)]:
                sigma=float(truth[g+'_sigma_'+s])
                measured=truth[g+'_'+s]
                stats=wave_metrics(g,wave,measured,truth[g+'_clean'],truth[g+'_blank'],sigma)
                diff=wave-measured
                if g=='h2':
                    i,j=np.triu_indices(4)
                    diff=diff[:,i,j]
                manual=np.sqrt((diff.real**2+diff.imag**2).mean()/2)/sigma
                assert abs(manual-stats[g+'_sigma'])<1e-9
                item[g+'_24']=stats[g+'_sigma']
                item[g+'_12']=float(c[g+'_sigma'])
                item[g+'_delta']=item[g+'_24']-item[g+'_12']
                item[g+'_pass_24']=int(item[g+'_24']<=float(c[g+'_limit']))
                item[g+'_delta_contrast_relative']=stats[g+'_contrast_relative']-float(c[g+'_contrast_relative'])
        rows.append(item)
    write_csv('fine_diagnostic.csv',rows)
    for s in ('70','80'):
        for a in ['C','A','B']:
            g=[r for r in rows if r['snr']==s and r['arm']==a]
            print(s,a,[tuple(round(float(np.median([r[j+'_'+k] for r in g])),3) for k in ['12','24','delta']) for j in ['h1','h2']],
                  'both improved',sum(r['h1_delta']<0 and r['h2_delta']<0 for r in g),'both pass',sum(min(r['h1_pass_24'],r['h2_pass_24']) for r in g))
if __name__=='__main__':
    d=ART/'accelerator'
    main(sys.argv[1:] or [d/'fine_sealed.npz',d/'fine80_sealed.npz'])
