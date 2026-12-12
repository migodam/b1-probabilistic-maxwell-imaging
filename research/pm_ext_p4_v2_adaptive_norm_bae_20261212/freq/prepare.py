"""Local acquisition and blinding. The solver never receives the score vault."""
from settings import ROOT,WORK,P8,P4,np,csv,json,savez

def run():
    if (WORK/'closed.json').exists():
        raise RuntimeError('Select an empty run directory')
    parents=[r.split('|')[1] for r in (P8/'A_FREEZE_ZH.md').read_text().splitlines() if r.startswith('|b11_')]
    assert len(set(parents))==12
    with (P8/'evidence'/'repeat_sources.csv').open() as f:
        repeat={(row['parent'],int(row['repeat'])):row for row in csv.DictReader(f)}
    art=ROOT/'.artifacts'
    cases=art/'port_maxwell_full_audit_remediation_20261211'/'b_regime3'/'cases'
    labels=[]
    opaque=np.random.default_rng(2612124335)
    uid=lambda:opaque.bytes(10).hex()
    for i,obs in enumerate(parents):
        rng=np.random.default_rng(2612124300+i)
        k=rng.choice(np.arange(1,140),4,replace=False)
        phi=rng.choice([-1,1],4)*15
        delta=int(rng.choice([-1,1]))
        with np.load(cases/obs/'raw.npz',allow_pickle=False) as z:
            ref=z['legal_raw_wave']
            clean=z['offline_clean_wave']
            savez(WORK/'vault'/f'{i}.npz',q=z['offline_target_q'],bg=z['offline_background_q'],x=z['offline_x_holdout'])
            assert np.array_equal(z['frequency_hz'],np.linspace(.5e9,4e9,141))
        for r in range(4):
            src=obs if r==0 else repeat[obs,r]['id']
            if r==0:
                raw=ref
            else:
                with np.load(art/P8.name/'repeat'/'legal'/(src+'.npz'),allow_pickle=False) as z:
                    raw=z['legal_raw_wave']
            n=raw.shape[-1]
            assert raw.shape==clean.shape==(8,141,n,n)
            front=uid()
            pocket=dict(prefix=raw[:-1])
            matched=cases/src/'matched.npz'
            if matched.exists():
                with np.load(matched,allow_pickle=False) as z:
                    for name in ('a','k','q'):
                        pocket[name]=z['legal_chart_'+name]
                    pocket['roots']=z['candidate_roots']
                    pocket['failed']=z['chart_failed']
                with np.load(matched.parent/'raw.npz') as y:
                    assert np.array_equal(raw[:-1],y['legal_raw_wave'][:-1])
            elif '__p4cf_' in src:
                exp=[v for v in parents if v.endswith('__matched_1x')].index(obs)
                with np.load(art/P4.parent.name/'c_freq'/'pred'/f'{exp}_{r+3}.npz') as z:
                    roots=z['roots']
                    roots[~z['valid']]=np.nan
                    pocket['roots']=roots
                with np.load(art/P4.parent.name/'c_freq'/'in'/f'{exp}.npz') as y:
                    assert np.array_equal(raw[:-1],y['waves'][r+3,:-1])
            else:
                with np.load(ROOT/repeat[obs,r]['source']) as z:
                    assert np.array_equal(raw[:-1],z['legal_raw_wave'][:-1])
                    pocket['roots']=z['candidate_roots']
            assert np.isfinite(pocket['roots']).all(axis=(-2,-1)).any(axis=1).all()
            savez(WORK/'inputs'/'ab'/(front+'.npz'),**pocket)
            designs=[(f'gauss{r}',0,0)]
            if r==0:
                designs += [(f'jump{m}',m,0) for m in range(1,5)]+[('shift',0,delta),('mixed',2,delta)]
            for cond,m,shift in designs:
                c=raw[-1].copy()
                signal=clean[-1].copy()
                if shift:
                    # Clamp at the physical edge. Assignment to instrument bins
                    # happens before the randomly located C-channel jump.
                    signal=signal[np.clip(np.arange(141)+shift,0,140)]
                if m:
                    signal[k[:m]] *= np.exp(1j*np.deg2rad(phi[:m]))[:,None,None]
                if shift or m:
                    c += signal-clean[-1]
                key=uid()
                savez(WORK/'inputs'/'c'/(key+'.npz'),c=c,ab=front)
                labels.append(dict(id=key,front=front,object=i,source=src,parent=obs,condition=cond,ports=n,
                                   shift=shift,jumps=k[:m].tolist(),degrees=phi[:m].tolist(),repeat=r,
                                   observation_id=src+'__p4v2f_'+cond,chart_cached=('a' in pocket)))
    assert len(labels)==120 and len({r['id'] for r in labels})==120
    (WORK/'vault'/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
    print('Prepared',len(labels),'sweeps,',len(set(r['front'] for r in labels)),'A/B entries')

if __name__=='__main__':
    run()
