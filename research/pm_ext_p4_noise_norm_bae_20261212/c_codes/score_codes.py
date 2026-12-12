"""Post-seal scoring. Each row pools four frequencies of one object only."""
from common import (np, json, HERE, RUN, COUNT, TARGETS, KINDS, MODES, METHODS, FIT_FREQS, ACTIVE,
                    ids, writer, coded, load_states, upper, write_json)
from collections import Counter
from itertools import product


def rms(z):
    return np.sqrt(np.mean(np.abs(z)**2))


def rel(z, z0):
    return rms(z-z0)/rms(z0)


def check_closure():
    with (RUN/'sealed.json').open() as f:
        seal = json.load(f)
    assert seal['methods'] == list(METHODS)
    assert seal['files'] == [f'{i:03d}.npz' for i in range(COUNT)]
    for item in seal['files']:
        with np.load(RUN/'predictions'/item) as d:
            assert d['held'].shape == (4,len(METHODS),24,4,4)
            assert d['s'].shape == (4,len(METHODS),16,16)
            assert np.isfinite(d['held']).all() and np.isfinite(d['s']).all()
            assert np.all(d['nfev'] <= 60) and np.all(d['warm_nfev'] <= 10)
    return seal


def audit():
    seal = check_closure()
    tags = json.loads((RUN/'offline'/'labels.json').read_text())
    assert sorted(t['index'] for t in tags) == list(range(COUNT))
    assert [(t['name'], t['mode'], t['kind'], t['k']) for t in tags] == list(ids())
    with np.load(RUN/'legal'/'design.npz') as d:
        nom, new, fit = d['gamma'], d['new_gamma'], d['fit_codes']
        assert len({tuple(a) for a in np.vstack([fit, d['new_codes']])}) == 48
    result, costs, stress = [], [], []
    thermal_draws = {}
    err_forecast, err_thermal, err_gauge = [], [], []
    for tag in tags:
        idx = tag['index']
        filename = f'{idx:03d}.npz'
        name, k = tag['name'], tag['k']
        with np.load(RUN/'legal'/filename) as d:
            y, sigma = d['y'], float(d['sigma'])
        norm = np.sqrt(2)*sigma
        with np.load(RUN/'offline'/filename) as d:
            held_true, measured, s_true = d['held'],d['measured'],d['s']
            clean, delta, order = d['clean'],d['delta'],d['order']
            loc, gdelta = d['hidden'], d['gamma_delta']
            signs, step = d['sign'],d['state_delta']
        noise = y-clean-delta
        if name not in thermal_draws:
            thermal_draws[name] = noise
        err_thermal.append(float(np.max(abs(noise-thermal_draws[name]))))
        bad = np.zeros(24,dtype=bool)
        bad[order] = True
        assert np.max(abs(delta[:,~bad])) < 2e-13
        assert np.count_nonzero(gdelta) == 4*k
        if k:
            for rank, (c,p) in enumerate(zip(order,loc)):
                change = upper(delta[:,c])
                fault_level = rms(change)/norm
                state = int(fit[c,p])
                setting = float(signs[rank]*15) if tag['kind']=='jump' else int((state+step[rank])%3)
                stress.append(dict(**tag, position=rank+1, code_0based=c, hidden_0based=p,
                                   port_0based=np.setdiff1d(np.arange(16),ACTIVE)[p], nominal_state=state,
                                   jump_deg_or_stuck_state=setting, delta_gamma_rms=rms(gdelta[:,c,p]),
                                   faulty_sigma=fault_level, faulty_relative=rms(change)/rms(upper(clean[:,c])),
                                   overall_sigma=rms(upper(delta))/norm,
                                   overall_relative=rms(upper(delta))/rms(upper(clean))))
        with np.load(RUN/'predictions'/filename) as d:
            pred = dict(d)
        for mi, method in enumerate(METHODS):
            shat = pred['s'][:,mi]
            held = pred['held'][:,mi]
            fit_wave = np.array([coded(s,g) for s,g in zip(shat,nom)])
            test_wave = np.array([coded(s,g) for s,g in zip(shat,new)])
            err_forecast.append(float(np.max(abs(test_wave-held))))
            gauge = pred['signs'][:,mi]
            sraw = shat*gauge[:,None,:]*gauge[:,:,None]
            fit_raw = np.array([coded(s,g) for s,g in zip(sraw,nom)])
            err_gauge.append(float(np.max(abs(fit_wave-fit_raw))))
            w = pred['w'][:,mi]
            hsig = rms(upper(held-held_true))/norm
            obj = dict(**tag, method=method, new_clean_sigma=hsig,
                       new_noisy_sigma=rms(upper(held-measured))/norm,
                       new_relative=rel(upper(held),upper(held_true)),
                       s_relative=rel(shat,s_true), s_raw_relative=rel(sraw,s_true),
                       fit_sigma=rms(upper(fit_wave-y))/norm,
                       fit_clean_sigma=rms(upper(fit_wave-clean))/norm,
                       smax_max=pred['smax'][:,mi].max(),
                       nonpassive=int((pred['smax'][:,mi]>1+1e-10).sum()),
                       outlier_weight=w[:,bad].mean() if k else '',
                       inlier_weight=w[:,~bad].mean(),
                       seconds=pred['seconds'][:,mi].sum(), cpu=pred['cpu'][:,mi].sum(),
                       nfev=int(pred['nfev'][:,mi].sum()+pred['warm_nfev'][:,mi].sum()),
                       cap_count=int((pred['stop'][:,mi]=='limit').sum()),
                       thermal_sigma=sigma, noise_sigma=rms(upper(noise))/norm)
            result.append(obj)
            for fi,f in enumerate(FIT_FREQS):
                row = dict(index=idx, method=method, freq_GHz=f)
                for key in ('warm_nfev','warm_stop','nfev','accepted','stop','cost','fit_sigma',
                            'smax','seconds','cpu','warm_seconds'):
                    row[key] = pred[key][fi,mi]
                costs.append(row)
    assert max(err_forecast) < 2e-12 and max(err_thermal) < 2e-13 and max(err_gauge) < 2e-12
    index = {(r['name'],r['mode'],r['kind'],r['k'],r['method']):r for r in result}
    for r in result:
        base = index[r['name'],r['mode'],'clean',0,r['method']]
        l2 = index[r['name'],r['mode'],r['kind'],r['k'],'L2']
        r['ratio_to_own_clean'] = r['new_clean_sigma']/base['new_clean_sigma']
        r['ratio_to_L2'] = r['new_clean_sigma']/l2['new_clean_sigma']
        r['efficiency_vs_L2'] = 1/r['ratio_to_L2']**2
    summary = []
    for mode, counts in MODES.items():
        for kind, k in [('clean',0), *product(KINDS,counts)]:
            for m in METHODS:
                group = [index[n,mode,kind,k,m] for n in TARGETS]
                row = dict(mode=mode,kind=kind,k=k,method=m)
                for field in ('new_clean_sigma','new_noisy_sigma','new_relative','s_relative',
                              's_raw_relative','fit_sigma','fit_clean_sigma','smax_max',
                              'seconds','cpu','ratio_to_own_clean','ratio_to_L2',
                              'efficiency_vs_L2','inlier_weight'):
                    row[field] = float(np.median([r[field] for r in group]))
                row['outlier_weight'] = np.median([r['outlier_weight'] for r in group]) if k else ''
                for field in ('nonpassive','nfev','cap_count'):
                    row[field] = sum(r[field] for r in group)
                row['paired_wins'] = int(sum(r['ratio_to_L2'] < 1 for r in group))
                row['doubled'] = int(sum(r['ratio_to_own_clean'] >= 2 for r in group))
                row['worst_new_clean_sigma'] = max(r['new_clean_sigma'] for r in group)
                row['worst_ratio_to_own_clean'] = max(r['ratio_to_own_clean'] for r in group)
                summary.append(row)
    thresholds = []
    for mode, counts in MODES.items():
        for kind, m in product(KINDS, METHODS):
            by_k = [r for r in summary if r['mode']==mode and r['kind']==kind and r['method']==m]
            threshold = next((r['k'] for r in by_k if r['ratio_to_own_clean']>=2),f'>{counts[-1]}')
            thresholds.append(dict(mode=mode,kind=kind,method=m,first_tested_k_ge_2x=threshold))
    for file, rows in [('per_object',result),('summary',summary),('stops',costs),
                       ('stress',stress), ('thresholds',thresholds), ('observations',tags)]:
        writer(HERE/f'{file}.csv',rows)
    report = dict(anonymous_observations=len(tags), pooled_results=len(result), fits=len(costs),
                  shared_warm_fits=len(costs)//len(METHODS), max_noise_delta=max(err_thermal),
                  max_held_reload=max(err_forecast), max_signed_train_delta=max(err_gauge),
                  wall_all_fits_once_s=sum(r['seconds'] for r in costs)-
                    (len(METHODS)-1)*sum(r['warm_seconds'] for r in costs if r['method']=='L2'),
                  stop_counts=dict(Counter(r['stop'] for r in costs)),
                  warm_stop_counts=dict(Counter(r['warm_stop'] for r in costs if r['method']=='L2')),
                  total_nonpassive=sum(r['nonpassive'] for r in result),
                  checks=json.loads((RUN/'checks.json').read_text()))
    write_json(HERE/'summary.json', report)
    print(report)


if __name__=='__main__':
    audit()
