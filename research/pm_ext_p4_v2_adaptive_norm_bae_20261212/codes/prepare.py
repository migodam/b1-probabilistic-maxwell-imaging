"""Offline source adapter. No test label or source ID exported to the detector."""
from paths import (np, json, OUT, OLD, TARGETS, N, METHODS, FIT_FREQS, write_npz, write_json,
                   load_states, perf_counter)


def prepare():
    tic = perf_counter()
    if (OUT/'pred').exists():
        raise RuntimeError('Use a fresh PM_CODES_V2 directory for generation')
    source = json.loads((OLD/'offline'/'labels.json').read_text())
    assert len(json.loads((OLD/'sealed.json').read_text())['files']) == 84
    mapping = {(r['name'], r['mode'], r['kind'], r['k']):r['index'] for r in source}
    with np.load(OLD/'legal'/'design.npz') as d:
        code = d['fit_codes']
        write_npz(OUT/'legal'/'design.npz', codes=code, background_s=d['background'],
                  gamma=d['gamma'], new_gamma=d['new_gamma'], new_codes=d['new_codes'],
                  n=12, n_truth=24, frequency_ghz=FIT_FREQS)
    rng = np.random.default_rng(261212720)
    numbers = [*rng.permutation(30),*(30+rng.permutation(6))]
    labels = []
    for j,(target,k,mode) in enumerate([*((t,k,'parent') for t in TARGETS for k in range(5)),
                                        *((t,0,'thermal') for t in TARGETS)]):
        i = int(numbers[j])
        source_k = 4 if k==3 else k
        kind = 'stuck' if k else 'clean'
        prior_id = mapping[target,mode,kind,source_k]
        prior_name = f'{prior_id:03d}.npz'
        filename = f'{i:03d}.npz'
        with np.load(OLD/'legal'/prior_name) as d:
            y,sigma = d['y'],d['sigma']
        with np.load(OLD/'offline'/prior_name) as d:
            order, hidden = d['order'][:k],d['hidden'][:k]
            actual = code.copy()
            actual[order,hidden] = (code[order,hidden]+d['state_delta'][:k])%3
            delta = np.zeros_like(y)
            delta[:,order] = d['delta'][:,order]
            if k==3:
                j0 = mapping[target,mode,'clean',0]
                with np.load(OLD/'legal'/f'{j0:03d}.npz') as z:
                    y = z['y'] + delta
            assert np.count_nonzero(actual!=code)==k
            write_npz(OUT/'offline'/filename, held=d['held'], measured=d['measured'],s=d['s'],
                      order=order, hidden=hidden, code=actual, delta=delta)
        write_npz(OUT/'legal'/filename,y=y,sigma=sigma)
        if k!=3:
            with np.load(OLD/'predictions'/prior_name) as d:
                ix = [METHODS.index(m) for m in ('L2','Student')]
                cached = {key:d[key][:,ix] for key in ('s','seconds','cpu','nfev','stop','warm_nfev','warm_seconds')}
            write_npz(OUT/'pilot'/filename,**cached)
        labels.append(dict(i=i,target=target,k=k,mode=mode,kind=kind,
                           source=f'pm_highres3d_20261211_{target}_70_coded',
                           p4_packet=prior_id, prefix_only=bool(k==3)))
    assert sorted(t['i'] for t in labels)==list(range(N))
    write_json(OUT/'offline'/'labels.json',sorted(labels,key=lambda t:t['i']))
    print(f'{N} anonymous inputs generated in {perf_counter()-tic:.3f} s')


if __name__=='__main__':
    prepare()
