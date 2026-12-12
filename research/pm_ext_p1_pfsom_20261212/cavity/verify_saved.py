"""Audit the scored arrays directly, without rerunning the optimizers or original metric helpers."""
from common import *
import csv

TABLE = HERE/'evidence'


def read(name):
    with (TABLE/name).open(newline='') as source:
        return list(csv.DictReader(source))


def check():
    rows = read('by_object.csv')
    pairs = read('equal_steps.csv')
    assert len(rows)==96 and len(pairs)==48
    assert len(set((r['geometry'],r['object'],r['method']) for r in rows))==96
    assert len(read_json(CACHE/'seal.json')['rows'])==84
    delta = []
    dims = []
    observations = set()
    for geo in GEOS:
        vault = read_npz(PARENT/geo/'sealed.npz')
        for idx in range(6):
            obj = f'pmpc09_3d_{idx+1:02}'
            id_ = f'{obj}/{geo}/{COND}'
            ref = vault['truth'][idx].ravel()
            with np.load(ANCHOR/f'{geo}__{obj}__truth__switch.npz',allow_pickle=False) as a:
                k,rank,n = a['dimension_cutoffs']
                V = a['right_singular_vectors'][:,k:rank]
                assert rank==156 and n==216
            dims.append(int(k))
            def validate(est,r):
                x=est['x'].ravel()
                weak=V@(V.T@(x-ref))
                w=weak@weak
                relative=np.linalg.norm(x-ref)/np.linalg.norm(ref)
                delta.extend((abs(float(r['error_weak_energy'])-w),
                              abs(float(r['error_weak_over_truth'])-w/(ref@ref)),
                              abs(float(r['rel_l2'])-relative)))
                for wave in ('h1','h2'):
                    y=est[wave]
                    d=y-vault[f'{wave}_clean'][idx]
                    y0=vault[f'{wave}_clean'][idx]-vault[f'{wave}_empty']
                    if wave=='h2':
                        d,y0=np.triu(d),np.triu(y0)
                    ratio=np.linalg.norm(d)/np.linalg.norm(y0)
                    delta.append(abs(float(r[wave+'_clean_norm'])-ratio))
            for r in rows:
                if r['geometry']!=geo or r['object']!=obj: continue
                method=r['method']
                assert r['observation_id']==id_
                observations.add(id_)
                scored=read_npz(endpoint(geo,idx,method,'scored'))
                validate(scored,r)
                np.testing.assert_array_equal(ref,scored['truth'])
                source=read_npz(ROOT/r['source'])
                np.testing.assert_array_equal(scored['x'],source['x'].ravel())
                meta=json.loads(source['receipt'].item())
                assert meta['in_budget'] and len(meta['elapsed'])==meta['nfev']<=MAX_N
                if method in ('pf','pf-a','som','tsom'):
                    steps=int(np.count_nonzero(np.asarray(meta['elapsed'])<=LIMIT))
                    selected=int(np.argmin(meta['objective'][:steps]))
                    np.testing.assert_array_equal(scored['x'],source['x_trace'][selected])
                    assert int(r['selected_step'])==selected
            matched=[q for q in pairs if q['geometry']==geo and q['object']==obj]
            assert len(matched)==4 and len(set(q['n_prefix'] for q in matched))==1
            for r in matched:
                m=r['method']
                z=read_npz(endpoint(geo,idx,m))
                meta=json.loads(z['receipt'].item())
                L=int(r['n_prefix'])
                assert meta['elapsed'][L-1]<=LIMIT
                best=int(np.argmin(meta['objective'][:L]))
                prefix=read_npz(endpoint(geo,idx,m,'equal_steps'))
                np.testing.assert_array_equal(prefix['x'],z['x_trace'][best])
                validate(prefix,r)
    assert len(observations)==12 and np.max(delta)<1e-10
    info=dict(full_rows=len(rows),equal_step_rows=len(pairs),unique_observations=len(observations),
              scalar_checks=len(delta),max_abs_error=float(np.max(delta)),effective_ranks=dims,
              wall_exceeded=sum(r['wall_crossed']=='True' for r in rows if r['method']!='archive'),
              by_geometry={g:sum(r['wall_crossed']=='True' for r in rows if r['geometry']==g and r['method']!='archive') for g in GEOS})
    print(info)
    (TABLE/'saved_replay.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
