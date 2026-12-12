"""Seal all forecasts before the first benchmark-vault read. This module cannot import an evaluator."""
from ports import *
from itertools import product
def expected(lock):
    return [J/'panel'/f'{n}_{s}_{a}.npz' for n,s,a in product(TARGETS,(70,80),lock['arms'])]
def main():
    lock=json.loads((E/'lock.json').read_text())
    reports=[];trials=[];jobs=[];front=[];inner=[]
    names=expected(lock)
    assert len(set(names))==12*len(lock['arms'])
    for path in names:
        data=json.loads(path.with_suffix('.json').read_text())
        assert data['policy']==lock['policy'] and data['machine']['model']==lock['model'] and data['backend'] in lock['backend']
        name,snr,arm=data['name'],data['snr'],data['arm']
        assert path.name==f'{name}_{snr}_{arm}.npz'
        assert set(data['endpoints'])==set(lock['endpoints'])
        ids=dict(target=name,snr=snr,arm=arm)
        with np.load(path) as result:
            assert all(np.isfinite(result[k]).all() for k in result.files)
            for stage,summary in data['endpoints'].items():
                x=result[stage+'_x']
                field=result[stage+'_material']
                assert x.shape==(12,)*3 and 0<=x.min() and x.max()<=5.5
                assert field.shape==(summary['grid'],)*3 and 0<=field.min() and field.max()<=5.5
                if summary['grid']==24:assert abs(mean12(field)-x).max()<1e-11
                else:assert np.array_equal(field,x)
                assert result[stage+'_h1'].shape==(4,24,2,4)
                assert result[stage+'_h2'].shape==(24,4,4)
                assert result[stage+'_fit'].shape==(4,24,4,4)
                assert summary['readout_error']<=1.e-5
                if arm in ('CAL','RAW'):
                    with np.load(path.parent/f'{name}_{snr}_A.npz') as ref:
                        comp=dict(**ids,stage=stage,**data['frontend'])
                        for key in ('input','history','x','material','fit','h1','h2'):
                            k=key if key in ('input','history') else stage+'_'+key
                            v=result[k];w=ref[k]
                            comp[key+'_rel']=rel(v,w)
                            comp[key+'_bit']=int(v.dtype==w.dtype and v.tobytes()==w.tobytes())
                        specs=[rel(v,w) for v,w in zip(result['history'],ref['history'])]
                        comp.update({f't{t:02d}':a for t,a in enumerate(specs)})
                        comp.update(worst_trajectory=max(specs))
                        front.append(comp)
                reports.append(dict(**ids,stage=stage,file=path.name,**summary))
        inner.extend(dict(**ids,**q) for q in data['quadratics'])
        for r in data['steps']:
            assert r['pde']<=1.e-5
            if r['accept'] and r['kind']!='transport':assert r['loss']<r['before']
            trials.append(dict(**ids,**r))
        pde=max(q['pde'] for engine in data['audit'] for q in engine)
        assert pde<=1.e-5
        jobs.append(dict(**ids,job_s=data['job_s'],job_cpu=data['job_cpu'],reading_s=data['reading_s'],
                 operating_load=data['load_at_start'],pde=pde,**data['machine'],**data['frontend']))
    for n,s in product(TARGETS,(70,80)):
        machines={(r['device'],r['hardware'],r['torch']) for r in jobs if r['target']==n and r['snr']==s}
        assert len(machines)==1
    write_csv(E/'quadratics.csv',inner)
    write_csv(E/'trajectory.csv',trials)
    write_csv(E/'jobs.csv',jobs)
    write_csv(E/'forecasts.csv',reports)
    write_csv(E/'front.csv',front)
    write_json(E/'prediction_seal.json',dict(complete=True,files=[p.name for p in names],policy=lock,
              count=len(reports),stages=lock['endpoints'],n_objects=len(TARGETS)))
    print(len(jobs),'jobs',len(reports),'forecasts ready for offline scoring')
if __name__=='__main__':main()
