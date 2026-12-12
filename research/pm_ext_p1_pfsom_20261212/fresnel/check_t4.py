"""Validate 48³ CPU vs GPU waves before reading the observed scan."""
from pathlib import Path
import numpy as np,json,csv
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'.artifacts'/HERE.parent.name/'fresnel'

def main():
    rows=[]
    for case in ('target-01','target-03'):
        for arm in ('dbim','som','tsom'):
            original=OUT/'main'/case/arm
            with np.load(original/'prediction48.npz',allow_pickle=False) as a:
                keys,wave=a['keys'],a['waveform']
            meta=json.loads((original/'readout48.json').read_text())
            tones={record['MHz']:record for record in meta['tones']}
            assert set(tones)=={7500,7750,8000} and meta['max_residual']<=1.e-5
            assert np.isfinite(wave).all() and len(wave)==meta['n']
            for freq in (7500,7750,8000):
                mask=keys[:,0]==freq
                file=OUT/'t4'/f'{case}_{arm}_{freq}.npz'
                with np.load(file,allow_pickle=False) as a:
                    assert np.array_equal(keys[mask],a['keys'])
                    assert (a['keys'][:,4]==1).all()
                    hi=a['waveform']
                    assert np.isfinite(hi).all()
                    info=json.loads(a['info'].item())
                    assert (case,arm,freq)==(info['case'],info['method'],info['MHz'])
                    assert a['rho'].shape==(36,) and np.isfinite(a['rho']).all()
                    assert a['rho'].max()==info['state_max']<=1.e-5
                y=wave[mask]
                assert y.shape==hi.shape
                rows.append(dict(**info,primary_cpu='Colab' if arm=='dbim' else 'M4',
                       cpu_wall=tones[freq]['seconds'],cpu_rho=tones[freq]['residual'],
                       n=len(y),reference_norm=np.linalg.norm(y),delta_norm=np.linalg.norm(hi-y),
                       relative_to_cpu=np.linalg.norm(hi-y)/np.linalg.norm(y)))
    assert len(rows)==18
    with (HERE/'evidence/t4_check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('rows',len(rows),'complex samples',sum(r['n'] for r in rows))
    for k in ('relative_to_cpu','state_max','cpu_rho','wall','cpu_wall','shared_setup_elapsed'):
        v=[r[k] for r in rows]
        print(k,'median',np.median(v),'maximum',max(v),'sum',sum(v))

if __name__=='__main__':main()
