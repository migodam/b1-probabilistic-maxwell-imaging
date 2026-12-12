"""Small, independent replay with NumPy only. No access to Fresnel measurements."""
from pathlib import Path
import csv
import numpy as np
D=Path(__file__).resolve().parent/'evidence'
def read(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))

def main():
    names={'TwoCubes':('target-01',1.35),'CubeSpheres':('target-03',1.6)}
    count=0; largest=0.
    scores=read('summary')
    assert len(scores)==14 and len(set((r['target'],r['arm']) for r in scores))==14
    trace=read('timecourse')
    with np.load(D/'materials.npz') as m:
        for r in scores:
            t,amp=names[r['target']]
            name=t+'_'+r['arm']
            valid=[h for h in trace if h['target']==r['target'] and h['arm']==r['arm']
                   and h['kind']=='audit' and float(h['wall'])<=210 and float(h['residual'])<=1e-5]
            best=min(valid,key=lambda h:float(h['fit']))
            assert int(best['step'])==int(r['best_step']) and best['accepted']=='True'
            np.testing.assert_allclose(float(best['fit']),float(r['fit']),rtol=1e-12)
            x=np.zeros(24**3);x[m[t+'_idx']]=m[name+'_proposals'][int(best['array'])]
            assert np.array_equal(x.reshape((24,)*3),m[name]) and np.min(x)>=0 and np.max(x)<=7
            ref=m[t+'_ref'].ravel(); frac=ref/amp; diff=x-ref
            inter=frac[x>=.5].sum()
            rms=lambda arr:float(np.sqrt(np.mean(arr**2)))
            actual={'real_contrast_relative_l2':np.linalg.norm(diff)/np.linalg.norm(ref),
                    'iou_in_box':inter/(frac.sum()+(x>=.5).sum()-inter),
                    'inside_pure_real_permittivity_rmse':rms(diff[frac>=1-1e-12]),
                    'outside_pure_real_permittivity_rms_over_air':rms(diff[frac<=1e-12])}
            err=max(abs(float(r[k])-v) for k,v in actual.items())
            assert err<1e-10
            largest=max(largest,err);count+=1
    spectra=read('spectrum')
    assert len(spectra)==4
    for r in spectra:
        tag='open' if r['reference']=='open' else 'loaded'
        with np.load(D/(r['target']+'_'+tag+'_spectra.npz')) as vals:
            for key in ('Born','CIE','CIE6','PR','DR'):
                w=vals[key]
                assert len(w)==960
                assert abs(max(abs(w))-float(r['rho_'+key]))<1e-12
            np.testing.assert_allclose(vals['DR'],.5*(1+vals['PR']),rtol=1e-12)
    witness=read('masked_spectrum')
    for r in witness:
        with np.load(D/(r['target']+'_masked_spectrum.npz')) as vals:
            assert abs(max(abs(vals[r['reference']]))-float(r['rho_CIE6']))<1e-12
    tails=read('dpcs_tail')
    assert len(tails)==2106 and all(float(r['op'])<=float(r['op_bound'])+1e-12<=.05000001 for r in tails)
    print(f'{count} accepted endpoints replayed, largest material metric difference {largest:.2e}.')
    print('20 eigenvalue arrays, 4 masked spectra and 2106 projected update bounds checked.')
if __name__=='__main__':main()
