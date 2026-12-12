"""Re-score archived predictions against original arrays. No optimization."""
import numpy as np
import csv
from fit import DATA, LEGAL, load
from audit import SCORE, REL, material, err_wave
from pmchwt import Surface
from check import mie_far


def rows(name):
    with (DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def check():
    summary={}
    for arm in ['pmchwt','fft','quantized']:
        scores=rows(arm+'_scores')
        trials=rows(arm+'_trials')
        frozen=load(DATA/(arm+'_sealed.npz'))
        blobs=load(DATA/(arm+'_waves.npz'))
        fixed=rows(arm+'_fixed')
        assert len(scores)==12 and len(trials)==504 and len(frozen)==24
        assert len(fixed)==(48 if arm=='fft' else 60)
        med=[]
        for row in scores:
            key=row['id']
            q=load(SCORE/(key+'.npz'))
            z=load(LEGAL/(key+'.npz'))
            x=frozen[key+'_params']
            wave=blobs[key+'_wave']
            train=frozen[key+'_fitwave']
            assert np.array_equal(q['target'][q['fit']],z['y'])
            assert REL(wave[:14,:6],train)<1e-7
            assert REL(mie_far(q['radius'],q['eps'],q['center'],q['tx'],q['tx_pol'],
                               q['rx'],q['rx_pol'],order=24),q['target_clean'])<1e-12
            truth=np.r_[q['radius'],q['eps'].real,q['eps'].imag,q['center']]
            labels=material(x,truth)
            metrics=err_wave(wave,q,float(z['sigma']))
            for k,v in {**labels,**metrics}.items():
                assert np.isclose(v,float(row[k]),rtol=2e-9,atol=1e-11), (key,k,v,row[k])
            choices=[float(o['train_sigma']) for o in trials
                     if o['id']==key and float(o['state_error'])<=1e-7]
            assert np.isclose(min(choices),metrics['fit_noisy'],rtol=1e-7)
            if arm!='fft':
                assert REL(Surface(q,8).evaluate(x),wave)<1e-11
            med.append([labels['chi_rel_l2'],metrics['held_rel'],metrics['held_noisy']])
        for row in fixed:
            key=row['id']
            q=load(SCORE/(key+'.npz'))
            wave=blobs[key+'_fixed_'+row['grid']+'_'+row['subcell']]
            diff=REL(wave,q['target_clean'])
            assert np.isclose(diff,float(row['clean_rel']),rtol=1e-7,atol=1e-15)
            if arm!='fft' and row['grid']=='12':
                assert diff<1e-12
        summary[arm]=np.median(np.asarray(med),axis=0)
    print('Median relative contrast, relative held wave, noisy held RMS/sigma')
    for arm,s in summary.items():
        print(f'{arm:12s}', *[f'{x:.7g}' for x in s])


if __name__=='__main__':
    check()
