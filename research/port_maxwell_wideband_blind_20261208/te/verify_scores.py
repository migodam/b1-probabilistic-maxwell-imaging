"""Recompute archived complex-wave summaries and make a wave-only bundle."""
import json
from pathlib import Path

import numpy as np

from geometry import CASES
from rig import SIGMA, rms

HERE=Path(__file__).resolve().parent
ARMS=('te','te_drop','tm')
BUDGETS=(30,90,180)
GRIDS=(180,240)
GROUPS=('h1_same','h1_cross','h2_same','h2_cross')


def checked_residual(records,keys,prefix,observed):
    return rms(np.concatenate([records[prefix+key]-observed[key] for key in keys]))/SIGMA


def verify():
    waves={}
    candidate_totals={'te':{str(b):0 for b in BUDGETS},'tm':{str(b):0 for b in BUDGETS}}
    max_training_delta=0.
    n_prefixes=0
    for case in CASES:
        for model in ('te','tm'):
            with np.load(HERE/'scoring'/f'{case}_{model}.npz') as data:
                waves.update({f'{case}/{model}/held_observed/{k}':data[k] for k in data.files})
            with np.load(HERE/'legal'/f'{case}_{model}.npz') as data:
                waves.update({f'{case}/{model}/train_observed/{k}':data[k] for k in data.files})
        for arm in ARMS:
            model=arm.split('_')[0]
            with np.load(HERE/'sealed'/f'{case}_{arm}.npz') as seal:
                sealed_coefficients=seal['coefficients']
                sealed_train_rms=seal['train_sigma']
                np.testing.assert_array_equal(seal['budgets_s'],BUDGETS)
            with np.load(HERE/'legal'/f'{case}_{model}.npz') as data:
                train={k:data[k] for k in data.files}
            for ix,budget in enumerate(BUDGETS):
                stem=HERE/'results'/f'{case}_{arm}_{budget}'
                score=json.loads(stem.with_suffix('.json').read_text())
                label=f'{case}/{arm}/{budget}'
                with np.load(stem.with_suffix('.npz')) as raw:
                    np.testing.assert_array_equal(raw['coefficients'],sealed_coefficients[ix])
                    observed_prefix='online_observed_'
                    predicted_prefix='online_predicted_'
                    train_keys=[k.removeprefix(observed_prefix) for k in raw.files if k.startswith(observed_prefix)]
                    assert len(train_keys)==6, label
                    for key in train_keys:
                        np.testing.assert_array_equal(raw[observed_prefix+key],train[key])
                        waves[f'{label}/train_predicted/{key}']=raw[predicted_prefix+key]
                    replay=checked_residual(raw,train_keys,predicted_prefix,train)
                    np.testing.assert_allclose(replay,score['online_training_replay_sigma'],atol=1e-12)
                    max_training_delta=max(max_training_delta,abs(replay-sealed_train_rms[ix]))
                    for kind in ('te','tm'):
                        prefix=f'{kind}_target_'
                        with np.load(HERE/'scoring'/f'{case}_{kind}.npz') as data:
                            target={k:data[k] for k in data.files}
                        held_keys=[k for k in target if k.startswith('f')]
                        assert len(held_keys)==8, (label,kind)
                        for key,value in target.items():
                            if '_h1_' in key or '_h2_' in key:
                                np.testing.assert_array_equal(raw[prefix+key],value)
                        for n in GRIDS:
                            grid=f'grid{n}_{kind}'
                            for group in GROUPS:
                                keys=[k for k in held_keys if k.endswith(group)]
                                assert keys, (label,kind,group)
                                observed=checked_residual(raw,keys,grid+'_',target)
                                np.testing.assert_allclose(observed,score[grid]['aggregate'][group]['sigma'],atol=1e-12)
                            for key in score[f'{kind}_refine_sigma']:
                                waves[f'{label}/{grid}/{key}']=raw[f'{grid}_{key}']
                        computed={key:rms(raw[f'grid240_{kind}_{key}']-raw[f'grid180_{kind}_{key}'])/SIGMA
                                  for key in score[f'{kind}_refine_sigma']}
                        for key,difference in computed.items():
                            np.testing.assert_allclose(difference,score[f'{kind}_refine_sigma'][key],atol=1e-12)
                        if max(computed.values())<=.25:
                            candidate_totals[kind][str(budget)]+=1
                n_prefixes+=1
    native=HERE/'native_holdout'
    native_meta=json.loads((native/'all_refined_180.json').read_text())
    own_count=0
    for stem,row in native_meta['records'].items():
        case,arm=stem.split('_',1)
        model=arm.split('_')[0]
        filenames=[p for p in native.glob(f'*_refined_{stem}_180.npz')]
        if len(filenames)!=1:
            raise ValueError(f'Expected one original array file for {stem}')
        with np.load(filenames[0]) as raw:
            for group in ('h2_same','h2_cross'):
                key=f'f1.18_{group}'
                target=waves[f'{case}/{model}/held_observed/{key}']
                np.testing.assert_array_equal(raw['target'+group], target)
                np.testing.assert_allclose(rms(raw['n180_'+group]-target)/SIGMA,
                                           row['score_group'][group]['sigma'],atol=1e-12)
                np.testing.assert_allclose(rms(raw['n180_'+group]-raw['n120_'+group])/SIGMA,
                                           row['last_step_sigma'][group],atol=1e-12)
                for n in (120,180):
                    waves[f'{case}/{arm}/180/own_n{n}/{group}']=raw[f'n{n}_{group}']
        own_count+=1
    temporary=HERE/'wave_evidence.tmp.npz'
    np.savez_compressed(temporary,**waves)
    temporary.replace(HERE/'wave_evidence.npz')
    result={'objects':len(CASES),'candidate_prefixes':n_prefixes,'own_h2_candidates':own_count,
            'wave_arrays':len(waves),'qualified_candidates_per_budget':candidate_totals,
            'max_training_rms_difference_online_vs_replay_sigma':max_training_delta}
    (HERE/'score_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    verify()
