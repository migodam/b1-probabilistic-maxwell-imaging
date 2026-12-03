"""Recompute compact-array scores from separately archived predictions."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE/'compact_data'
OUT=HERE/'compact_results'


def npz(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def relative(d,r):
    return np.linalg.norm(d)/np.linalg.norm(r)


def main():
    config=json.loads((OUT/'comparison.json').read_text())
    truth=npz(SRC/'truth_scoring.npz')
    fit=npz(SRC/'fit_observations.npz')
    hold=npz(SRC/'frequency_holdout.npz')
    audits=[]
    assert len(config['rows'])==22
    for r in config['rows']:
        assert r['status']=='finite_prediction'
        p=r['material_array']
        i=r['case_index']
        sealed=npz(OUT/'predictions'/p)
        score=npz(OUT/p)
        for key in sealed:
            np.testing.assert_array_equal(sealed[key],score[key])
        np.testing.assert_array_equal(sealed['fit_target_observation'],fit['raw_obs'][i,-1])
        np.testing.assert_array_equal(score['held_observed_difference'],
                                      hold['raw_obs'][i,-1]-hold['raw_obs'][i,0])
        np.testing.assert_array_equal(score['held_clean_difference'],
                                      truth['raw_clean'][1,i,-1]-truth['raw_clean'][1,i,0])
        x=sealed['material'].ravel()
        target=truth['coarse'][i]
        a,b=abs(x)>=.35,abs(target)>=.35
        iou=np.sum(a&b)/max(np.sum(a|b),1)
        true=score['held_clean_difference']
        check=(relative(x-target,target),iou,relative(score['held_wave_prediction']-true,true),
               relative(score['held_common_physics_prediction']-true,true))
        fields=('material_l2_relative','support_iou','held_wave_relative_clean','held_common_physics_relative')
        np.testing.assert_allclose(check,[r[k] for k in fields],rtol=2e-14,atol=2e-16)
        assert sealed['observed_fit_id'].item()==fit['observation_ids'][i]
        assert r['hold_id']==hold['observation_ids'][i] and r['hold_id']!=r['observation_id']
        audits.append(dict(prediction=p,fit_id=r['observation_id'],hold_id=r['hold_id'],
                           scores_recomputed_from_original_arrays=True))
    for i in (0,2):
        np.testing.assert_array_equal(truth['raw_noise'][:,i],truth['raw_noise'][:,i+1])
    checks=dict(rows=audits,paired_noise_identical=True,count=len(audits))
    (OUT/'score_audit.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Verified',len(audits),'material, support and dual holdout scores')


if __name__=='__main__':
    main()
