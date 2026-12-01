"""Re-select saved online checkpoints and score their independent reference and holdout arrays."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from audit_continuous_shapes import gaussian_moments, sharp_moments


def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), np.finfo(float).tiny))


@lru_cache(maxsize=10)
def integrals(shape,n):
    return gaussian_moments(n) if shape=='gaussian' else sharp_moments(shape,n)


def verify_attribution(root):
    by_layout = []
    for path in sorted((root / 'scored').glob('*/complete.json')):
        result = json.loads(path.read_text())
        official = result['attribution']
        arms = result['inverse_rows']
        best = min(arms, key=lambda v: v['training_noisy'])
        assert best['name'] == official['winner']
        lookup = {v['restart']: v for v in result['restart_rows']}
        online = best['training_noisy']
        kept = min(online, lookup['noisy_continue']['loss'])
        reached = min(kept, lookup['noisy_projection']['loss'])
        gain = (kept**2 - reached**2) / online**2
        budget = (online**2 - kept**2) / online**2
        assert abs(official['distinct_start_additional_gain_fraction']-gain) < 2e-12
        assert abs(official['budget_gain_fraction']-budget) < 2e-12
        with np.load(path.parent / 'predictions.npz') as f:
            truth = f['replay_truth']
            fields = f['online_y_coarse']
            summed = truth + f['repr_vec'] + f['shift_vec'] + f['discrete_vec']
            closure = rel(summed,fields)
            assert closure < 1e-11
            segment = f['segment_train'].tolist() if 'segment_train' in f.files else None
        by_layout.append(dict(layout=path.parent.name, shape=best['shape'], pol=best['pol'],
                              n=best['n'], basis=best['basis'], state=best['state'],
                              online_fit=online, online_arm=best['name'],
                              noisy_continuation=lookup['noisy_continue']['loss'],
                              noisy_projection_restart=lookup['noisy_projection']['loss'],
                              clean_continuation=lookup['clean_continue']['loss'],
                              clean_projection_restart=lookup['clean_projection']['loss'],
                              noisy_continue_stop=lookup['noisy_continue']['stop'],
                              noisy_projection_stop=lookup['noisy_projection']['stop'],
                              continue_projected_gradient_range=[lookup['noisy_continue']['lower_pg'],
                                                                 lookup['noisy_continue']['upper_pg']],
                              projected_start_gradient_range=[lookup['noisy_projection']['lower_pg'],
                                                              lookup['noisy_projection']['upper_pg']],
                              additional_gain_sq_frac=gain,budget_gain_sq_frac=budget,
                              complex_energy_replay=closure, segment_train=segment))
    return by_layout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    root=args.run
    if not args.partial:
        assert (root/'offline_scored.json').exists()
    wall,cpu=perf_counter(),process_time()
    n_audit=0
    jobs=[]
    scores=[]
    for path in sorted((root/'online').glob('*/*.json')):
        if path.name=='complete.json':
            continue
        with path.open() as f:
            record=json.load(f)
        s=record['summary']
        with np.load(root/'obs'/f'{s["id"]}.npz') as f:
            y=f['y']
        with np.load(root/'offline'/f'{s["id"]}.npz') as f:
            clean=f['clean']
            train=np.ix_(f['rx_train'],f['tx_train'])
            hold=np.ix_(f['rx_out'],f['tx_out'])
        with np.load(path.with_suffix('.npz')) as f:
            material=f['m']
            fields=f['audit_pred']
            history=f['audit_m']
        audit=record['audits']
        replays=np.array([rel(pred,y) for pred in fields])
        eligible=np.array([bool(a['solution_residual']<=1e-8 and a['cpu_s']<=record['stats']['max_cpu_s']) for a in audit])
        assert np.array_equal(eligible, [a['eligible'] for a in audit])
        assert np.max(abs(replays-[a['train_rel'] for a in audit]))<2e-12
        best=np.min(replays[eligible])
        index=next(i for i,a in enumerate(audit) if a['iteration']==s['selected_iteration'])
        assert eligible[index] and replays[index]<=best+2e-12 and np.array_equal(history[index],material)
        assert material.min()>=-1e-8 and material.max()<=6.5+1e-8
        mean,second=integrals(s['shape'],s['n'])
        material_error=float(np.sqrt(np.sum(second - 2*mean*material+material*material)/np.sum(second)))
        item=dict(layout=s['layout'],shape=s['shape'],pol=s['pol'],n=s['n'],state=s['state'],basis=s['basis'],
                  method=s['method'],start=s['style'],iteration=s['selected_iteration'],training_actual=replays[index],
                  independent_geometry_relative_l2=material_error,num_checkpoints=len(audit))
        n_audit+=len(audit)
        target=root/'scored'/s['layout']
        if (target/'complete.json').exists():
            batch=json.loads((target/'complete.json').read_text())
            app=next(r for r in batch['inverse_rows'] if r['name']==s['name'])
            with np.load(target/'predictions.npz') as f:
                prediction=f[f"{s['name']}_best_y"]
            assert rel(prediction[train],fields[index])<3e-10
            holdout=rel(prediction[hold],clean[hold])
            assert abs(holdout-app['clean_both'])<2e-12
            item.update(clean_both=holdout,expected_sampled_geometry_l2=app['material_rel'],
                        independent_minus_sampled_geometry_l2=material_error-app['material_rel'])
            scores.append(item)
        jobs.append(item)
    if not args.partial:
        declared=json.loads((root/'offline_scored.json').read_text())
        assert sum(len(a['inverse_rows']) for a in declared['values'])==len(scores)==len(jobs)
    attributions = [] if args.partial else verify_attribution(root)
    data=dict(partial=args.partial,arms=len(jobs),checkpoints=n_audit,official_scored_arms=len(scores),
              verified_attributions=attributions,
              cost=dict(wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu),rows=jobs)
    name='partial_inverse_checks.json' if args.partial else 'saved_inverse_checks.json'
    (root/'review'/name).write_text(json.dumps(data,indent=2)+'\n')
    print(len(jobs),n_audit,len(scores))


if __name__=='__main__':
    main()
