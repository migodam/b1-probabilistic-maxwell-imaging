"""Exact five-object empirical bootstrap and cell-average representation floors after seal."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from counterexamples import find_project


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(find_project(None)/"research/base_polarization_20261202"))
    from materials import moments
    raw=json.loads(args.replay.read_text())["rows"]
    indexed={(v["unit"],v["method"]):v for v in raw}
    units=sorted({u for u,_ in indexed})
    indexes=np.asarray(list(product(range(len(units)),repeat=len(units))))
    comparisons=[]
    for method,ref in (("rff_matched","fourier_matched"),("rff","rff_fixed"),
                       ("rff","pixel_tv"),("rff","dbim_tv"),("rff","soft_cie"),("rff_q3","rff")):
        for metric in ("direct_material","direct_inside","direct_bg_rms","direct_coarse_dual_holdout",
                       "observed_train"):
            left=np.array([indexed[u,method][metric] for u in units])
            right=np.array([indexed[u,ref][metric] for u in units])
            diff=left-right
            lo,hi=np.quantile(diff[indexes].mean(axis=1),(.025,.975))
            comparisons.append(dict(method=method,reference=ref,metric=metric,left=left.tolist(),
                                    right=right.tolist(),ordered_differences=diff.tolist(),
                                    mean_left=float(left.mean()),mean_right=float(right.mean()),
                                    mean_difference=float(diff.mean()),wins=int(sum(diff<0)),
                                    empirical_percentile95=[float(lo),float(hi)]))
    floors=[]
    for unit in units:
        by_q={}
        for q in (16,32,64):
            moment=moments(unit,32,sub=q)
            by_q[q]=float(np.sqrt(max(0.,1-np.sum(moment["mean"]**2)/np.sum(moment["square"]))))
        neural=[x for x in raw if x["unit"]==unit and (x["method"].startswith("rff") or
                x["method"] in {"siren","levelset","adam","gn"})]
        best=min(neural,key=lambda x:x["direct_material"])
        floors.append(dict(unit=unit,cell_midpoint_floors=by_q,
                           network_methods_with_error_below_floor_at_q16=[x["method"] for x in neural
                               if x["direct_material"]<by_q[16]],
                           posthoc_lowest_network=best["method"],lowest_network_error=best["direct_material"]))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from fields import Field, ParameterMap, Sampling
    hidden_moves=[]
    for v in raw:
        if v['method']!='rff_matched':
            continue
        stem=args.run/'lanes'/v['id']/v['method']
        rec=json.loads(stem.with_suffix('.json').read_text())
        selected=next(z for z in rec['rows'] if z['audit']==v['audit'])
        net=Field('rff',rec['box'][1],rec['seed'],rec['initial'],n=rec['n'])
        chart=ParameterMap(net,Sampling.build(rec['n'],1))
        with np.load(stem.with_suffix('.npz')) as file:
            displacement=file['latent'][selected['array_index']]-chart.initial.numpy()
        hidden_mask=np.concatenate([np.full(length,not name.startswith('output.'))
                                     for name,shape,length in chart.spec])
        hidden_moves.append(dict(unit=v['unit'],hidden_weight_displacement_norm=float(np.linalg.norm(
                                     displacement[hidden_mask])),
                                 head_weight_displacement_norm=float(np.linalg.norm(displacement[~hidden_mask]))))
    out=dict(units=units,bootstrap_resamples=len(indexes),
             definition="Paired difference = named method minus reference. Exact enumeration of all "
                        "5^5 object-resamples, percentile interval for empirical distribution, "
                        "not population coverage for this non-random cohort.",
             comparisons=comparisons,floors=floors,matched_rff_weight_changes=hidden_moves)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
