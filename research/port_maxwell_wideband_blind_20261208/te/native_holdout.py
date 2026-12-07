"""Re-evaluate H2 under each sealed arm's own physical forward model."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.stats import chi2

from rig import FREQUENCIES, SIGMA, rms, split_wave
from vie import Electric

HERE=Path(__file__).resolve().parent
PRIORITY=('TEWB01','TEWB02','TEWB04','TEWB05','TEWB07','TEWB08')

def evaluate(cases,grids,budget,tag):
    if max(grids) >= 180:
        sys.path.append(str(HERE.parent / 'em'))
        from mac_memory_slot import reserve_mac_memory_slot
        reserve_mac_memory_slot('二维 TE 细网留出重解')
    begin,cpu=perf_counter(),process_time()
    out=HERE/'native_holdout';out.mkdir(exist_ok=True)
    scores={}
    for arm in ('te','te_drop','tm'):
        kind=arm.split('_')[0]
        empty=np.load(HERE/'legal'/f'{kind}_reference.npz')['empty'][-1]
        setup_begin=perf_counter()
        solvers=[Electric(n,FREQUENCIES[-1],kind,drop=arm=='te_drop') for n in grids]
        setup_wall_s=perf_counter()-setup_begin
        for case in cases:
            if not (HERE/'sealed'/f'{case}_{arm}.npz').exists():
                continue
            chosen=np.load(HERE/'sealed'/f'{case}_{arm}.npz')
            ix=int(np.flatnonzero(chosen['budgets_s']==budget)[0])
            coeff=chosen['coefficients'][ix].ravel()
            known=np.load(HERE/'scoring'/f'{case}_{kind}.npz')
            records=[]
            arrays={}
            timing=[]
            for n,em in zip(grids,solvers,strict=True):
                solve_begin=perf_counter()
                m=np.asarray(em.modes@coeff).reshape(em.width,em.width)
                wave,_,algebra,it=em.predict(m,empty,'h2',rtol=1e-9)
                timing.append({'n':n,'wall_s':perf_counter()-solve_begin,
                               'max_algebraic_residual':float(np.max(algebra)),
                               'iterations':np.asarray(it).tolist()})
                block=split_wave(wave,'h2')
                summary={}
                for key,value in block.items():
                    target=known[f'f1.18_{key}']
                    truth=known[f'clean_f1.18_{key}']
                    score=rms(value-target)/SIGMA
                    threshold=float(np.sqrt(chi2.ppf(.975,2*len(value))/(2*len(value))))
                    summary[key]={'sigma':score,'noiseless_sigma':rms(value-truth)/SIGMA,
                                  'threshold_sigma':threshold,'pass':score<=threshold,
                                  'absolute_rms':rms(value-target),'count':len(value)}
                    arrays[f'n{n}_{key}']=value
                    arrays[f'target{key}']=target
                    arrays[f'clean{key}']=truth
                records.append((n,summary,block))
            fine=records[-1]
            convergence=None
            if len(records)>1:
                prev=records[-2]
                convergence={key:rms(value-prev[2][key])/SIGMA for key,value in fine[2].items()}
            scores[case,arm]={'n':fine[0],'score_group':fine[1],'last_step_sigma':convergence,
                              'shared_arm_setup_wall_s':setup_wall_s,'solve_timing':timing}
            dest=out/f'{tag}_{case}_{arm}_{budget}.npz'
            tmp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**arrays)
            tmp.replace(dest)
    write_summary(out/f'{tag}_{budget}.json',cases,grids,budget,scores,
                  {'wall_s':perf_counter()-begin,'cpu_s':process_time()-cpu})


def write_summary(destination,cases,grids,budget,scores,timing):
    group={}
    for arm in ('te','te_drop','tm'):
        rows=[(case,s) for (case,a),s in scores.items() if a==arm]
        if rows:
            g=[s['score_group']['h2_cross'] for _,s in rows]
            vals=[x['sigma'] for x in g]
            group[arm]={'median_sigma':float(np.median(vals)),
                        'range_sigma':[min(vals),max(vals)],
                        'pass_count':sum(x['pass'] for x in g),'count':len(vals),
                        'max_grid_step_sigma':max((max(s['last_step_sigma'].values()) for _,s in rows
                                                  if s['last_step_sigma'] is not None),default=None)}
    paired=[]
    for case in cases:
        if (case,'te') in scores and (case,'te_drop') in scores:
            d=scores[case,'te_drop']['score_group']['h2_cross']['sigma']
            f=scores[case,'te']['score_group']['h2_cross']['sigma']
            paired.append(d-f)
    result={**timing,'grids':grids,'budget':budget,'arm_group':group,
            'full_te_vs_drop':{'wins':int(np.sum(np.array(paired)>0)), 'count':len(paired),
                              'paired_gain_sigma':paired},
            'records':{f'{case}_{arm}':v for (case,arm),v in scores.items()}}
    temporary=destination.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(result,indent=2)+'\n')
    temporary.replace(destination)
    print(json.dumps(result['arm_group'],indent=2),flush=True)


def merge(tags,budget,tag):
    out=HERE/'native_holdout'
    records={}
    sources={}
    grids=None
    for source in tags:
        raw=json.loads((out/f'{source}_{budget}.json').read_text())
        if grids is None:
            grids=raw['grids']
        if grids!=raw['grids']:
            raise ValueError('H2 batches must use matching grids')
        for key,score in raw['records'].items():
            case,arm=key.split('_',1)
            if (case,arm) in records:
                raise ValueError(f'Duplicate H2 record {key}')
            records[case,arm]=score
        sources[source]={k:v for k,v in raw.items() if k in ('wall_s','cpu_s')}
    cases=sorted({case for case,_ in records})
    write_summary(out/f'{tag}_{budget}.json',cases,grids,budget,records,{'source_timing':sources})


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--case',nargs='+',default=PRIORITY)
    a.add_argument('--grid',nargs='+',type=int,default=(80,))
    a.add_argument('--budget',type=int,default=180)
    a.add_argument('--tag',default='priority')
    a.add_argument('--merge',nargs='+',metavar='EXISTING_TAG')
    v=a.parse_args()
    if v.merge:
        merge(v.merge,v.budget,v.tag)
    else:
        evaluate(v.case,v.grid,v.budget,v.tag)
