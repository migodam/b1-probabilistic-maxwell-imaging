"""Aggregate train-only audit. No reading of truth, item labels or held-out waves."""
from run import *
from collections import Counter
def records(path):
    with path.open('r',encoding='utf8',newline='') as file:return list(csv.DictReader(file))
def summarize(arm,cohort,out):
    tag=f'{arm}_{cohort}'
    rows=records(out/f'fit_{tag}.csv')
    times=records(out/f'cost_{tag}.csv')[0]
    verify=records(out/f'audit_{tag}.csv')[0]
    assert len(rows)==int(times['n'])==int(verify['n'])==8
    hist=records(out/f'history_{tag}.csv')
    assert len(hist)==sum(int(r['nraw']) for r in rows)==8*13
    def vector(items,key):return np.array([float(r[key]) for r in items])
    dof=vector(rows,'dof')
    chi=vector(rows,'chi');chi0=vector(rows,'chi0')
    base=[r for r in hist if r['kind']=='free']
    start=vector(base,'dof')
    assert np.array_equal(vector(base,'chi'),chi0)
    count=Counter(r['kind'] for r in rows)
    return dict(arm=arm,cohort=cohort,n=8,**{k:count[k] for k in ('free',*KINDS)},
                rms0=np.sqrt(np.median(chi0)/1600),rms=np.sqrt(np.median(chi)/1600),
                dof0=np.median(start),dof=np.median(dof),less_chi=int((chi<chi0).sum()),
                delta_score=np.median(.5*(chi0-chi)+start-dof),
                nraw=len(hist),raw_cpu=vector(hist,'cpu').sum(),proxy_cpu=vector(rows,'proxy_cpu').sum(),
                fit_s=float(times['sec']),fit_cpu=float(times['cpu']),verify_s=float(verify['sec']),
                verify_cpu=float(verify['cpu']),MiB=max(float(times['MiB']),float(verify['MiB'])),
                eq_res=vector(hist,'residual').max(),s_err=float(verify['s_abs']),
                geom_err=float(verify['geom_abs']),average_err=float(verify['avg_abs']),
                chi_rel=float(verify['chi_rel']),score_rel=float(verify['score_rel']))
if __name__=='__main__':
    args=arguments()
    rows=[summarize(arm,args.cohort,args.out) for arm in args.arms]
    table(args.out/f'train_{args.cohort}.csv',rows)
    with (args.out/f'train_{args.cohort}.csv').open('r',encoding='utf8') as file:print(file.read())

