"""Exact normal-tail risk and stratified simulation uncertainty. Archives use 16 equally sampled classes."""
from common import *
import csv
from scipy.stats import binom
from scipy.special import log_ndtr,logsumexp
from scipy.signal import fftconvolve
def replay(stat):
    f=np.load(OUT/f"finite_{stat['arm']}_{stat['weights']}_{float(stat['amp']):g}.npz")
    # Uniform two signs and 16 classes. Condition the exact sign risk on all pilot labels being correct.
    p=ndtr(-.5*np.sqrt(f['tail'].diagonal()))
    logmiss=(logsumexp(log_ndtr(-f['margin']))-np.log(32))/np.log(10)
    nrep=f['decision'].shape[-1]
    n=f['decision'].size
    assert int(stat['miss'])==0 and int(stat['n'])==n
    # Given no pilot mistakes, 2048 iid Bernoulli tests within each class. Independent among classes.
    pieces=[binom.pmf(np.arange(2*nrep+1),2*nrep,pi) for pi in p]
    while len(pieces)>1:
        pieces=[np.maximum(0,fftconvolve(a0,a1)) for a0,a1 in zip(pieces[::2],pieces[1::2])]
    pmf=pieces[0]/pieces[0].sum()
    assert len(pmf)==n+1
    mu=p.mean()
    sd=np.sqrt(np.mean(p*(1-p))/n)
    assert abs((pmf@np.arange(len(pmf)))/n-mu)<1e-10
    lo,hi=np.searchsorted(np.cumsum(pmf),[.025,.975])
    count=int(stat['error_n'])
    p2=min(1,2*min(pmf[:count+1].sum(),pmf[count:].sum()))
    r=count/n
    # Hoeffding 95% interval for the mean of independent, nonidentically distributed indicators.
    rad=np.sqrt(np.log(40)/(2*n))
    return dict(arm=stat['arm'],weights=stat['weights'],amp=stat['amp'],n=n,count=count,
        err_exact_if_hit=mu,mean_log10_miss_upper=logmiss,all_trials_log10_miss_upper=logmiss+np.log10(n),
        err_mc=r,err_mc_sd=sd,mc_count95_lo=lo,mc_count95_hi=hi,mc_fraction95_lo=lo/n,mc_fraction95_hi=hi/n,
        hoeffding_ci95_lo=max(0,r-rad),hoeffding_ci95_hi=min(1,r+rad),
        MC_z=(r-mu)/sd,MC_equal_tail_p=p2)
if __name__=='__main__':
    start=d.clock()
    rows=[replay(st) for st in csv.DictReader(open(OUT/'finite.csv'))]
    assert len(rows)==18
    outcsv('finite_risk',rows)
    for row in rows[-6:]:print(row['weights'],row['amp'],row['err_exact_if_hit'],row['err_mc'],row['MC_equal_tail_p'])
    write_cost(start,'risk')
