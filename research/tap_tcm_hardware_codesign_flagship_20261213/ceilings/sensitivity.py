"""Widen power gates by 1e-5 dB. Compute Gaussian localization bounds and overhead margins."""
from common import *
from scipy.special import logsumexp,log_ndtr
import csv
GATE=1e-5
WIDE=np.expm1(np.log(10)*GATE/10)
def grab(name):
    return json.loads((OUT/(name+'.json')).read_text())
def widen(dual):
    # |p_i/p_i* - 1| <= WIDE for the two averaged calibration powers.
    return dual[0]+WIDE*sum(abs(t) for t in dual[1:])
def old():
    tab=grab('old_S1_matched')
    ini=sum(np.asarray(f['upper']) for f in tab)
    tol=K*sum(np.array([widen(t['dual']) for t in f['solutions']]) for f in tab)
    info=[]
    for name in ['S1','S2','S3']:
        info.append(sum(np.array(f['plan']) for f in grab('old_'+name+'_matched')))
    outcsv('old_gate',[dict(ID=j+1,upper=ini[j],upper_wide=tol[j],widen_FI=tol[j]/ini[j]-1,
              S1_ceil_over_plan=np.sqrt(tol[j]/info[0][j]),S2_ratio_lower=np.sqrt(info[1][j]/tol[j]),
              S3_ratio_lower=np.sqrt(info[2][j]/tol[j])) for j in range(6)])
    assert all(sum(t>tol)==5 for t in info[1:])
def locate(name):
    # The estimator chooses the largest positive projection. Loss to all nonpositive scores is included.
    tab=grab('matched_'+name)
    raw=np.load(OUT/f'matched_probe_{name}.npz')
    Y=raw['Y']
    corr=Y/la.norm(Y,axis=1)[:,None]
    norm=la.norm(Y,axis=1)/SIG
    distance=la.norm(corr[:,None]-corr[None,:],axis=-1)
    same=np.eye(8,dtype=bool)
    mate=np.arange(8)^1
    if name=='S1':
        same[np.arange(8),mate]=True
    distance[same]=np.inf
    terms=np.column_stack((norm,distance*norm[:,None]/2))
    miss_log=logsumexp(log_ndtr(-terms),axis=1)
    miss=np.exp(miss_log)
    best=ndtr(la.norm(Y-Y[mate],axis=1)/(2*SIG)).mean() if name=='S1' else 1.
    correct_min=(1-best if name=='S1' else 1.)-miss.mean()
    pilot=raw['pilot']
    focus=np.where(same,raw['selected'],np.inf).min(1)
    lo=K*sum(e0['static']['upper'] for e0 in tab)
    den=K*sum(widen(e0['static']['dual']) for e0 in tab)
    oracle=sum(K*np.mean([widen(t['dual']) for t in e0['solutions'][-8:]]) for e0 in tab)
    static_lb=K*sum(e0['static']['lower'] for e0 in tab)
    avg=np.mean(pilot+(1-miss)*focus)
    return dict(name=name,hit_lo=np.nextafter(correct_min,0.),hit_hi=min(1.,np.nextafter(best,1.5)),
        log10_wrong_group_bound=(logsumexp(miss_log)-np.log(8))/np.log(10),
        actual_info_lo=avg,G_nominal_lo=avg/lo,G_wide_lo=avg/den,G_oracle_wide_hi=oracle/static_lb,
        same_static_upper_wide=den)
def modes(name):
    tables=grab('matched_modes_'+name)
    S2=grab('matched_modes_S2')
    rows=[]
    for key,v in tables.items():
        base=K*v['static']['upper']
        den=K*widen(v['static']['dual'])
        central=K*widen(S2[key]['static']['dual'])
        H=np.mean(v['head'])
        T=np.mean(np.diag(v['tail'])*(1-np.array(v['misclassification'])))
        rows.append(dict(name=name,direction=key,FI_head=H,FI_tail_lo=T,
          G_head=H/base,G_tail=T/base,G_lo=(H+T)/base,G_wide_lo=(H+T)/den,
          over_S2_wide_lo=(H+T)/central,
          max_tail_loss_fraction=1-(4*base-H)/T,max_tail_loss_wide=1-(4*den-H)/T))
    return rows
def secants():
    rows=[]
    with (OUT/'secants_check.csv').open() as stream:
        for rec in csv.DictReader(stream):
            name=rec['name']
            num=rec['amp']
            typ=rec['weights']
            f=np.load(OUT/f"finite_{name}_{typ}_{float(num):g}.npz")
            # Allow for the cross-implementation full-state scan as well as pump-power tolerance.
            bound=widen(f['dual'])+2e-10*f['dual'][0]
            assert float(rec['dual_violation'])<1e-10
            miss=np.minimum(1,np.sum(ndtr(-f['margin']),axis=2))
            avg=(f['pilot']+(1-miss)*np.diag(f['tail'])).mean(axis=1).min()
            rows.append(dict(name=name,weights=typ,amp=num,static_error_wide_lb=ndtr(-.5*np.sqrt(K*bound)),
              KLratio_wide_lb=avg/(K*bound)))
    outcsv('finite_gate',rows)
if __name__=='__main__':
    start=d.clock()
    names=['S1','S2','S3']
    old()
    outcsv('probe_gate',[locate(n) for n in names])
    outcsv('mode_gate',sum((modes(n) for n in names),[]))
    secants()
    write_cost(start,'gate')

