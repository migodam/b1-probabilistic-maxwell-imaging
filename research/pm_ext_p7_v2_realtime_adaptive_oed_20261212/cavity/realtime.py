"""Independent paired timing replay: rank-80 Woodbury and a rigorous concavity upper bound."""
from common import *
from control import decide
from collections import Counter
import gc
def observe(C,A):
    D=C@A.T
    B=cho_factor(np.eye(len(A))+A@D,lower=True,check_finite=False)
    gain=cho_solve(B,D.T,check_finite=False).T
    posterior=C-gain@D.T
    return .5*(posterior+posterior.T),gain
def offline(pub,budgets=KS):
    start=perf_counter();cpu=process_time()
    C0=cho_solve(cho_factor(pub['prior'],lower=True,check_finite=False),np.eye(216),check_finite=False)
    cache=dict(first={},fd=pub['FI'].mean(0))
    for k in budgets:
        for snr in SNRS:
            sigma=predict_sigma(snr,t0(k))
            ids=pub[f'empty_{snr}_{k}']
            A=pub['J'][ids[:8]].reshape(160,216)/sigma
            C,K=observe(C0,A[:80])
            C2,K2=observe(C,A[80:])
            cache['first'][k,snr]=(C,K,C2,K2,A[80:],sigma)
    cache.update(wall_s=perf_counter()-start,cpu_s=process_time()-cpu)
    return cache

def exact_pick(F,w,a,fd,mask,bounds,first=-1):
    # For log(1+f*d), its tangent at f=fd upper bounds the entire column for d>=0.
    if first>=0:
        return first,float(np.log1p(F[first]*a)@w),1
    t=w*a/(1+a*fd)
    hi=F@t+float(w@np.log1p(a*fd)-fd@t)
    np.minimum(bounds,hi,out=bounds)
    bounds[~mask]=-np.inf
    available=np.flatnonzero(mask)
    order=available[np.argsort(-bounds[available],kind='stable')]
    best=-np.inf
    used=0;batch=16;arg=-1
    while used<len(order):
        end=min(len(order),used+batch)
        ids=order[used:end]
        val=np.log1p(F[ids]*a)@w
        bounds[ids]=val
        m=int(np.argmax(val))
        if val[m]>best or (val[m]==best and ids[m]<arg):
            best=float(val[m]);arg=int(ids[m])
        used=end
        if end==len(order) or best>bounds[order[end]]+1.e-11:break
        batch*=2
    return arg,best,used

class Incremental:
    def __init__(self,pub,cache,k,snr,arm):
        self.p=pub;self.cache=cache
        self.k=k;self.snr=snr;self.arm=arm
        self.obs=0
    def push(self,order,raw,dwell):
        # Only the most recently completed four measured codes are passed.
        t=perf_counter();pub=self.p
        async_mode=self.arm=='async'
        n=self.obs+4
        assert len(raw)==4 and len(order)==len(dwell)==n+4*int(async_mode)
        recent=order[n-4:n]
        sg=predict_sigma(self.snr,dwell)
        Y=((realwave(raw)-pub['wave0'][recent])/sg[n-4:n,None]).ravel()
        if self.obs==0:
            C,K,C2,K2,A2,sigma=self.cache['first'][self.k,self.snr]
            assert np.array_equal(order,pub[f'empty_{self.snr}_{self.k}'][:len(order)])
            assert np.max(abs(sg-sigma))<1e-13
            self.C=C2 if async_mode else C
            self.mean=K@Y
            self.base=sigma
            if async_mode:self.pending=(A2,K2)
        else:
            if async_mode:
                A,K=self.pending
            else:
                A=(pub['J'][recent]/sg[n-4:n,None,None]).reshape(80,216)
                self.C,K=observe(self.C,A)
            self.mean=self.mean+K@(Y-A@self.mean)
            if async_mode:
                A=(pub['J'][order[n:]]/sg[n:,None,None]).reshape(80,216)
                self.C,K=observe(self.C,A)
                self.pending=(A,K)
        self.obs=n
        var=self.C.diagonal().copy()
        robust=not self.arm.startswith('exploit')
        r=np.maximum(self.mean,0)**2
        if self.arm.endswith('_bias'):r=r.reshape(6,6,6)[::-1].ravel()
        w=r/r.sum() if r.sum()>0 else np.full(216,1/216)
        if robust:w=.75*w+.25/216
        tb=perf_counter()
        mask=np.ones(len(pub["codes"]),dtype=bool);mask[order]=False
        locked=next(int(i) for i in pub[f'empty_{self.snr}_{self.k}'] if mask[i]) if robust else -1
        bounds=np.full(len(mask),np.inf)
        ids=[];counts=[];gains=[]
        scaled=self.base**2/var
        for j in range(4):
            i,b,u=exact_pick(pub['FI'],w,1/scaled,self.cache['fd'],mask,bounds,locked if j==0 else -1)
            ids.append(i);counts.append(u);gains.append(b)
            mask[i]=False;scaled+=pub['FI'][i]
        ids=np.array(ids,dtype=int)
        packet=pub['codes'][ids].astype(np.uint8,order='C').tobytes()
        log=dict(gain=sum(gains),posterior_s=tb-t,rank_s=perf_counter()-tb,n_exact=sum(counts))
        return ids,packet,self.mean,var,w,log

def replay(work,out,repeats=3):
    assert (work/'scan.json').is_file()
    start=perf_counter()
    pub=read(work/'public.npz')
    cache=offline(pub)
    rng=np.random.default_rng(2720901)
    rows=[]
    trials=[s for s in jobs() if s[-1] not in ('empty','random','fi') and (s[-1]!='async' or s[2]>8)]
    cases={s:read(work/'scans'/(key(*s)+'.npz')) for s in trials}
    stats=dict(offline_s=cache['wall_s'],offline_cpu_s=cache['cpu_s'],repeats=repeats,
               rng_seed=2720901,utc=now(),pub_hash=hashfile(work/'public.npz'))
    for rep in range(repeats):
        rng.shuffle(trials)
        for spec in trials:
            name,snr,k,arm=spec
            case=cases[spec]
            runner=Incremental(pub,cache,k,snr,arm)
            for j,meta in enumerate(json.loads(str(case['decisions']))):
                n=meta['observed'];s=meta['scheduled']
                order=case['code_ids']
                for mode in (('fast','original') if rng.integers(2) else ('original','fast')):
                    t=perf_counter();cpu=process_time()
                    if mode=='fast':
                        a=runner.push(order[:s].copy(),case['train'][n-4:n].copy(),case['dwell'][:s].copy())
                    else:
                        a=decide(pub,order[:n].copy(),order[n:s].copy(),case['train'][:n].copy(),
                                 case['dwell'][:s].copy(),snr,k,arm)
                    selected,packet,mean,var,weight,log=a
                    result=selected.copy()
                    assert len(packet)==32
                    ctime=process_time()-cpu;wall=perf_counter()-t
                    # The stored choice, gain and posterior become visible only after timing.
                    match=bool(np.array_equal(result,order[s:s+4]) and packet.hex()==meta['packet_hex'])
                    row=dict(rep=rep,mode=mode,arm=arm,k=k,snr=snr,target=name,step=j+1,
                             observed=n,scheduled=s,match=match,cpu_s=ctime,wall_s=wall,under15ms=wall<.015,
                             posterior_s=log['posterior_s'],rank_s=log['rank_s'],n_exact=log.get('n_exact',4*N),
                             mean_error=np.max(np.abs(mean-case['means'][j])),
                             variance_error=np.max(np.abs(var-case['variance'][j])),
                             weight_error=np.max(np.abs(weight-case['weight'][j])),
                             gain_error=abs(log['gain']-meta['gain']))
                    rows.append(row)
        progress(f'timing replay {rep+1}')
    save_csv(out/'timing_replay.csv',rows)
    summary=[]
    for mode in ('original','fast'):
        for arm in ('all','serial','async'):
            group=[r for r in rows if r['mode']==mode and (arm=='all' or r['arm']==arm)]
            detail=dict(mode=mode,arm=arm,n=len(group),match=sum(r['match'] for r in group),
                        over15ms=sum(not r['under15ms'] for r in group),
                        over10ms_rank=sum(r['rank_s']>=.01 for r in group),
                        exact_mean=np.mean([r['n_exact'] for r in group]))
            for metric in ('wall_s','cpu_s','rank_s','posterior_s'):
                moments=np.percentile([r[metric] for r in group],[50,95,99,100])
                detail.update({f'{metric}_{tag}':v for tag,v in zip(('median','p95','p99','max'),moments)})
            for metric in ('mean_error','variance_error','weight_error','gain_error'):
                detail[metric]=max(r[metric] for r in group)
            summary.append(detail)
    save_csv(out/'timing_replay_summary.csv',summary)
    stats.update(elapsed_s=perf_counter()-start,complete=now(),n=len(rows),n_match=sum(r['match'] for r in rows))
    write_json(out/'replay_check.json',stats)
    progress(stats)
if __name__=='__main__':replay(WORK if len(sys.argv)==1 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
