"""Fixed-path truth-information, time derivatives, cross-material transfer, and coverage."""
from study import *
from assess import verify_all
from ledger import entries,oid
from oed import tangent,partials,ld,prior,nominal
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from io_utils import save
from time import perf_counter

def loads(codes,tol=None):
    return np.stack([load_states(codes,f,tol) for f in FIT_FREQS])
def grams(state,gamma):
    j=partials(state,gamma)
    return j.transpose(0,2,1)@j
def score(info):
    return float(ld(prior()+info)-ld(prior()))
def margin(p,g,t,ref):
    # Beyond the first batch, a common duration t seconds can be lost from each
    # subsequent batch. The eigenvalues here are fractions of total precision.
    ev=eigvalsh(g,p)
    ev=np.clip(ev,0,1-1.e-13)
    val=float(ld(p)-ld(prior()))
    def delta(ms):
        return val-ref+np.log1p(-ev*ms/(1000*t)).sum()
    if val<=ref+1.e-10:threshold=0.
    elif delta(1.e3*t)>=0:threshold=1000*t
    else:threshold=brentq(delta,0.,1.e3*t)
    return dict(zero_delta=val-ref,feasible=val>ref+1.e-10,
                threshold_ms=threshold,at15_delta=delta(15),at27_7_delta=delta(27.7),
                at492_delta=delta(492),slope_per_ms=-ev.sum()/(1000*t)),ev
def run():
    verify_all()
    book={a:load(f) for a,f in entries() if a[-1]!='wire'}
    out=[];cost=[];cross=[];data={};curves=[];durations=[]
    for n in OBJECTS:
        t0=perf_counter()
        with np.load(source(n)/'vault'/(n+'.npz')) as v:
            state,mvp=tangent(v['x_projected'].ravel())
            tol=v['tolerance']
        dims=[('nominal',None),('as_built',tol)]
        for tag,dev in dims:
            g=grams(state,loads(POOL,dev))
            for s in SNRS:
                for k in KS:
                    d0,sg=base(s,k)
                    q0=book[n,s,k,'empty'];ref0=g[q0['pool_id']].sum(0)/sg**2
                    ref=score(ref0)
                    baseline_set=set(q0['pool_id'])
                    for b in arms(k)+('serial_native','pipe_native')+(('uniform',) if k==24 else ()):
                        a=n,s,k,b
                        z=book[a]
                        gi=g[z['pool_id']] if b!='archive' else grams(state,loads(z['codes'],dev))
                        current=(gi/z['sigma'][:,None,None]**2).sum(0)
                        same=gi.sum(0)/sg**2
                        actual=score(current)
                        full=score(same)
                        stem=oid(*a)
                        common=dict(observation_id=stem,hardware=tag,panel=panel(n),target=n,snr=s,k=k,arm=b)
                        count=sum(int(i in baseline_set) for i in z['pool_id'])
                        overlap=set(z['pool_id'])&baseline_set
                        p0=prior()+ref0;p=prior()+current
                        ordered=int(np.argmax(~np.isin(q0['pool_id'],list(overlap)))) if count<k else k
                        pre=0.
                        if ordered:
                            subset=np.isin(z['pool_id'],q0['pool_id'][:ordered])
                            pre=eigvalsh(prior()+(gi[subset]/z['sigma'][subset,None,None]**2).sum(0),p0)[0]
                            assert pre<=eigvalsh(p,p0)[0]+1.e-8
                        row=dict(**common,phi=actual,phi_zero=full,phi_static=ref,net_delta=actual-ref,
                            path_delta=full-ref,time_loss=full-actual,common_codes=count,
                            common_prefix_included=ordered,coverage_full=eigvalsh(p,p0)[0],coverage_prefix=pre)
                        assert row['time_loss']>=-1.e-8
                        out.append(row)
                        if b not in ACTIVE+('serial_native','pipe_native'):continue
                        lag=4 if b.startswith('pipe') else 0
                        if k==4+lag:continue
                        # The preceding loss shortens the next in-flight window. For a
                        # constant lagged call above budget, excess r is r*(w-window).
                        future=gi[4+lag:]
                        m=len(future)//4 if lag else 1
                        w=np.repeat(np.arange(1,m+1)/m,4) if lag else np.ones(len(future))
                        tail=(future*w[:,None,None]).sum(0)/sg**2
                        audit,ev=margin(prior()+same,tail,64*d0/m,ref)
                        hidden=lag*(.048+16*d0)
                        fixed=full+np.log1p(-ev*min(1.,max(0.,.492-hidden)/(64*d0/m))).sum()
                        assert abs(full-ref-audit['zero_delta'])<1e-8
                        cost.append(dict(**common,**audit,window_ms=hidden*1e3,net_delta=actual-ref,
                           max_decision_ms=float(z['round_s'].max()*1e3),
                           end_to_end_threshold_ms=audit['threshold_ms']+hidden*1000 if audit['feasible'] else 0.,
                           hidden_492_delta=fixed-ref,hidden_15_delta=(full-ref if hidden else audit['at15_delta']),
                           hidden_27_7_delta=(full-ref if hidden else audit['at27_7_delta'])))
                        if b in ('serial','pipe','serial_native'):
                            curves.append(dict(**common,hidden_ms=1.e3*hidden,total=batch_length(k,d0)/m,
                                phi=actual,static=ref,zero=full,n_calls=len(z['round_s']),
                                threshold_ms=audit['threshold_ms']+hidden*1000 if audit['feasible'] else 0.,
                                mean_ms=np.mean(z['round_s'])*1000,max_ms=max(z['round_s'])*1000))
                            durations.append(ev)
                        if k==24 and b in ('serial','pipe'):
                            # Hold timing fixed to zero to isolate the informative part of selection.
                            own=set(map(int,z['pool_id'][4+lag:]))
                            for peer in (TARGETS if n in TARGETS else SPARSE):
                                q=book[peer,s,k,b]
                                assert np.array_equal(q['pool_id'][:4+lag],z['pool_id'][:4+lag])
                                alt=score(g[q['pool_id']].sum(0)/sg**2)
                                overlap=len(set(q['pool_id'][4+lag:])&own)
                                cross.append(dict(**common,policy_from=peer,overlap=overlap,phi=alt,own_minus_peer=full-alt))
        data[n]=dict(mvp=int(mvp),wall_s=perf_counter()-t0,residual=float(max(t[-1] for t in state)))
        print(n,data[n],flush=True)
    save(EV/'truth_information.csv',out)
    save(EV/'latency_margins.csv',cost)
    save(EV/'transferred_codes.csv',cross)
    save(EV/'phase_cases.csv',curves)
    write_npz(EV/'phase_eigenvalues.npz',weights=durations)
    write_json(EV/'information_cost.json',data)
def batch_length(k,d):
    return 64*d*1000
if __name__=='__main__':run()
