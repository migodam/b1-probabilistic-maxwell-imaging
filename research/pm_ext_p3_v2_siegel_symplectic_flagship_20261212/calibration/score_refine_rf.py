"""Independent offline score of the predeclared extension and primal SDP witnesses."""
from common_rf import *
from bm import F,F2,verify_upper,verify_grounded
from score_rf import exact_scores,rel
from collections import defaultdict


def primal_gap(C,V,s):
    """Return exact signed numerator and denominator of a primal-minus-discrete gap.

    For Q = trunc((F-1)*V), X=Q Q^T/F² + diag(1-||Q_i||²/F²) is feasible.
    Each C_ij is an exact binary rational. The diagonal cancels.
    """
    assert np.max(abs(V))<=1.+1.e-12 and V.shape[1]<=4
    Q=np.trunc((F-1)*V).astype(np.int64)
    G=Q@Q.T
    assert np.max(np.diag(G))<=F2
    i,j=np.nonzero(np.triu(C,1))
    terms=[float(x).as_integer_ratio() for x in C[i,j]]
    D=max(d for _,d in terms)
    diff=G[i,j]-F2*(s[i]*s[j]).astype(np.int64)
    ans=2*sum(int(a)*z*(D//d) for a,(z,d) in zip(diff,terms))
    return ans,D*F2


def run():
    out=RUN/'refined'
    assert all((out/(obs+'.csv')).exists() for obs,_,_ in records())
    base={r['observation_id']:r for r in csv.DictReader((HERE/'results.csv').open())}
    rows=[];witness=[]
    for obs,dut,f in records():
        with np.load(out/(obs+'.npz')) as z:now=dict(z)
        with np.load(PRED/(obs+'.npz')) as z:old=dict(z)
        with np.load(RUN/'truth'/(obs+'.npz')) as z:gt=dict(z)
        with (out/(obs+'.csv')).open() as fp:meta=list(csv.DictReader(fp))
        for idx,r in enumerate(meta):
            ob=r['observation_id'];p=base[ob]
            prefix=str(idx)+'_'
            C=old[prefix+'C']
            dps=old[prefix+'s_dp']; weight=float(p['weight'])
            candidates={'dp':dps}
            record=dict(observation_id=ob,dut=dut,frequency_ghz=f,graph=r['graph'],mult=r['mult'],
                        elapsed_s=r['elapsed_s'],process_s=r['process_s'])
            for m in ('bm','r2','old'):
                candidates[m+'_int']=now[prefix+m+'_alt']
                trace=now[prefix+m+'_cost']
                assert np.all(np.diff(trace)>0)
                record[m+'_flips']=r[m+'_flips']
                record[m+'_interval_s']=r[m+'_interval_s']
            certs=[]
            for m in ('r2','r4'):
                rerun=int(r[m+'_rerun'])
                z=now if rerun else old;diag=r if rerun else p
                record[m+'_rerun']=rerun
                record[m+'_stop']=diag[m+'_stop']
                record[m+'_steps']=diag[m+'_steps']
                record[m+'_normalized_grad']=diag[m+'_normalized_grad']
                key=prefix+m+'_'
                ub=verify_upper(C,z[key+'dual_factor'],z[key+'dual_int'],float(diag[m+'_scale']))
                assert ub==float(diag[m+'_upper'])
                certs.append(ub)
                candidates[m+'_long']=z[key+'s']
                for label,v in [('short',old[key+'V']),('long',z[key+'V'])]:
                    a,b=primal_gap(C,v,dps)
                    record[m+'_'+label+'_lb']=a/b/weight
                    witness.append(dict(observation_id=ob,rank=m,budget=label,rerun=rerun if label=='long' else 0,
                              numerator=a,denominator=b,strict_gap=int(a>0),gap=a/b))
            obj=lambda s:s@(C@s)
            candidates['long']=(candidates['r2_long'] if obj(candidates['r2_long'])>
                    obj(candidates['r4_long'])+1.e-12*weight else candidates['r4_long'])
            verified,best=exact_scores(C,candidates)
            assert verified['dp']
            for key,s in candidates.items():
                record[key+'_opt']=verified[key]
                record[key+'_regret']=max(0.,(best-obj(s))/weight)
            lower0=max(0.,record['r2_short_lb'],record['r4_short_lb'])
            lower=max(lower0,record['r2_long_lb'],record['r4_long_lb'])
            upper=(min(float(p['bm_upper']),float(p['exact_upper']),*certs)-best)/weight
            assert lower<=upper+1.e-12
            record.update(primary_lower=lower0,refined_lower=lower,refined_upper=upper,
                          certified_nontight=int(lower>0),width=upper-lower)
            if int(r['bm_flips'])>0:
                u=now[prefix+'alt_u'];h=now[prefix+'alt_h']
                record.update(alt_u_pct=rel(u,gt['u']),alt_held_pct=rel(h[0],gt['held'][0]),
                              alt_cross_pct=rel(h[1],gt['held'][1]),alt_s=r['alt_solve_s'])
                assert int(verify_grounded(C,candidates['bm_int'],now[prefix+'alt_ground_factor'])>0)==int(r['alt_strict'])
            else:
                record.update(alt_u_pct=p['bm_u_pct'],alt_held_pct=p['bm_held_pct'],
                              alt_cross_pct=p['bm_cross_pct'],alt_s=0)
            record.update(bm_u_pct=p['bm_u_pct'],bm_held_pct=p['bm_held_pct'],bm_cross_pct=p['bm_cross_pct'])
            rows.append(record)
    assert len(rows)==600
    write(HERE/'diagnostics.csv',rows)
    write(HERE/'rational_primal.csv',witness)
    print(len(rows),'conditions and',len(witness),'exact primal witnesses')


if __name__=='__main__':run()
