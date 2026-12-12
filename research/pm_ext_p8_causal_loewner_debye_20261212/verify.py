"""Check published metrics from NPZ and replay switched predictions with a full 16-port solve."""
import argparse,csv,json
from time import perf_counter,process_time
import numpy as np
from b_model import Fixture, FREQ, CASES, RUN, HERE, BASE, contract
from a_vf import audit

def rows(name):
    with (HERE/'evidence'/name).open() as handle:return list(csv.DictReader(handle))

def cal():
    a=RUN.parent/'a'
    old=RUN.parents[1]/'port_maxwell_full_audit_remediation_20261211'/'b_regime3'/'cases'
    err=[]
    def norms(x):return np.sqrt(np.sum(x.real*x.real+x.imag*x.imag,axis=(-1,-2)))
    source=rows('a_objects.csv')
    assert len(source)==72
    for r in source:
        key,m=r['obs'],r['method_id']
        tag='third_arm_'+m
        with np.load(a/'scores'/(key+'.npz')) as s,np.load(old/key/'raw.npz') as z:
            y=z['offline_target_q']
            x=z['offline_x_holdout']
            q=100*norms(s[tag+'_q']-y)/norms(y-z['offline_background_q'])
            h=100*norms(s[tag+'_heldout_x_prediction']-x)/norms(x)
            err.extend([abs(q.max()-float(r['q_delta_worst_pct'])),abs(h.max()-float(r['x_held_worst_pct']))])
            assert (q.max()<=5)==bool(int(r['pass_5pct']))
            if m in ('adaptive_pr','vf_pr'):
                with np.load(a/('seal' if m=='vf_pr' else 'extended')/(key+'.npz')) as f:
                    k=int(f['selected'])
                    assert audit(f[f'poles_{k}'],f[f'coeff_{k}'],int(f['n']))[0]['certified']
                    np.testing.assert_allclose(f['third_arm_vf_pr'],s[tag+'_q'],atol=1e-10)
    assert max(err)<1e-9
    return dict(scores=len(err),max_abs_pct=max(err))

def direct(s,gamma):
    act=np.array([0,4,8,12])
    blocked=np.setdiff1d(np.arange(16),act)
    replies=[]
    for g in gamma:
        full=np.zeros(16,complex)
        full[blocked]=g
        t=np.linalg.solve(np.eye(16)-full[:,None]*s[:16,:16],np.eye(16)[:,act])
        replies.append(s[:,:16]@t)
    w=np.asarray(replies)
    return w[:,act,:],w[:,16:,:]

def check(deep):
    with np.load(RUN/'legal/design.npz') as z:gamma=z['gamma']
    checks=[]
    sq=np.triu_indices(4)
    fixtures=[Fixture(12,f,held=True) for f in FREQ] if deep else []
    for label,base in [('b',RUN),('b_extra',RUN/'extra')]:
        assert json.loads((base/'sealed.json').read_text())['complete']
        scores=rows(label+'_scores.csv')
        assert len(scores)==12
        for row in scores:
            case,m=row['case'],row['method']
            path=base/'predictions'/f'{case}_{m}.npz'
            with np.load(path) as z,np.load(RUN/'vault'/f'{case}.npz') as v:
                delta=[]
                for k in ('h1','h2'):
                    diff=z[k]-v[k+'_70']
                    if k=='h2':diff=diff[:,sq[0],sq[1]]
                    sigma=float(v[k+'_sigma_70'])
                    val=np.sqrt(np.mean(diff.real**2+diff.imag**2)/2)/sigma
                    delta.append(abs(val-float(row[k+'_sigma'])))
                if deep:
                    for i,op in enumerate(fixtures):
                        s,_,_,res=op.evaluate(z['eps'][i]/BASE-1)
                        w,h=direct(s,gamma[i])
                        relative=lambda x,y:float(np.linalg.norm(x-y)/np.linalg.norm(y))
                        a,b=(z['coded'][i],z['h1'][i]) if i<4 else (z['h2'],z['h12'])
                        checks.append(dict(panel=label,case=case,method=m,f=FREQ[i],wave=relative(w,a),
                                           probe=relative(h,b),vie=res,score=max(delta)))
                assert max(delta)<1e-10
    if deep:
        assert len(checks)==120 and max(max(c['wave'],c['probe']) for c in checks)<1e-5
    return checks

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    deep=p.parse_args().full
    wall,cpu=perf_counter(),process_time()
    a=cal(); b=check(deep)
    report=dict(A=a,B_rows=24,B_rebuilds=len(b),seconds=perf_counter()-wall,cpu_s=process_time()-cpu)
    if b:
        report.update(max_relative_wave=max(r['wave'] for r in b),max_relative_probe=max(r['probe'] for r in b),
                      max_abs_score=max(r['score'] for r in b),max_vie=max(r['vie'] for r in b))
        contract.write_json(HERE/'evidence/replay.json',dict(summary=report,checks=b))
    print(report)

