"""The predictor and this seal use no material labels or measured holdout data."""
from common import *
from mechanism import ALL
from datetime import datetime,timezone
from numpy.linalg import norm
def path(a,t,k):
    if a=='cayley':return oldpath(t,k,V)
    if a=='pm':return oldpath(t,k,P)
    return O/a/'predictions'/f'{t}_{k}_{V}.npz'
def methods(t,k):
    arms=['cayley','siegel_cross','pm']
    if k==80:
        arms.append('cayley_cross')
        rec=load(O/'choice'/f'siegel_{t}_{k}.npz')
        if any(np.any(rec[f'change_{i}']<0) for i in (2,3)):arms.append('siegel_blank')
    return arms
def stage(a,t,k):
    if a=='cayley':return original(t,k)
    if a=='siegel_blank':return load(O/'network'/f'{t}_{k}.npz')
    return load(O/a/'stage1'/f'{t}_{k}_passive.npz')
def records():
    return [(t,k,a) for t,k in CASES for a in methods(t,k)]
def main():
    cfg=json.loads((O/'controls'/'complete.json').read_text())
    assert cfg['choices']==72
    check_shapes={'x':(2,12,12,12),'s_fit':(2,4,16,16),
        'h1':(2,4,24,2,4),'h2':(2,24,4,4),'prediction_state_residual':(2,)}
    old=json.loads((H/'sealed_predictions.json').read_text())
    assert old['complete']
    files=[];max_state=0.
    for t,k,a in records():
        fp=path(a,t,k)
        if a in ('cayley','pm'):assert str(fp.relative_to(H)) in old['files']
        else:
            receipt=O/a/'extension_round2'/fp.with_suffix('.json').name
            assert receipt.is_file(),str(receipt)
        z=load(fp)
        assert z['snr']==k and z['target']==t and tuple(z['budget'])==c.BUDGETS
        assert z['method']==(P if a=='pm' else V)
        for name,sh in check_shapes.items():
            assert z[name].shape==sh and np.isfinite(z[name]).all(),(fp,name)
        assert np.min(z['x'])>=0 and np.max(z['x'])<=5.5 and z['final_eval'][0]<=40
        max_state=max(max_state,float(z['solve_state_residual_max']),float(max(z['prediction_state_residual'])))
        assert max_state<1.e-5
        _,g,w,sigma=inputs(t,k)
        for j in range(2):
            p=np.array([c.coded(s,g[i]) for i,s in enumerate(z['s_fit'][j])])
            rms=norm(c.take_upper(p-w))/(sigma*np.sqrt(c.NC))
            assert abs(rms-z['train_coded_wave_sigma'][j])<1e-7
        if a!='pm':
            st=stage(a,t,k)
            for i,s in enumerate(st['scattering']):
                assert np.allclose(c.packed(s),st['target'][i]) and norm(s,2)<1
                _,jac=c.coded(s,g[i],derivative=True)
                J=c.corresponding_real_jac(jac)/sigma
                W=st['whiten'][i]
                assert norm(W.T@W-J.T@J)/norm(J.T@J)<1.e-10
        files.append([t,k,a])
    for t,k in ALL:
        assert (O/'controls'/f'{t}_{k}.npz').is_file()
        for m in ['cayley','siegel']:
            assert (O/'certificates'/f'{m}_{t}_{k}.npz').is_file()
    receipt=dict(time=datetime.now(timezone.utc).isoformat(),files=files,material_and_holdout_pairs=2*len(files),
                 network_cases=ALL,physical_residual_max=max_state)
    c.write_json(O/'imaging_seal.json',receipt)
    print(receipt)
if __name__=='__main__':main()
