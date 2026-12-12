"""Derivative and exact re-evaluation checks on *training* waves. No score access."""
from freq_paths import OUT
from inverse import Fit, loss, np, I
from branch_model import Local
from calibration import Chart
import json

def check(i):
    raw = np.load(OUT/'in'/f'{i}.npz',allow_pickle=False)['waves'][0]
    with np.load(OUT/'front'/f'{i}_0.npz',allow_pickle=False) as z:
        f = dict(z)
    rng = np.random.default_rng(121205)
    residual_gap, jac_gap, diff_gap = [],[],[]
    select = np.array([0,19,70,137,140])
    for method in ['GLS', 'Phase']:
        fit = Fit(f,raw,method)
        assert np.array_equal(fit.pick,f['ref_pick'])
        x = fit.x0.copy()
        x += rng.normal(size=x.shape)*.0004
        obj,r,J,w = fit.forward(x)
        dr = rng.normal(size=x.shape)*.5
        eps = 1.e-6
        fwd = fit.forward(x+eps*dr)[1]
        back = fit.forward(x-eps*dr)[1]
        ref = (J@dr[...,None])[...,0]
        diff_gap.append(float(np.linalg.norm((fwd-back)/(2*eps)-ref)/np.linalg.norm(ref)))
        if method == 'GLS':
            for k in select:
                chart = Chart(f['a'][k],f['k'][k],f['q'][k])
                loc = Local(chart,f['board'][k],raw[-2:,k])
                res,jac = loc.rj(loc.unpack(x[k]))
                residual_gap.append(float(np.linalg.norm(fit.W[k]@res-r[k])))
                jac_gap.append(float(np.linalg.norm(fit.W[k]@jac-J[k])/np.linalg.norm(J[k])))
    checks = dict(index=i, residual_abs=max(residual_gap), jac_relative=max(jac_gap), fd_relative=max(diff_gap))
    assert max(checks['residual_abs'],checks['jac_relative']) < 1.e-8, checks
    assert checks['fd_relative'] < 1.e-5, checks
    return checks

if __name__=='__main__':
    errors = [check(i) for i in [0,3]]
    s = np.array([.1,1.2,4,25,100,400])
    for m in ['p1','p1.25','p1.5','Student','Huber','GLS']:
        eps = .0001
        df = (loss(s+eps,6,m)[0]-loss(s-eps,6,m)[0])/(2*eps)
        assert np.allclose(df,loss(s,6,m)[1],atol=1.e-8)
    (OUT/'model_check.json').write_text(json.dumps(errors,indent=2)+'\n')
    print(errors)
