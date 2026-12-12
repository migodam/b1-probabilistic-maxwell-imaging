"""Offline arithmetic on training traces. No cohort or inference code is imported."""
from pathlib import Path
import json,csv,shutil
import numpy as np
D=Path(__file__).resolve().parent
E=D/'evidence'
root=D.parents[2]/'.artifacts'/D.parent.name/D.name/'learn'
def verify():
    with np.load(root/'checks.npz',allow_pickle=False) as f:
        a=f['values']
        assert a.shape==(200,5,272) and np.array_equal(f['index'],np.arange(200))
    assert a.dtype==np.float64 and np.isfinite(a).all()
    rows=list(csv.DictReader((root/'metric.csv').open()))
    assert [int(row['idx']) for row in rows]==list(range(200))
    def col(name):return np.array([float(r[name]) for r in rows])
    def norm(v):return np.sqrt(np.einsum('ij,ij->i',v,v))
    np.testing.assert_allclose(a[:,4],np.tile(np.sin(np.arange(272)*1.47+.237),(200,1)),atol=1e-13,rtol=0)
    action=norm(a[:,2]-a[:,3])/norm(a[:,3])
    np.testing.assert_allclose(action,col('action_error'),atol=1e-22)
    for j,k in enumerate(['transfer','direct']):
        np.testing.assert_allclose(norm(a[:,j])**2,col(k+'_energy'),atol=1e-17,rtol=5e-13)
    assert (col('after')<=col('before')*(1+1e-7)).all() and (col('before')>0).all()
    # Distance, scale and cosine of the two Jacobians evaluated independently.
    scale=col('Q_norm')/col('H_norm')
    np.testing.assert_allclose(col('removed')**2,1+scale**2-2*scale*col('alignment'),rtol=1e-12)
    meta=json.loads((root/'training.json').read_text())
    losses=list(csv.DictReader((root/'loss.csv').open()))
    for k in ['transfer','direct','image']:
        s=meta[k]
        assert s['attempts']-s['skips']==s['updates']==1200
        assert [int(r['step']) for r in losses if r['tag']==k]==list(range(100,1201,100))
    def summary(x):return dict(zip(['min','p25','median','p75','max'],np.percentile(x,[0,25,50,75,100]).tolist()))
    report={k:summary(col(k)) for k in rows[0] if k not in ('idx','cumulative_s')}
    report.update(after_ratio=summary(col('after')/col('before')),scale=summary(scale),
        wave_ratio=summary(norm(a[:,0])/norm(a[:,1])),larger=int((norm(a[:,0])>norm(a[:,1])).sum()),
        max_action=float(action.max()),rhs_total=int(col('rhs').sum()))
    for k in ['metric.csv','loss.csv','training.json']:shutil.copyfile(root/k,E/k)
    (E/'training_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for k in ['max_action','rhs_total','scale','after_ratio','wave_ratio','larger','alignment']:print(k,report[k])
    for k in ['pde','transpose_error','duality','direct_matvec','transfer_matvec','low_residual']:print(k,report[k]['max'])
if __name__=='__main__':verify()
