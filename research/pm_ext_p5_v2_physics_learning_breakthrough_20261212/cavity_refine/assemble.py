"""Read the post-bare design coupon only. No labels are needed."""
from common import *

def run():
    receipt=read_json(OUT/'bare.json')
    assert receipt['complete'] and len(receipt['rows'])==NPOINTS
    assert receipt['bare_at_epoch_s']>=receipt['at_epoch_s']
    if (OUT/'seal.json').exists():raise FileExistsError('Already sealed')
    begin,p=clock(),cpu()
    with np.load(OUT/'bare.npz',allow_pickle=False) as b:
        s1=b['s1'];s2=b['s2']
        z1=b['z_h1_empty'];z2=b['z_h2_empty']
    with np.load(OUT/'materials.npz',allow_pickle=False) as a:
        x=a['x'];u=a['u']
    t,c=clock(),cpu()
    coupon=OUT/'nominal.npz'
    with np.load(coupon if coupon.exists() else DATA/'sealed.npz',allow_pickle=False) as f:
        code=f['h2_code']
    assert code.shape==(8,8) and np.isin(code,[0,1,2]).all()
    gamma=loads(code,frequency=H2_FREQUENCY)
    design_s,design_cpu=clock()-t,cpu()-c
    h1=np.empty((6,NA,2,4),complex);h2=np.empty((6,NA,8,4,4),complex)
    for r in receipt['rows']:
        i,j=IDS.index(r['object_id']),ARMS.index(r['arm'])
        t,c=clock(),cpu()
        h1[i,j]=s1[i,j][np.ix_([12,13],ACTIVE[4])]
        h2[i,j]=load(s2[i,j],ACTIVE[4],gamma)[0]
        r.update(code_s=clock()-t,code_cpu=cpu()-c)
        r['readout_s']=r['bare_s']+r['code_s']+design_s+receipt['readout_setup_s']
        r['charged_s']=r['fit_s']+r['readout_s']
        r['charged_cpu']=r['fit_cpu']+receipt['readout_setup_cpu']+r['bare_cpu']+r['code_cpu']+design_cpu
        r['amortized_s']=r['fit_solver_s']+r['bare_s']+r['code_s']+(design_s+receipt['setup_s'])/NPOINTS
        r['overrun_s']=max(0.,r['charged_s']-BUDGET)
        r['eligible']=r['charged_s']<=BUDGET and r['accepted_at_s']<=BUDGET-30.
    assert np.isfinite(h1).all() and np.isfinite(h2).all()
    save_npz(OUT/'predictions.npz',dict(ids=IDS,arms=ARMS,x=x.reshape(6,NA,6,6,6),
              u=u.reshape(6,NA,12,12,12),h1=h1,h2=h2,h2_code=code,gamma=gamma,z_h1_empty=z1,z_h2_empty=z2))
    receipt.update(prediction_seal=True,forecast_at_epoch_s=epoch(),design_s=design_s,design_cpu=design_cpu,
                   assembly_s=clock()-begin,assembly_cpu=cpu()-p)
    write_json(OUT/'seal.json',receipt)
    print('ALL PREDICTIONS SEALED',sum(r['eligible'] for r in receipt['rows']),'within budget')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
