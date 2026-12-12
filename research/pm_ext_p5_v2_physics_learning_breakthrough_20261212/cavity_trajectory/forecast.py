"""Assemble forecasts from the post-bare nominal code coupon. No protected measurement or truth keys."""
from runtime import *
def run():
    receipt=read_json(OUTPUT/'bare.json')
    policy=spec()
    arms=policy['arms'];n=len(arms)
    assert receipt['complete'] and len(receipt['rows'])==ND*n and receipt['lock']==policy
    assert receipt['at_epoch_s']<=receipt['bare_at_epoch_s']
    if (OUTPUT/'seal.json').exists():raise FileExistsError('Already sealed')
    start,p=clock(),cpu()
    b=read_npz(OUTPUT/'bare.npz')
    a=read_npz(OUTPUT/'materials.npz')
    t,c=clock(),cpu()
    code=read_npz(OUTPUT/'nominal.npz')['h2_code']
    assert code.shape==(ND,8,8)
    gamma=np.empty_like(code,dtype=complex)
    design_s,design_cpu=clock()-t,cpu()-c
    h1=np.empty((ND,n,2,4),complex);h2=np.empty((ND,n,8,4,4),complex)
    for r in receipt['rows']:
        i,j=OBJECTS.index(r['object_id']),arms.index(r['arm'])
        t,c=clock(),cpu()
        gamma[i]=loads(code[i],frequency=H2_FREQUENCY)
        h1[i,j]=b['s1'][i,j][np.ix_([12,13],ACTIVE[4])]
        h2[i,j]=load(b['s2'][i,j],ACTIVE[4],gamma[i])[0]
        r.update(code_s=clock()-t,code_cpu=cpu()-c)
        variable=r['fit_solver_s']+r['bare_s']+r['code_s']
        r['readout_s']=r['bare_s']+r['code_s']+design_s+receipt['readout_setup_s']
        r['charged_s']=variable+receipt['setup_s']+design_s
        r['charged_cpu']=r['fit_solver_cpu']+receipt['setup_cpu']+r['bare_cpu']+r['code_cpu']+design_cpu
        r['amortized_s']=variable+(design_s+receipt['setup_s'])/(ND*n)
        r['overrun_s']=max(0.,r['charged_s']-BUDGET)
        r['eligible']=r['charged_s']<=BUDGET and r['selected_s']<=BUDGET-policy['reserve'] and r['kkt_detail']<=1.e-5 and r['mean_error']<1.e-9
    assert np.isfinite(h1).all() and np.isfinite(h2).all()
    save_npz(OUTPUT/'predictions.npz',dict(ids=OBJECTS,arms=arms,x=a['x'].reshape(ND,n,6,6,6),
              u=a['u'].reshape(ND,n,12,12,12),h1=h1,h2=h2,h2_code=code,gamma=gamma,
              z_h1_empty=b['z_h1_empty'],z_h2_empty=b['z_h2_empty']))
    receipt.update(prediction_seal=True,forecast_at_epoch_s=epoch(),design_s=design_s,design_cpu=design_cpu,
                   batch_assembly_s=clock()-start,batch_assembly_cpu=cpu()-p)
    write_json(OUTPUT/'seal.json',receipt)
    print('ALL PREDICTIONS SEALED',len(receipt['rows']),sum(r['eligible'] for r in receipt['rows']),'eligible')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
